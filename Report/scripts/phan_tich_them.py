"""Số liệu bổ sung cho báo cáo: thống kê dữ liệu, số tham số, phân tích lỗi, hình dự đoán mẫu.
    .venv/bin/python Report/scripts/phan_tich_them.py      (cần GPU và data/crops)
Ghi Report/scripts/phan_tich.json và các hình trong Report/figures/.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = ROOT / "Report" / "figures"
sys.path.insert(0, str(ROOT / "training"))
from dataset import CocoPoseCrops  # noqa: E402
from evaluate import coco_ap, predict  # noqa: E402
from model import PoseNet, reparameterize  # noqa: E402
from pose_utils import FLIP_INDEX, KEYPOINTS, OKS_SIGMAS, SKELETON, square_affine  # noqa: E402

CKPT = {"resnet18": ROOT / "runs/20261002-1405_resnet18_kaggle/resnet18/best.pt",
        "vit_s": ROOT / "runs/20261208-1554_vit_s_kaggle/vit_s/best.pt",
        "mobileone_s1": ROOT / "runs/20261214-1116_mobileone_s1_kaggle/mobileone_s1/best.pt"}


def data_stats():
    out = {}
    for split in ("train", "val"):
        z = np.load(ROOT / "data/crops" / f"{split}_index.npz")
        vis = z["keypoints"][:, :, 2] > 0
        out[split] = {"n": len(vis), "mean_kpts": float(vis.sum(1).mean()),
                      "labelled_pct": dict(zip(KEYPOINTS, (100 * vis.mean(0)).round(1).tolist())),
                      "upper_only_pct": float(100 * (~vis[:, 13:].any(1)).mean())}
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, s in enumerate(("train", "val")):
        ax.bar(np.arange(17) + 0.4 * i - 0.2, list(out[s]["labelled_pct"].values()), 0.4, label=s)
    ax.set_xticks(np.arange(17), KEYPOINTS, rotation=45, ha="right")
    ax.set_ylabel("Tỉ lệ người có gán khớp (%)"); ax.grid(axis="y", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "thong-ke-khop.png", dpi=170); plt.close(fig)
    return out


def params():
    out = {}
    for name in ("resnet18", "vit_s", "mobileone_s1"):
        m = reparameterize(PoseNet(name, pretrained=False).eval())
        n = lambda mod: sum(p.numel() for p in mod.parameters()) / 1e6
        out[name] = {"backbone": n(m.backbone), "deconv": n(m.deconv), "head": n(m.head), "total": n(m)}
    return out


def oks(xy, ds):
    vis = ds.kps[:, :, 2] > 0
    gt = (ds.kps[:, :, :2] - 160) * (ds.side[:, None, None] / 320) + ds.center[:, None, :]  # về toạ độ ảnh gốc
    d2 = ((xy[..., :2] - gt) ** 2).sum(-1)
    e = np.exp(-d2 / (2 * (ds.area[:, None] + 1e-9) * (2 * OKS_SIGMAS) ** 2))
    return (e * vis).sum(1) / np.maximum(vis.sum(1), 1), gt


def main():
    res = {"data": data_stats(), "params_M": params()}
    ds = CocoPoseCrops("val", train=False)
    nvis = (ds.kps[:, :, 2] > 0).sum(1)
    groups = {"1-5 khớp": nvis <= 5, "6-10 khớp": (nvis >= 6) & (nvis <= 10), "11-17 khớp": nvis >= 11,
              "vừa (< 96² px)": ds.area < 96 ** 2, "lớn (≥ 96² px)": ds.area >= 96 ** 2}
    preds, scores = {}, {}
    for name, p in CKPT.items():
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = PoseNet(name, pretrained=False); m.load_state_dict(ck["model"])
        reparameterize(m.eval())  # chỉ có tác dụng với MobileOne
        xy, conf = predict(m.cuda().eval().to(memory_format=torch.channels_last), ds, "cuda", flip=True)
        xy = np.asarray(xy)[..., :2]
        s, gt = oks(xy, ds)
        preds[name], scores[name] = xy, s
        swapped, _ = oks(xy[:, FLIP_INDEX], ds)
        fail = s < 0.5
        res[name] = {"AP": coco_ap(ds, xy, conf)["AP"], "mean_oks": float(s.mean()),
                     "fail_pct": float(100 * fail.mean()),
                    "fail_fixed_by_swap_pct": float(100 * (swapped[fail] >= 0.5).mean()),
                     "groups": {k: {"n": int(v.sum()), "mean_oks": float(s[v].mean()),
                                    "fail_pct": float(100 * (s[v] < 0.5).mean())} for k, v in groups.items()}}

    def draw(ax, i, name):
        c, side = ds.center[i], float(ds.side[i])
        img = cv2.imread(str(ROOT / "data/crops/val" / f"{ds.ann_id[i]}.jpg"))
        M = square_affine(c, side, 320)
        pts = preds[name][i] @ M[:, :2].T + M[:, 2]
        for a, b in SKELETON:
            if ds.kps[i, a, 2] > 0 and ds.kps[i, b, 2] > 0:
                cv2.line(img, tuple(map(int, pts[a])), tuple(map(int, pts[b])), (80, 220, 235), 3, cv2.LINE_AA)
        ax.imshow(img[:, :, ::-1]); ax.axis("off"); ax.set_title(f"OKS = {scores[name][i]:.2f}", fontsize=10)

    big = np.flatnonzero((nvis >= 13) & (ds.side > 250))
    rng = np.random.default_rng(0)
    easy = rng.permutation(big[scores["vit_s"][big] > 0.9])[:4]
    hard = rng.permutation(big[scores["vit_s"][big] < 0.3])[:4]
    for fname, idx in (("du-doan-tot.png", easy), ("du-doan-sai.png", hard)):
        fig, ax = plt.subplots(3, 4, figsize=(11, 9))
        for r, name in enumerate(CKPT):
            for k, i in enumerate(idx):
                draw(ax[r, k], i, name)
            ax[r, 0].text(-12, 160, {"resnet18": "ResNet18", "vit_s": "ViT-S", "mobileone_s1": "MobileOne-S1"}[name], rotation=90,
                          va="center", ha="right", fontsize=12)
        fig.tight_layout(); fig.savefig(FIG / fname, dpi=150); plt.close(fig)
    (HERE / "phan_tich.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
