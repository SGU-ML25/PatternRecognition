"""Sinh hình cho báo cáo từ kết quả có trong repo. Chạy từ gốc project:
    .venv/bin/python Report/scripts/ve_hinh_bao_cao.py
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "Report" / "figures"
sys.path.insert(0, str(ROOT / "training"))
from dataset import BASE_SIDE, CROP, CocoPoseCrops  # noqa: E402
from pose_utils import INPUT_SIZE, SKELETON, apply_affine, make_heatmaps, square_affine  # noqa: E402

RUNS = {"ResNet18": ("20261002-1405_resnet18_kaggle", "resnet18"), "ViT-S": ("20261208-1554_vit_s_kaggle", "vit_s"),
        "MobileOne-S1": ("20261214-1116_mobileone_s1_kaggle", "mobileone_s1")}


def training_curves():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (run, bb) in RUNS.items():
        rows = list(csv.DictReader(open(ROOT / "runs" / run / bb / "train_log.csv")))
        ep = [int(r["epoch"]) for r in rows]
        ax[0].plot(ep, [float(r["train_loss"]) for r in rows], label=name)
        ax[1].plot(ep, [100 * float(r["AP"]) for r in rows], label=name)
    for a, title in zip(ax, ("Loss huấn luyện", "COCO AP trên val2017 (%)")):
        a.set_title(title); a.set_xlabel("Epoch"); a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(FIG / "duong-cong-train.png", dpi=170); plt.close(fig)


def pck_per_joint():
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, (name, (run, bb)) in enumerate(RUNS.items()):
        pj = json.loads((ROOT / "runs" / run / f"eval_{bb}.json").read_text())["pck"]["PCK@0.1"]["per_joint"]
        ax.bar(np.arange(len(pj)) + 0.27 * (i - 1), [100 * v for v in pj.values()], 0.27, label=name)
    ax.set_xticks(np.arange(len(pj)), list(pj), rotation=45, ha="right")
    ax.set_ylim(70, 100); ax.set_ylabel("PCK@0.1 (%)"); ax.grid(axis="y", alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "pck-tung-khop.png", dpi=170); plt.close(fig)


def preprocessing():
    """Một người trong val2017: ảnh gốc -> crop 320 -> tăng cường 256 -> heatmap."""
    ds = CocoPoseCrops("val", train=False)
    vis = (ds.kps[:, :, 2] > 0).sum(1)
    i = int(np.flatnonzero((vis >= 15) & (ds.side > 300) & (ds.side < 600))[3])
    orig = cv2.imread(str(ROOT / "data/coco/val2017" / f"{ds.image_id[i]:012d}.jpg"))
    crop = cv2.imread(str(ROOT / "data/crops/val" / f"{ds.ann_id[i]}.jpg"))
    kp = ds.kps[i].copy()
    c, s = ds.center[i], float(ds.side[i])
    boxed = orig.copy()
    cv2.rectangle(boxed, (int(c[0] - s / 2), int(c[1] - s / 2)), (int(c[0] + s / 2), int(c[1] + s / 2)),
                  (0, 200, 255), 3)
    M = square_affine(np.array([CROP / 2, CROP / 2]), BASE_SIDE * 0.9, INPUT_SIZE, 20.0, False)
    inp = cv2.warpAffine(crop, M, (INPUT_SIZE, INPUT_SIZE))
    kp_in = apply_affine(kp[:, :2], M)
    hm, _ = make_heatmaps(kp_in, kp[:, 2])
    skel = crop.copy()
    for a, b in SKELETON:
        if kp[a, 2] > 0 and kp[b, 2] > 0:
            cv2.line(skel, tuple(map(int, kp[a, :2])), tuple(map(int, kp[b, :2])), (80, 220, 235), 2, cv2.LINE_AA)
    heat = cv2.resize(hm.max(0), (INPUT_SIZE, INPUT_SIZE))
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    for a, img, title in zip(ax, (boxed, skel, inp, inp), ("(1) Ảnh gốc + vùng cắt", "(2) Crop 320×320 + nhãn",
                             "(3) Tăng cường 256×256", "(4) Heatmap (gộp 17 khớp)")):
        a.imshow(img[:, :, ::-1]); a.set_title(title, fontsize=11); a.axis("off")
    ax[3].imshow(heat, cmap="jet", alpha=.5)
    fig.tight_layout(); fig.savefig(FIG / "tien-xu-ly.png", dpi=170); plt.close(fig)


def copy_existing():
    for src, dst in (("docs/action_clf/confusion.png", "nham-lan-hanh-dong.png"),
                     ("docs/feature_eval/filters_tradeoff.png", "so-sanh-bo-loc.png"),
                     ("docs/feature_eval/embedding.png", "phan-bo-lop.png")):
        shutil.copy(ROOT / src, FIG / dst)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    training_curves(); pck_per_joint(); preprocessing(); copy_existing()
