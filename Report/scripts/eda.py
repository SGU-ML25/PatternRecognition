"""EDA cho COCO-Keypoints: phân bố số khớp, kích thước bbox, visibility theo khớp, funnel lọc.
    .venv/bin/python Report/scripts/eda.py
Ghi Report/scripts/eda.json và 3 hình trong Report/figures/ (eda-so-khop.png, eda-bbox.png, eda-visibility.png).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG = ROOT / "Report" / "figures"
sys.path.insert(0, str(ROOT / "training"))
from pose_utils import KEYPOINTS  # noqa: E402

ANN = ROOT / "data/coco/annotations"


def funnel(split):
    d = json.load(open(ANN / f"person_keypoints_{split}2017.json"))
    A = d["annotations"]
    nk = np.array([a["num_keypoints"] for a in A])
    crowd = np.array([a["iscrowd"] for a in A], bool)
    area = np.array([a["bbox"][2] * a["bbox"][3] for a in A])
    steps = [("Tất cả chú thích người", np.ones(len(A), bool)),
             ("Bỏ vùng đám đông", ~crowd),
             ("Có ít nhất 1 khớp", ~crowd & (nk >= 1)),
             ("Có ít nhất 5 khớp", ~crowd & (nk >= 5)),
             ("Thêm bbox từ 48x48", ~crowd & (nk >= 5) & (area >= 48 * 48))]
    return [(n, int(m.sum())) for n, m in steps], nk, crowd, area


def main():
    out = {}
    f_tr, nk, crowd, area = funnel("train")
    f_va, *_ = funnel("val")
    out["funnel_train"], out["funnel_val"] = f_tr, f_va
    ok = ~crowd & (nk >= 1)
    out["train_nkpts_hist_all"] = np.bincount(nk[ok], minlength=18).tolist()
    out["pct_1_4_of_labelled"] = float(100 * ((nk[ok] >= 1) & (nk[ok] <= 4)).mean())
    out["pct_area_lt_48sq_among_ge5"] = float(100 * (area[~crowd & (nk >= 5)] < 48 * 48).mean())

    # ---- số khớp (trước lọc, train) + tách theo ngưỡng
    fig, ax = plt.subplots(figsize=(8, 3.6))
    cnt = np.bincount(nk[ok], minlength=18)[1:]
    ax.bar(range(1, 18), cnt, color=["#c0504d" if k < 5 else "#4f81bd" for k in range(1, 18)])
    ax.set_xticks(range(1, 18)); ax.set_xlabel("Số khớp được gán trên một người"); ax.set_ylabel("Số người (train2017)")
    ax.set_title("Đỏ: bị loại khi lọc (dưới 5 khớp)", fontsize=9)
    ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(FIG / "eda-so-khop.png", dpi=170); plt.close(fig)

    # ---- bbox + visibility từ index đã lọc
    res = {}
    for split in ("train", "val"):
        z = np.load(ROOT / "data/crops" / f"{split}_index.npz")
        kp, side = z["keypoints"], z["side"] / 1.5      # cạnh dài bbox (px ảnh gốc)
        v = kp[:, :, 2]
        res[split] = dict(n=len(v), side_pct={p: float(np.percentile(side, p)) for p in (5, 25, 50, 75, 95)},
                          v2=(100 * (v == 2).mean(0)).round(1).tolist(), v1=(100 * (v == 1).mean(0)).round(1).tolist(),
                          occluded_of_labelled=float(100 * (v == 1).sum() / max((v > 0).sum(), 1)))
        res[split]["pct_side_lt_96"] = float(100 * (side < 96).mean())
        res[split]["pct_side_lt_64"] = float(100 * (side < 64).mean())
        res[split]["_side"] = side
    out["split"] = {s: {k: v for k, v in r.items() if k != "_side"} for s, r in res.items()}

    fig, ax = plt.subplots(figsize=(8, 3.6))
    bins = np.logspace(np.log10(40), np.log10(700), 40)
    for s, c in (("train", "#4f81bd"), ("val", "#f79646")):
        ax.hist(res[s]["_side"], bins=bins, alpha=.6, density=True, label=f"{s} (trung vị {np.median(res[s]['_side']):.0f} px)", color=c)
    ax.set_xscale("log"); ax.set_xlabel("Cạnh dài của bbox (pixel, ảnh gốc)"); ax.set_ylabel("Mật độ")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(FIG / "eda-bbox.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(17)
    for i, s in enumerate(("train", "val")):
        ax.bar(x + .4 * i - .2, res[s]["v2"], .4, label=f"{s}: nhìn thấy (v=2)")
        ax.bar(x + .4 * i - .2, res[s]["v1"], .4, bottom=res[s]["v2"], hatch="//", alpha=.6, label=f"{s}: bị che (v=1)")
    ax.set_xticks(x, KEYPOINTS, rotation=45, ha="right"); ax.set_ylabel("Tỉ lệ người (%)")
    ax.legend(ncol=2, fontsize=8); ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(FIG / "eda-visibility.png", dpi=170); plt.close(fig)
    (HERE / "eda.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: out[k] for k in ("funnel_train", "funnel_val", "pct_1_4_of_labelled", "pct_area_lt_48sq_among_ge5")}, ensure_ascii=False))
    for s in ("train", "val"):
        r = out["split"][s]; print(s, r["side_pct"], r["pct_side_lt_96"], r["pct_side_lt_64"], r["occluded_of_labelled"])


main()
