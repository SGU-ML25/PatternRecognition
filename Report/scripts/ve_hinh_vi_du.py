"""Sinh ảnh minh hoạ cho tài liệu hướng dẫn (figures/vi-du-*.png).

Chạy: python3 scripts/ve_hinh_vi_du.py   (cần matplotlib, numpy)
Ảnh lưu PNG 200 dpi; trong báo cáo thật nên giữ script sinh hình như thế này để tái lập được.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})
rng = np.random.default_rng(0)


def duong():
    x = np.arange(0, 201)
    for name, rate, color in [("Mô hình A", 0.020, "#2a6fdb"), ("Mô hình B", 0.035, "#e07b00")]:
        y = 0.9 - 0.6 * np.exp(-rate * x) + rng.normal(0, 0.012, x.size)
        plt.plot(x, y, label=name, color=color, lw=1.8)
    plt.xlabel("Epoch"); plt.ylabel("Độ chính xác"); plt.ylim(0.2, 1.0)
    plt.legend(frameon=False); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "vi-du-duong.png", dpi=200); plt.close()


def cot():
    labels = ["Cấp 1", "Cấp 2", "Cấp 3", "Cấp 4"]
    win = np.array([0.05, 0.42, 0.71, 0.64]); err = np.array([0.02, 0.05, 0.04, 0.05])
    plt.bar(labels, win, yerr=err, capsize=4, color="#2a6fdb")
    plt.ylabel("Score"); plt.ylim(0, 1)
    plt.tight_layout(); plt.savefig(OUT / "vi-du-cot.png", dpi=200); plt.close()


def nhiet():
    g = np.exp(-((np.arange(11)[:, None] - 5) ** 2 + (np.arange(11)[None] - 6) ** 2) / 8)
    g = g + rng.uniform(0, 0.15, g.shape)
    plt.imshow(g, cmap="viridis"); plt.colorbar(fraction=0.046)
    plt.xticks(range(11)); plt.yticks(range(11))
    plt.tight_layout(); plt.savefig(OUT / "vi-du-nhiet.png", dpi=200); plt.close()


def phan_tan():
    x = rng.normal(0, 1, 300); y = 0.7 * x + rng.normal(0, 0.5, 300)
    plt.scatter(x, y, s=10, alpha=0.6, color="#2a6fdb")
    plt.xlabel("x"); plt.ylabel("y")
    plt.tight_layout(); plt.savefig(OUT / "vi-du-phan-tan.png", dpi=200); plt.close()


if __name__ == "__main__":
    for f in (duong, cot, nhiet, phan_tan):
        plt.figure(figsize=(6, 3.6) if f is not nhiet else (4.2, 3.6))
        f()
    print("Đã lưu ảnh vào", OUT)
