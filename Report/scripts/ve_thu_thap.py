"""Hình minh hoạ thu thập dữ liệu, dựng từ file .npz đã ghi (không có ảnh webcam vì dữ liệu chỉ lưu khớp).
    .venv/bin/python Report/scripts/ve_thu_thap.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from analysis.common import CLASSES, load_session  # noqa: E402

FIG = ROOT / "Report" / "figures"
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12)]
VI = {"idle": "idle (lượn)", "left": "left (rẽ trái)", "right": "right (rẽ phải)", "flap": "flap (vỗ cánh)", "dive": "dive (bổ nhào)"}
COL = ["#8d99ae", "#2a9d8f", "#e9c46a", "#e76f51", "#264653"]
S = load_session(sorted((ROOT / "data" / "sessions").glob("ttien_1m_20261217-220554.npz"))[0])


def segments(l):
    out, s = [], 0
    for i in range(1, len(l) + 1):
        if i == len(l) or l[i] != l[s]:
            out.append((int(l[s]), s, i)); s = i
    return out


def timeline():
    t, l, kp = S["t"], S["label"], S["kp"]
    sh = kp[:, 5:7, :]; wr = kp[:, 9:11, :]
    width = np.abs(sh[:, 0, 0] - sh[:, 1, 0]); width = np.where(width > 5, width, np.nan)
    rise = ((sh[:, :, 1].mean(1) - wr[:, :, 1].mean(1)) / width)
    tilt = np.degrees(np.arctan2(wr[:, 0, 1] - wr[:, 1, 1], wr[:, 0, 0] - wr[:, 1, 0]))
    fig, ax = plt.subplots(3, 1, figsize=(11, 5.2), sharex=True, gridspec_kw={"height_ratios": [.55, 1, 1]})
    for lab, a, b in segments(l):
        c = "#d9d9d9" if lab < 0 else COL[lab]
        ax[0].add_patch(Rectangle((t[a], 0), t[b - 1] - t[a], 1, color=c, lw=0))
        if lab >= 0 and t[b - 1] - t[a] > 4:
            ax[0].text((t[a] + t[b - 1]) / 2, .5, CLASSES[lab], ha="center", va="center", fontsize=7,
                       color="white" if lab in (0, 4) else "black")
        for x in ax[1:]:
            if lab < 0:
                x.axvspan(t[a], t[b - 1], color="#eee", lw=0)
    ax[0].set_ylim(0, 1); ax[0].set_yticks([]); ax[0].set_xlim(0, t[-1]); ax[0].set_title("Nhãn theo lịch (xám = đoạn chuẩn bị, bỏ qua)", fontsize=9, loc="left")
    ax[1].plot(t, rise, lw=.8, color="#264653"); ax[1].set_ylim(-3, 1); ax[1].set_ylabel("độ nâng tay\n(đơn vị vai)")
    ax[2].plot(t, tilt, lw=.8, color="#e76f51"); ax[2].set_ylim(-80, 80); ax[2].set_ylabel("độ nghiêng\nhai cổ tay (°)"); ax[2].set_xlabel("Thời gian (giây)")
    for x in ax[1:]:
        x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "thu-thap-lich.png", dpi=170); plt.close(fig)


def frames():
    kp, l, t = S["kp"], S["label"], S["t"]
    w, h = S["wh"]
    fig, axs = plt.subplots(1, 5, figsize=(13, 2.9))
    for k, a in enumerate(axs):
        seg = next(g for g in segments(l) if g[0] == k and g[2] - g[1] > 100)
        i = (seg[1] + seg[2]) // 2 if k != 3 else seg[1] + 12  # flap: lấy lúc đang hạ tay
        p = kp[i].copy(); p[:, 0] = w - 1 - p[:, 0]  # cửa sổ hiển thị lật gương
        a.set_facecolor("#1b1b1b"); a.add_patch(Rectangle((0, 0), w, h, fc="#2b2b2b", ec="none"))
        for u, v in SKEL:
            if p[u, 2] > .3 and p[v, 2] > .3:
                a.plot(p[[u, v], 0], p[[u, v], 1], color="#50dcea", lw=2)
        m = [j for j in range(5, 13) if p[j, 2] > .3]
        a.scatter(p[m, 0], p[m, 1], s=18, color="#ffc828", zorder=3)
        a.set_xlim(0, w); a.set_ylim(h, 0); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        a.set_title(VI[CLASSES[k]], fontsize=10, color=COL[k] if k != 2 else "#b8860b", fontweight="bold")
        a.text(6, h - 8, f"t = {t[i]:.1f} s · nhãn {k}", color="white", fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / "thu-thap-khung.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    timeline(); frames()
