"""Train bộ phân loại hành động trên chuỗi khớp (5 lớp) — xem report/PHUONG_AN_PHAN_LOAI_HANH_DONG.md.

  .venv/bin/python scripts/train_action.py                       # data/sessions/*.npz, thử win 0.4/0.6/0.8 s
  .venv/bin/python scripts/train_action.py --wins 0.8 --models rf svm

Các bước:
  1. Cắt mỗi session thành cửa sổ (analysis/action_window.py), bỏ cửa sổ nhãn không thuần >= --purity.
  2. Đánh giá leave-one-session-out (chia theo lần quay, KHÔNG trộn ngẫu nhiên từng khung).
     Lật ngang (đổi trái/phải + nhãn left/right) chỉ áp dụng cho tập train của mỗi fold.
  3. Nếu có cả session 1m và 2m: thêm thí nghiệm train 1m -> test 2m.
  4. Chọn (win, model) có macro-F1 LOSO cao nhất, train lại trên toàn bộ, lưu joblib + báo cáo.

Kết quả: checkpoints/action/action_clf.joblib (git bỏ qua), report/action_clf/{results.json,results.md,confusion.png}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.action_window import FEATURE_NAMES, features_batch, flip_seq, session_windows  # noqa: E402
from analysis.common import CLASSES, LEFT, RIGHT, load_dir  # noqa: E402
from analysis.mlutil import MODELS, make_model  # noqa: E402

FLIP_LABEL = {LEFT: RIGHT, RIGHT: LEFT}


def flip_labels(y):
    return np.array([FLIP_LABEL.get(int(v), int(v)) for v in y], int)


def build(sessions, win, n, stride_s, purity):
    """-> list theo session: dict(seq, y, X, dist, name)."""
    out = []
    for s in sessions:
        seq, y, _, dropped = session_windows(s, win, n, stride_s, purity)
        out.append({"seq": seq, "y": y, "X": features_batch(seq, win), "dist": s["distance"], "name": s["name"],
                    "dropped": dropped})
    return out


def train_set(parts, win, flip):
    X = np.vstack([p["X"] for p in parts]); y = np.concatenate([p["y"] for p in parts])
    if flip:
        seq = np.concatenate([p["seq"] for p in parts])
        X = np.vstack([X, features_batch(flip_seq(seq), win)])
        y = np.concatenate([y, flip_labels(y)])
    return X, y


def macro_f1(y, p):
    return float(f1_score(y, p, average="macro", labels=range(5), zero_division=0))


def evaluate(data, kind, win, flip):
    """LOSO. -> macro-F1 gộp, F1 từng lớp, ma trận nhầm lẫn, thời gian train trung bình."""
    yt, yp, tt = [], [], []
    for k, d in enumerate(data):
        if len(d["y"]) == 0:
            continue
        X, y = train_set([p for i, p in enumerate(data) if i != k], win, flip)
        t0 = time.perf_counter()
        m = make_model(kind).fit(X, y)
        tt.append(time.perf_counter() - t0)
        yt.append(d["y"]); yp.append(m.predict(d["X"]))
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    return {"macro_f1": macro_f1(yt, yp), "acc": float((yt == yp).mean()),
            "per_class_f1": dict(zip(CLASSES, f1_score(yt, yp, average=None, labels=range(5), zero_division=0).round(3).tolist())),
            "cm": confusion_matrix(yt, yp, labels=range(5)).tolist(), "train_s": float(np.mean(tt))}


def near_far(data, kind, win, flip):
    """Train 1m -> test 2m (và ngược lại) để xem độ bền theo khoảng cách."""
    near = [d for d in data if d["dist"] <= 1.2 and len(d["y"])]
    far = [d for d in data if d["dist"] >= 1.8 and len(d["y"])]
    if not near or not far:
        return None
    res = {}
    for name, tr, te in (("1m->2m", near, far), ("2m->1m", far, near)):
        X, y = train_set(tr, win, flip)
        m = make_model(kind).fit(X, y)
        yt = np.concatenate([d["y"] for d in te]); yp = m.predict(np.vstack([d["X"] for d in te]))
        res[name] = macro_f1(yt, yp)
    return res


def plot_cm(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, float); cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(5), CLASSES); ax.set_yticks(range(5), CLASSES)
    ax.set_xlabel("dự đoán"); ax.set_ylabel("thật"); ax.set_title(title, fontsize=9)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > .5 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "sessions"))
    ap.add_argument("--wins", type=float, nargs="+", default=[0.4, 0.6, 0.8], help="độ dài cửa sổ thử (giây)")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--n", type=int, default=12, help="số khung sau khi lấy mẫu lại (12 @ 0.8s = 15 Hz)")
    ap.add_argument("--stride", type=float, default=0.1, help="bước trượt cửa sổ khi cắt (giây)")
    ap.add_argument("--purity", type=float, default=0.7, help="tỉ lệ khung cùng nhãn tối thiểu trong cửa sổ")
    ap.add_argument("--no-flip", action="store_true", help="tắt tăng dữ liệu lật ngang")
    ap.add_argument("--out", default=str(ROOT / "report" / "action_clf"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "action" / "action_clf.joblib"))
    args = ap.parse_args()
    flip = not args.no_flip

    sessions = load_dir(args.data)
    if len(sessions) < 2:
        raise SystemExit("Cần >= 2 session để leave-one-session-out.")
    print(f"{len(sessions)} session: " + ", ".join(f"{s['name']} ({s['distance']:g}m)" for s in sessions))
    fps = [1 / np.median(np.diff(s["t"])) for s in sessions]
    print("fps trung vị: " + ", ".join(f"{f:.1f}" for f in fps))
    if min(fps) < 10:
        print("!! fps < 10: vỗ cánh ~2-3 Hz bị lấy mẫu quá thưa (aliasing), cửa sổ ngắn sẽ thiếu khung. "
              "Nên quay lại ở >= 15 fps (xem mục 7 của file phương án).")

    results, best = [], None
    for win in args.wins:
        data = build(sessions, win, args.n, args.stride, args.purity)
        cnt = np.sum([np.bincount(d["y"], minlength=5) for d in data], axis=0)
        drop = sum(d["dropped"] for d in data)
        print(f"\n== win={win:.1f}s: {int(cnt.sum())} cửa sổ (loại {drop} vì thiếu khung/vai)  "
              + "  ".join(f"{c}={int(v)}" for c, v in zip(CLASSES, cnt)))
        if drop > 0.2 * (drop + cnt.sum()):
            print("  !! >20% cửa sổ bị loại: fps quá thấp so với win; kết quả win này KHÔNG so được với win khác")
        if (cnt == 0).any():
            print("  !! thiếu hẳn một lớp — bỏ qua win này"); continue
        for kind in args.models:
            r = evaluate(data, kind, win, flip)
            nf = near_far(data, kind, win, flip)
            r.update(win=win, model=kind, near_far=nf, counts=cnt.tolist())
            results.append(r)
            print(f"  {kind:7s} macroF1={r['macro_f1']:.3f} acc={r['acc']:.3f} train={r['train_s']:.2f}s"
                  + (f"  1m->2m={nf['1m->2m']:.3f} 2m->1m={nf['2m->1m']:.3f}" if nf else ""))
            if best is None or r["macro_f1"] > best["macro_f1"]:
                best = r
    if best is None:
        raise SystemExit("Không có cấu hình nào chạy được.")

    # ---- train lại bản tốt nhất trên toàn bộ dữ liệu
    win, kind = best["win"], best["model"]
    data = build(sessions, win, args.n, args.stride, args.purity)
    X, y = train_set(data, win, flip)
    model = make_model(kind).fit(X, y)
    Path(args.ckpt).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": CLASSES, "win": win, "n": args.n, "kind": kind,
                 "features": FEATURE_NAMES, "flip_aug": flip, "loso_macro_f1": best["macro_f1"],
                 "sessions": [s["name"] for s in sessions]}, args.ckpt)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md = ["| win (s) | model | macro-F1 (LOSO) | acc | " + " | ".join(f"F1 {c}" for c in CLASSES) + " | 1m→2m | 2m→1m | train (s) |",
          "|" + "---|" * (9 + len(CLASSES) - 4)]
    for r in sorted(results, key=lambda r: -r["macro_f1"]):
        nf = r["near_far"] or {}
        md.append(f"| {r['win']:.1f} | {r['model']} | {r['macro_f1']:.3f} | {r['acc']:.3f} | "
                  + " | ".join(f"{r['per_class_f1'][c]:.2f}" for c in CLASSES)
                  + f" | {nf.get('1m->2m', float('nan')):.3f} | {nf.get('2m->1m', float('nan')):.3f} | {r['train_s']:.2f} |")
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    plot_cm(best["cm"], out / "confusion.png", f"{kind}, win={win:.1f}s, LOSO macro-F1={best['macro_f1']:.3f}")
    print("\n" + "\n".join(md))
    print(f"\nTốt nhất: {kind}, win={win:.1f}s (macro-F1 {best['macro_f1']:.3f}) -> {args.ckpt}\nBáo cáo: {out}/")


if __name__ == "__main__":
    main()
