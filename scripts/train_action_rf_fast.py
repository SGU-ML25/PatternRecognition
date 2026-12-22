"""Huấn luyện lại Random Forest trên dữ liệu quay NHANH (>= 12 FPS) với cửa sổ ngắn, có log và so sánh.

  .venv/bin/python scripts/train_action_rf_fast.py --win 0.3

Khác scripts/train_action.py: chỉ dùng phiên >= --min-fps, tự đảo nhãn trái/phải theo hình học (như train_action_seq.py),
đánh giá LOSO THEO KHUNG (30 FPS) kèm thời gian nhận ra, lưu bản cũ thành action_clf_old.joblib trước khi ghi đè.
Log: runs/action_rf_fast/results.json + log.txt
"""
import argparse
import importlib.util
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.action_window import features_batch, flip_seq, make_window, session_windows, window_features  # noqa: E402
from analysis.common import CLASSES, LEFT, RIGHT, load_dir  # noqa: E402
from analysis.mlutil import make_model  # noqa: E402

spec = importlib.util.spec_from_file_location("tas", ROOT / "scripts" / "train_action_seq.py")
tas = importlib.util.module_from_spec(spec); spec.loader.exec_module(tas)
SW = {LEFT: RIGHT, RIGHT: LEFT}


def train_xy(sessions, win, n):
    X, Y = [], []
    for s in sessions:
        seq, y, _, _ = session_windows(s, win, n, 0.1, 0.7)
        X += [features_batch(seq, win), features_batch(flip_seq(seq), win)]
        Y += [y, np.array([SW.get(int(v), int(v)) for v in y])]
    return np.vstack(X), np.concatenate(Y)


def frame_pred(model, s, win, n):
    t, kp, lab = s["t"], s["kp"], s["label"]
    g = np.arange(t[0] + win, t[-1], 1 / 30.0)
    X, idx = [], []
    for i, te in enumerate(g):
        seq = make_window(t, kp, te, win, n)
        if seq is not None:
            X.append(window_features(seq, win)); idx.append(i)
    P = np.zeros((len(g), 5)); P[:, 0] = 1
    P[idx] = model.predict_proba(np.stack(X))
    return lab[np.clip(np.searchsorted(t, g), 0, len(t) - 1)], P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sessions"))
    ap.add_argument("--win", type=float, default=0.3)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--min-fps", type=float, default=12.0)
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "action" / "action_clf.joblib"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "action_rf_fast"))
    ap.add_argument("--no-install", action="store_true", help="chỉ đánh giá + log, không ghi đè action_clf.joblib")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(*x):
        m = " ".join(str(v) for v in x); print(m, flush=True); lines.append(m)

    S = [s for s in load_dir(a.data) if tas.median_fps(s) >= a.min_fps]
    if len(S) < 3:
        raise SystemExit(f"Cần >= 3 phiên >= {a.min_fps} FPS, đang có {len(S)}")
    fixed = []
    for i, s in enumerate(S):
        S[i], sw = tas.fix_lr(s)
        log(f"{s['name']}: {tas.median_fps(s):.0f} FPS, {len(s['t'])} khung, đảo nhãn {len(sw)} đoạn {sw}")
    ys, ps, ttd, folds = [], [], {c: [] for c in range(5)}, []
    for k, held in enumerate(S):
        X, y = train_xy([s for i, s in enumerate(S) if i != k], a.win, a.n)
        m = make_model("rf").fit(X, y)
        yt, P = frame_pred(m, held, a.win, a.n)
        pr = P.argmax(1); mk = yt >= 0
        f1 = float(f1_score(yt[mk], pr[mk], average="macro", labels=range(5), zero_division=0))
        folds.append({"held_out": held["name"], "macro_f1": f1}); log(f"fold {k}: giữ ra {held['name']} macro-F1 {f1:.3f}")
        ys.append(yt); ps.append(pr)
        for c, v in tas.time_to_detect(yt, pr, P.max(1)).items():
            ttd[c] += v
    y, p = np.concatenate(ys), np.concatenate(ps); mk = y >= 0
    f1 = float(f1_score(y[mk], p[mk], average="macro", labels=range(5), zero_division=0))
    per = dict(zip(CLASSES, f1_score(y[mk], p[mk], average=None, labels=range(5), zero_division=0).round(3).tolist()))
    cm = confusion_matrix(y[mk], p[mk], labels=range(5)).tolist()
    tt = {CLASSES[c]: {"n": len(v), "miss": int(sum(x is None for x in v)),
                       "median_s": (round(float(np.median([x for x in v if x is not None])), 3) if any(x is not None for x in v) else None)}
          for c, v in ttd.items()}
    log(f"\nLOSO macro-F1 (theo khung, RF cửa sổ {a.win}s): {f1:.3f}\nF1 từng lớp: {per}\nThời gian nhận ra: {json.dumps(tt, ensure_ascii=False)}")
    log("Ma trận nhầm lẫn (hàng=thật, cột=dự đoán; idle,left,right,flap,dive):")
    for c, row in zip(CLASSES, cm):
        log(f"  {c:6s} {row}")

    X, y = train_xy(S, a.win, a.n)
    model = make_model("rf").fit(X, y)
    res = {"date": datetime.now().isoformat(timespec="seconds"), "win": a.win, "n": a.n, "sessions": [s["name"] for s in S],
           "loso_macro_f1": f1, "per_class_f1": per, "time_to_detect": tt, "confusion": cm, "folds": folds,
           "installed": not a.no_install}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    if not a.no_install:
        ck = Path(a.ckpt)
        if ck.exists():
            shutil.copy2(ck, ck.with_name("action_clf_old.joblib"))
            log(f"Đã giữ bản cũ: {ck.with_name('action_clf_old.joblib')}")
        joblib.dump({"model": model, "classes": CLASSES, "win": a.win, "n": a.n, "kind": "rf", "loso_macro_f1": f1}, ck)
        log("Đã cài", ck)
    (out / "log.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
