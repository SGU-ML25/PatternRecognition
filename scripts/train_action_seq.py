"""Huấn luyện bộ phân loại hành động chạy từng khung (GRU) trên data/sessions/*.npz.

  .venv/bin/python scripts/train_action_seq.py                 # cần dữ liệu quay >= 12 FPS
  .venv/bin/python scripts/train_action_seq.py --smoke         # chạy thử pipeline trên dữ liệu 5 FPS (KHÔNG dùng số liệu)

Làm gì:
  1. Mỗi session được nội suy về lưới đều 30 FPS (nhãn lấy khung gần nhất), rồi tính đặc trưng nhân quả (analysis/action_seq.py).
  2. LOSO: bỏ lần lượt một session làm tập kiểm tra; tăng cường khi train: lật trái/phải (đổi nhãn), co giãn tốc độ 0,8-1,25,
     nhiễu toạ độ. Báo macro-F1 theo khung và THỜI GIAN NHẬN RA (từ lúc nhãn bắt đầu đến lúc dự đoán đúng 2 khung liên tiếp).
  3. Train lại trên toàn bộ, lưu checkpoints/action/action_seq.pt (không ghi đè action_clf.joblib của Random Forest).
Kết quả: runs/action_seq/results.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.action_seq import FPS, N_FEAT, SeqNet, featurize  # noqa: E402
from analysis.action_window import CONF_THR, FLIP_PERM, JOINTS  # noqa: E402
from analysis.common import CLASSES, LEFT, RIGHT, load_dir  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SWAP = {LEFT: RIGHT, RIGHT: LEFT}


def median_fps(s):
    return (len(s["t"]) - 1) / (s["t"][-1] - s["t"][0])


def fix_lr(s, min_roll=15.0):
    """Đảo nhãn trái/phải theo từng đoạn khi hình học trái với quy ước của game (tay TRÁI thấp hơn -> roll > 0 -> left).
    Lý do: dữ liệu quay thực tế có nhiều đoạn bị gán ngược (nhắc "trái" nhưng tay hạ thấp là tay PHẢI của người quay).
    Dùng chính góc nghiêng thật của đoạn, không đoán. Trả về danh sách đoạn bị đảo để in ra."""
    kp, lab, t = s["kp"], s["label"].copy(), s["t"]
    roll = np.degrees(np.arctan2(kp[:, 9, 1] - kp[:, 10, 1], kp[:, 9, 0] - kp[:, 10, 0]))
    ok = (kp[:, 9, 2] > CONF_THR) & (kp[:, 10, 2] > CONF_THR)
    swapped = []
    for c in (LEFT, RIGHT):
        idx = np.where(s["label"] == c)[0]
        for seg in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(idx) else []:
            m = seg[ok[seg]]
            if len(m) < 10:
                continue
            med = float(np.median(roll[m]))
            expect = 1 if c == LEFT else -1
            if abs(med) >= min_roll and np.sign(med) != expect:
                lab[seg] = SWAP[c]
                swapped.append((CLASSES[c], round(float(t[seg[0]]), 1), round(med)))
    s = dict(s); s["label"] = lab
    return s, swapped


def resample(s, speed=1.0, flip=False, noise=0.0, rng=None):
    """Session -> (feat (T,F), label (T,)) trên lưới 30 FPS. speed>1: động tác nhanh hơn (lấy mẫu thưa hơn)."""
    t, kp, lab = s["t"], s["kp"][:, JOINTS], s["label"]
    g = np.arange(t[0], t[-1], speed / FPS)
    xy = np.stack([np.stack([np.interp(g, t, kp[:, j, 0]), np.interp(g, t, kp[:, j, 1])], -1) for j in range(6)], 1)
    cf = np.stack([np.interp(g, t, kp[:, j, 2]) for j in range(6)], 1)
    idx = np.clip(np.searchsorted(t, g), 0, len(t) - 1)
    y = lab[idx].copy()
    if flip:
        xy, cf = xy[:, FLIP_PERM].copy(), cf[:, FLIP_PERM].copy()
        y = np.array([SWAP.get(int(v), int(v)) for v in y])
    if noise > 0 and rng is not None:
        xy = xy + rng.normal(0, noise, xy.shape) * 8.0  # pixel; ~noise*8 px
    if flip:  # lật gương: x -> -x sau chuẩn hoá (featurize dời gốc về trung điểm vai nên lật quanh chính nó)
        xy[..., 0] = -xy[..., 0]
    return featurize(xy, cf), y


def stats(feats):
    X = np.concatenate(feats)
    return X.mean(0).astype(np.float32), (X.std(0) + 1e-4).astype(np.float32)


def make_batches(items, mu, sd, crop, batch, rng, steps):
    for _ in range(steps):
        xb, yb = [], []
        for _ in range(batch):
            f, y = items[rng.integers(len(items))]
            if len(f) <= crop:
                continue
            a = rng.integers(0, len(f) - crop)
            xb.append((f[a:a + crop] - mu) / sd); yb.append(y[a:a + crop])
        if xb:
            yield torch.from_numpy(np.stack(xb)).to(DEV), torch.from_numpy(np.stack(yb)).long().to(DEV)


def train(sessions, args, rng, mu=None, sd=None, log=False):
    items = []
    for rep in range(args.aug_copies):
        for s in sessions:
            for flip in (False, True):
                items.append(resample(s, speed=float(rng.uniform(0.8, 1.25)) if rep else 1.0, flip=flip,
                                      noise=0.02 if rep else 0.0, rng=rng))
    if mu is None:
        mu, sd = stats([f for f, _ in items])
    # lớp hiếm nhận trọng số lớn hơn (vỗ cánh/bổ nhào ít khung hơn đứng yên)
    ys = np.concatenate([y[y >= 0] for _, y in items])
    cnt = np.bincount(ys, minlength=5).astype(float) + 1
    wts = torch.tensor((cnt.sum() / cnt / 5) ** 0.5, dtype=torch.float32, device=DEV)
    net = SeqNet(hidden=args.hidden).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    lossf = nn.CrossEntropyLoss(weight=wts, ignore_index=-1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=args.steps)
    t0 = time.perf_counter()
    for i, (x, y) in enumerate(make_batches(items, mu, sd, args.crop, args.batch, rng, args.steps)):
        out, _ = net(x)
        loss = lossf(out.reshape(-1, 5), y.reshape(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        if log and i % 100 == 0:
            print(f"  bước {i:4d} loss {loss.item():.3f}", flush=True)
    return net.eval(), mu, sd, time.perf_counter() - t0


@torch.no_grad()
def predict(net, feat, mu, sd, min_prob=0.5):
    x = torch.from_numpy((feat - mu) / sd)[None].to(DEV)
    p = torch.softmax(net(x)[0][0], -1).cpu().numpy()
    return p


def time_to_detect(y, pred, prob, confirm=2, cap=2.0):
    """Với mỗi đoạn nhãn bắt đầu (nhãn đổi sang c >= 0): giây tới khi dự đoán == c đủ `confirm` khung liên tiếp (None nếu quá cap)."""
    out = {c: [] for c in range(5)}
    starts = [i for i in range(1, len(y)) if y[i] >= 0 and y[i] != y[i - 1]]
    for i in starts:
        c, hit = int(y[i]), None
        for j in range(i, min(len(y), i + int(cap * FPS))):
            if y[j] != c:
                break
            if all(pred[j - k] == c and prob[j - k] >= 0.5 for k in range(confirm) if j - k >= i):
                if j - i + 1 >= confirm:
                    hit = (j - i) / FPS; break
        out[c].append(hit)
    return out


def evaluate(net, sess, mu, sd):
    f, y = resample(sess)
    p = predict(net, f, mu, sd)
    pred, prob = p.argmax(1), p.max(1)
    m = y >= 0
    return {"y": y, "pred": pred, "prob": prob,
            "f1": float(f1_score(y[m], pred[m], average="macro", labels=range(5), zero_division=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "sessions"))
    ap.add_argument("--smoke", action="store_true", help="chạy thử trên dữ liệu FPS thấp (số liệu không có giá trị)")
    ap.add_argument("--min-fps", type=float, default=12.0)
    ap.add_argument("--no-fix-lr", action="store_true", help="không tự đảo nhãn trái/phải theo hình học")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=150)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--aug-copies", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "runs" / "action_seq"))
    ap.add_argument("--save", default=str(ROOT / "checkpoints" / "action" / "action_seq.pt"))
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.aug_copies = 80, 2

    sessions = load_dir(args.data)
    if not args.smoke:  # chỉ dùng phiên quay đủ nhanh; phiên 5 FPS cũ không hợp với mô hình từng khung
        low = [s["name"] for s in sessions if median_fps(s) < args.min_fps]
        sessions = [s for s in sessions if median_fps(s) >= args.min_fps]
        if low:
            print(f"Bỏ {len(low)} phiên FPS < {args.min_fps}: {', '.join(low)}")
        if len(sessions) < 3:
            raise SystemExit(f"Mới có {len(sessions)} phiên đủ nhanh; cần ít nhất 3 phiên (khác ngày/áo/khoảng cách) để kiểm chéo "
                             f"theo phiên (LOSO) có ý nghĩa. Quay thêm bằng scripts/record_session.py.")
    if not args.no_fix_lr:
        for i, s in enumerate(sessions):
            sessions[i], sw = fix_lr(s)
            if sw:
                print(f"{s['name']}: đảo nhãn trái/phải ở {len(sw)} đoạn (nhãn cũ, giây bắt đầu, roll trung vị°): {sw}")
    fps = [median_fps(s) for s in sessions]
    for s, f in zip(sessions, fps):
        print(f"{s['name']}: {f:.1f} FPS, {len(s['t'])} khung")
    if min(fps) < 12 and not args.smoke:
        raise SystemExit(f"FPS thấp nhất {min(fps):.1f} < 12: mô hình từng khung cần dữ liệu quay nhanh hơn. "
                         f"Quay lại bằng scripts/record_session.py (hoặc --smoke để chỉ chạy thử pipeline).")

    rng = np.random.default_rng(0)
    folds, ttd_all = [], {c: [] for c in range(5)}
    ys, ps = [], []
    for k, held in enumerate(sessions):
        net, mu, sd, secs = train([s for i, s in enumerate(sessions) if i != k], args, rng)
        r = evaluate(net, held, mu, sd)
        ys.append(r["y"]); ps.append(r["pred"])
        for c, v in time_to_detect(r["y"], r["pred"], r["prob"]).items():
            ttd_all[c] += v
        folds.append({"held_out": held["name"], "macro_f1": r["f1"], "train_s": round(secs, 1)})
        print(f"fold {k}: giữ ra {held['name']}  macro-F1 {r['f1']:.3f}  ({secs:.0f}s)", flush=True)
    y, p = np.concatenate(ys), np.concatenate(ps)
    m = y >= 0
    f1_all = float(f1_score(y[m], p[m], average="macro", labels=range(5), zero_division=0))
    per = dict(zip(CLASSES, f1_score(y[m], p[m], average=None, labels=range(5), zero_division=0).round(3).tolist()))
    ttd = {CLASSES[c]: {"n": len(v), "miss": int(sum(x is None for x in v)),
                        "median_s": (round(float(np.median([x for x in v if x is not None])), 3)
                                     if any(x is not None for x in v) else None)} for c, v in ttd_all.items()}
    print(f"\nLOSO macro-F1 (theo khung): {f1_all:.3f}\nF1 từng lớp: {per}\nThời gian nhận ra: {json.dumps(ttd, ensure_ascii=False)}")

    net, mu, sd, secs = train(sessions, args, rng, log=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    res = {"smoke": args.smoke, "fps": [round(f, 1) for f in fps], "loso_macro_f1": f1_all, "per_class_f1": per,
           "time_to_detect": ttd, "folds": folds, "hidden": args.hidden, "steps": args.steps}
    (out / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    if not args.smoke:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": net.cpu().state_dict(), "hidden": args.hidden, "classes": CLASSES, "mu": mu, "sd": sd,
                    "fps": FPS, "loso_macro_f1": f1_all}, args.save)
        print("Đã lưu", args.save)
    else:
        print("(smoke) không lưu checkpoint")


if __name__ == "__main__":
    main()
