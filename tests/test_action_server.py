"""Chạy:  python tests/test_action_server.py   (không cần torch, webcam)

Kiểm tra phần tích hợp bộ phân loại hành động vào server (server/action.py): phát lại các session đã quay
qua đúng luồng realtime (từng khung một, như WebSocket) và so lớp dự đoán với nhãn.
Cần checkpoints/action/action_clf.joblib (scripts/train_action.py) và data/sessions/*.npz; thiếu thì bỏ qua.
Lưu ý: model được train trên chính các session này -> độ chính xác ở đây chỉ để kiểm tra luồng chạy đúng,
không phải số liệu đánh giá (số đánh giá là LOSO trong report/action_clf/).
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.common import CLASSES, load_dir  # noqa: E402
from server.action import ActionClassifier, ActionSession, HybridControls  # noqa: E402
from server.controls import FlightControls  # noqa: E402

CKPT = ROOT / "checkpoints" / "action" / "action_clf.joblib"
DATA = ROOT / "data" / "sessions"


def _ready():
    if not CKPT.exists() or not any(DATA.glob("*.npz")):
        print(f"BỎ QUA: cần {CKPT} và {DATA}/*.npz")
        return False
    return True


def _replay(clf, sess, mode, fps=None):
    """Phát lại một session từng khung; fps=None giữ nhịp gốc, có fps thì nội suy khớp lên nhịp đó."""
    t, kp, lab = sess["t"], sess["kp"], sess["label"]
    if fps:
        tt = np.arange(t[0], t[-1], 1 / fps)
        kk = np.stack([np.stack([np.interp(tt, t, kp[:, j, c]) for c in range(3)], -1) for j in range(17)], 1)
        ll = lab[np.clip(np.searchsorted(t, tt, side="right") - 1, 0, len(t) - 1)]
        t, kp, lab = tt, kk.astype(np.float32), ll
    ctl = HybridControls(FlightControls(), ActionSession(clf), mode)
    out, ms = [], []
    for i in range(len(t)):
        t0 = time.perf_counter()
        out.append(ctl(kp[i], float(t[i])))
        ms.append((time.perf_counter() - t0) * 1000)
    return out, lab, np.array(ms)


def test_replay_recorded_fps():
    if not _ready():
        return
    clf = ActionClassifier(CKPT)
    hit = tot = none = 0
    ms_all = []
    for s in load_dir(DATA):
        out, lab, ms = _replay(clf, s, "hybrid")
        ms_all.append(ms)
        for r, y in zip(out, lab):
            if y < 0 or not r["present"]:
                continue
            if r.get("action") is None:
                none += 1
                continue
            tot += 1
            hit += r["action"] == CLASSES[y]
    ms_all = np.concatenate(ms_all)
    acc = hit / max(tot, 1)
    print(f"OK  phát lại nhịp gốc (~5 fps): khớp nhãn {acc:.3f} trên {tot} khung "
          f"({none} khung chưa đủ cửa sổ); điều khiển {np.median(ms_all):.2f} ms trung vị, "
          f"{np.percentile(ms_all, 99):.2f} ms p99")
    assert tot > 0 and acc > 0.6


def test_replay_30fps():
    """Nhịp game (~30 fps): mỗi khung phải có lớp sau khi đủ cửa sổ, và đủ nhanh."""
    if not _ready():
        return
    clf = ActionClassifier(CKPT)
    ok, ms = [], []
    for s in load_dir(DATA):
        out, lab, m = _replay(clf, s, "hybrid", fps=30)
        ok += [(r.get("action"), CLASSES[y]) for r, y in zip(out, lab) if y >= 0 and r["present"]]
        ms.append(m)
    ms = np.concatenate(ms)
    have = [a for a, _ in ok if a is not None]
    acc = np.mean([a == y for a, y in ok if a is not None])
    print(f"OK  phát lại nội suy 30 fps: có lớp ở {len(have)}/{len(ok)} khung, khớp nhãn {acc:.3f}; "
          f"điều khiển {np.median(ms):.2f} ms trung vị, {np.percentile(ms, 99):.2f} ms p99 (ngân sách 33 ms)")
    assert len(have) > 0.8 * len(ok)
    assert np.percentile(ms, 99) < 33


def test_modes():
    if not _ready():
        return
    clf = ActionClassifier(CKPT)
    s = load_dir(DATA)[0]
    for mode in ("formula", "hybrid", "model"):
        out, _, _ = _replay(clf, s, mode)
        keys = set(out[-1])
        assert {"present", "bank", "flap", "dive", "spread", "wing_left", "wing_right"} <= keys
        assert ("action" in keys) == (mode != "formula") or not out[-1]["present"]
        for r in out:
            if mode == "model" and r.get("action") == "left":
                assert r["bank"] > 0 and r["dive"] == 0
            if mode == "model" and r.get("action") == "right":
                assert r["bank"] < 0
            if mode == "model" and r.get("action") == "dive":
                assert r["dive"] == 1.0
            assert 0.0 <= r["flap"] <= 1.0
    print("OK  3 chế độ formula / hybrid / model: đủ trường JSON, dấu bank đúng (trái > 0)")


def test_lost_person_resets():
    if not _ready():
        return
    clf = ActionClassifier(CKPT)
    ctl = HybridControls(FlightControls(), ActionSession(clf), "hybrid")
    s = load_dir(DATA)[0]
    for i in range(60):
        ctl(s["kp"][i], float(s["t"][i]))
    gone = np.zeros((17, 3), np.float32)
    r = ctl(gone, float(s["t"][60]))
    assert not r["present"] and len(ctl.session.buf) == 0 and ctl.session.action is None
    print("OK  mất người -> xoá bộ đệm, không giữ lớp cũ")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
