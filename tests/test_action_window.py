"""Chạy:  python tests/test_action_window.py   (không cần pytest, torch, webcam)"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.action_window import FEATURE_NAMES, flip_seq, make_window, window_features  # noqa: E402
from analysis.common import FLAP, IDLE, LEFT, RIGHT  # noqa: E402
from analysis.synth import make_session  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from train_action import flip_labels  # noqa: E402


def _sess():
    s = make_session(1.0, 0)
    return s["t"], s["kp"]


def test_window_shape_and_invariance():
    """Dời + phóng to toàn bộ khớp (như người đứng xa/gần) không đổi seq."""
    t, kp = _sess()
    te = t[len(t) // 2]
    a = make_window(t, kp, te)
    assert a.shape == (12, 6, 3)
    kp2 = kp.copy()
    kp2[..., :2] = kp2[..., :2] * 0.5 + np.array([37.0, -12.0])
    b = make_window(t, kp2, te)
    assert np.abs(a - b).max() < 1e-4, np.abs(a - b).max()
    print("OK  make_window bất biến dịch + tỉ lệ")


def test_window_none_when_no_shoulders_or_too_short():
    t, kp = _sess()
    te = t[len(t) // 2]
    bad = kp.copy(); bad[:, 5, 2] = 0.0                       # mất vai trái
    assert make_window(t, bad, te) is None
    assert make_window(t, kp, t[1]) is None                   # đầu chuỗi: chưa đủ khung
    print("OK  make_window trả None khi thiếu vai / thiếu khung")


def test_flip_is_involution_and_swaps_labels():
    t, kp = _sess()
    seq = make_window(t, kp, t[len(t) // 2])
    assert np.allclose(flip_seq(flip_seq(seq)), seq)
    assert np.allclose(flip_seq(seq)[:, 0, 0], -seq[:, 1, 0])  # vai trái mới = vai phải cũ, x đổi dấu
    assert list(flip_labels([IDLE, LEFT, RIGHT, FLAP])) == [IDLE, RIGHT, LEFT, FLAP]
    print("OK  flip_seq / flip_labels")


def test_features_finite_and_named():
    t, kp = _sess()
    f = window_features(make_window(t, kp, t[len(t) // 2]))
    assert f.shape == (len(FEATURE_NAMES),) and np.isfinite(f).all()
    print(f"OK  window_features: {len(f)} đặc trưng, hữu hạn")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
