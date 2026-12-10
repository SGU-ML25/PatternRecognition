"""Bộ phân loại hành động trên chuỗi khớp, chạy realtime (xem report/PHUONG_AN_PHAN_LOAI_HANH_DONG.md, mục 2-4).

Ba chế độ điều khiển (biến môi trường SKYPOSE_CONTROL):
  formula  chỉ công thức hình học (server/controls.py), như trước
  hybrid   công thức cho rẽ / bổ nhào; vỗ cánh = max(công thức, model)  (mặc định khi có model)
  model    model quyết định cả rẽ / vỗ cánh / bổ nhào (giá trị rời rạc theo lớp)

Cắt cửa sổ + tính đặc trưng dùng CHUNG hàm với lúc train (analysis/action_window.py).
"""
import math
import sys
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.action_window import make_window, window_features  # noqa: E402

MODES = ("formula", "hybrid", "model")


class ActionClassifier:
    """Model đã train bởi scripts/train_action.py (dùng chung cho mọi kết nối)."""

    def __init__(self, path):
        b = joblib.load(path)
        self.model, self.classes = b["model"], list(b["classes"])
        self.win, self.n = float(b["win"]), int(b["n"])
        self.info = {"checkpoint": str(path), "kind": b["kind"], "win": self.win, "n": self.n,
                     "classes": self.classes, "loso_macro_f1": round(float(b["loso_macro_f1"]), 4)}
        # Random Forest lưu với n_jobs=-1: mỗi lần dự đoán 1 mẫu tốn ~18 ms vì tạo luồng; n_jobs=1 còn ~7 ms
        for _, step in getattr(self.model, "steps", [(None, self.model)]):
            if hasattr(step, "n_jobs"):
                step.n_jobs = 1

    def predict_proba(self, seq):
        return self.model.predict_proba(window_features(seq, self.win)[None])[0]


class ActionSession:
    """Bộ đệm khớp + phân loại cho một người chơi (một kết nối WebSocket).

    Chống nhấp nháy: xác suất lớn nhất < min_prob -> coi là idle; cần `confirm` lần dự đoán liên tiếp
    cùng lớp mới đổi lớp. Chỉ phân loại mỗi `every` giây (như bước trượt lúc train) để đỡ tốn CPU."""

    def __init__(self, clf, min_prob=0.5, confirm=2, every=0.1, instant=("flap",)):
        self.clf, self.min_prob, self.confirm, self.every = clf, min_prob, confirm, every
        self.instant = set(instant)  # lớp được nhận ngay, không chờ xác nhận (vỗ cánh cần phản ứng nhanh)
        self.buf = deque()
        self.last_t = -1e9
        self.action, self.prob, self.probs = None, 0.0, None
        self._cand, self._streak = None, 0
        self.ms = 0.0

    def reset(self):
        self.buf.clear()
        self.action, self.prob, self.probs = None, 0.0, None
        self._cand, self._streak = None, 0

    def update(self, kp, t):
        """kp (17,3) pixel + conf (đã lọc One-Euro, giống dữ liệu train). -> tên lớp hoặc None (chưa đủ dữ liệu)."""
        self.buf.append((t, kp.copy()))
        while self.buf and self.buf[0][0] < t - self.clf.win - 0.5:
            self.buf.popleft()
        if t - self.last_t < self.every:
            return self.action
        self.last_t = t
        t0 = time.perf_counter()
        ts = np.fromiter((b[0] for b in self.buf), float, len(self.buf))
        seq = make_window(ts, np.stack([b[1] for b in self.buf]), t, self.clf.win, self.clf.n)
        if seq is None:  # thiếu khung / không thấy vai -> chưa kết luận (giữ bộ đệm để đủ khung dần)
            self.action, self.prob, self.probs = None, 0.0, None
            self._cand, self._streak = None, 0
            return None
        p = self.clf.predict_proba(seq)
        self.ms = (time.perf_counter() - t0) * 1000
        k = int(p.argmax())
        name = self.clf.classes[k] if p[k] >= self.min_prob else "idle"
        self._streak = self._streak + 1 if name == self._cand else 1
        self._cand = name
        if self._streak >= self.confirm or self.action is None or name in self.instant:
            self.action = name
        self.probs = p
        self.prob = float(p[self.clf.classes.index(self.action)])
        return self.action


class HybridControls:
    """Bọc FlightControls: thay lệnh theo chế độ, giữ nguyên các trường JSON để game không phải sửa."""

    BANK = 0.8   # độ nghiêng khi model báo rẽ (chế độ model)

    def __init__(self, formula, session, mode):
        self.formula, self.session, self.mode = formula, session, mode
        self.flap, self.t_last = 0.0, None

    def __call__(self, kp, t):
        res = self.formula(kp, t)
        if self.session is None or self.mode == "formula":
            return res
        dt = 0.0 if self.t_last is None else max(t - self.t_last, 0.0)
        self.t_last = t
        decayed = self.flap * math.exp(-dt / self.formula.flap_hold)  # cùng thời gian giữ với công thức
        if not res["present"]:
            self.session.reset()
            self.flap = decayed
            res["flap"] = round(self.flap, 4)
            return res
        action = self.session.update(kp, t)
        res["action"], res["action_prob"] = action, round(self.session.prob, 3)
        if action is None:  # chưa đủ 1 cửa sổ: tạm dùng công thức
            self.flap = decayed
            return res
        target = self.session.prob if action == "flap" else 0.0
        self.flap = max(target, decayed)  # giữ xung lực như công thức
        if self.mode == "hybrid":
            # công thức bắt ngay cú đập đầu tiên (model cần đủ cửa sổ mới nhận ra), model giữ lực khi vỗ liên tục
            res["flap"] = round(max(res["flap"], self.flap), 4)
        else:
            res["flap"] = round(self.flap, 4)
        if self.mode == "model":
            res["bank"] = {"left": self.BANK, "right": -self.BANK}.get(action, 0.0)
            res["dive"] = 1.0 if action == "dive" else 0.0
        return res
