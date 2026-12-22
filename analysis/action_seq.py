"""Bộ phân loại hành động chạy TỪNG KHUNG HÌNH (GRU nhỏ) — dùng chung cho huấn luyện và server.

Khác bộ Random Forest (cửa sổ 0,4 s rồi mới phân loại), mô hình này nhận một vector đặc trưng mỗi khung ở nhịp cố định
FPS = 30 và giữ trạng thái ẩn, nên bắt đầu thấy động tác là xác suất đã đổi ngay, không chờ đủ cửa sổ.

  featurize(xy, cf, fps)      (T,6,2),(T,6) -> (T,F)  đặc trưng nhân quả (chuẩn hoá theo vai bằng EMA, không nhìn tương lai)
  StreamFeaturizer            cùng phép tính nhưng từng khung một (dùng khi chạy thật); test_stream_equals_batch kiểm hai bên khớp
  SeqNet                      GRU 1 tầng -> 5 lớp
"""
import numpy as np
import torch
from torch import nn

from .action_window import CONF_THR, FLIP_PERM, JOINTS

FPS = 30.0
EMA_A = 0.1           # hệ số EMA của độ rộng vai mỗi khung (~0,33 s)
N_FEAT = 12 + 6 + 4 + 12
LS, RS, LE, RE, LW, RW = range(6)  # thứ tự trong JOINTS


def _frame_core(xy, cf, w, mid):
    """Chuẩn hoá một hoặc nhiều khung với (w, mid) cho trước. xy (...,6,2) -> p (...,6,2)."""
    p = (xy - mid[..., None, :]) / w[..., None, None]
    p = np.where((cf > CONF_THR)[..., None], p, 0.0)
    return p


def _derived(p):
    elev_l = p[..., LS, 1] - p[..., LW, 1]
    elev_r = p[..., RS, 1] - p[..., RW, 1]
    spread = np.abs(p[..., LW, 0] - p[..., RW, 0])
    roll = np.arctan2(p[..., LW, 1] - p[..., RW, 1], np.abs(p[..., LW, 0] - p[..., RW, 0]) + 1e-6)
    return np.stack([elev_l, elev_r, spread, roll], -1)


def featurize(xy, cf, fps=FPS):
    """Đặc trưng cho cả chuỗi (T,6,2),(T,6) -> (T,N_FEAT), float32. Nhân quả: khung t chỉ dùng khung <= t."""
    T = len(xy)
    sh_ok = (cf[:, LS] > CONF_THR) & (cf[:, RS] > CONF_THR)
    w_raw = np.linalg.norm(xy[:, LS] - xy[:, RS], axis=1)
    mid_raw = (xy[:, LS] + xy[:, RS]) / 2
    w = np.empty(T); mid = np.empty((T, 2))
    cur_w = None; cur_mid = np.zeros(2)
    for i in range(T):                       # EMA + giữ giá trị cũ khi mất vai (giống StreamFeaturizer)
        if sh_ok[i]:
            cur_w = w_raw[i] if cur_w is None else cur_w + EMA_A * (w_raw[i] - cur_w)
            cur_mid = mid_raw[i]
        w[i] = cur_w if cur_w is not None else 1.0
        mid[i] = cur_mid
    w = np.maximum(w, 1e-3)
    p = _frame_core(xy, cf, w, mid)
    vel = np.zeros_like(p)
    vel[1:] = (p[1:] - p[:-1]) * fps
    vel = np.clip(vel, -10, 10)
    return np.concatenate([p.reshape(T, 12), cf.astype(np.float64), _derived(p), vel.reshape(T, 12)], 1).astype(np.float32)


class StreamFeaturizer:
    """Từng khung một. step(kp17, dt) -> vector (N_FEAT,) hoặc None nếu chưa thấy vai lần nào."""

    def __init__(self, fps=FPS):
        self.fps = fps
        self.reset()

    def reset(self):
        self.w, self.mid, self.prev = None, np.zeros(2), None

    def step(self, kp):
        k = np.asarray(kp)[JOINTS]
        xy, cf = k[:, :2].astype(np.float64), k[:, 2].astype(np.float64)
        if cf[LS] > CONF_THR and cf[RS] > CONF_THR:
            wr = float(np.linalg.norm(xy[LS] - xy[RS]))
            self.w = wr if self.w is None else self.w + EMA_A * (wr - self.w)
            self.mid = (xy[LS] + xy[RS]) / 2
        if self.w is None:
            return None
        w = max(self.w, 1e-3)
        p = _frame_core(xy, cf, np.asarray(w), self.mid)
        vel = np.zeros_like(p) if self.prev is None else np.clip((p - self.prev) * self.fps, -10, 10)
        self.prev = p
        return np.concatenate([p.ravel(), cf, _derived(p), vel.ravel()]).astype(np.float32)


def flip_feat_inputs(xy, cf):
    """Lật ngang một chuỗi (T,6,2),(T,6) trước khi featurize: đổi trái/phải, x -> -x."""
    xy2, cf2 = xy[:, FLIP_PERM].copy(), cf[:, FLIP_PERM].copy()
    return xy2, cf2


class SeqNet(nn.Module):
    def __init__(self, n_in=N_FEAT, hidden=64, n_cls=5):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_cls)

    def forward(self, x, h=None):
        y, h = self.gru(self.inp(x), h)
        return self.out(y), h


class SeqActionClassifier:
    """Bản chạy thật: nạp checkpoint, giữ trạng thái ẩn cho MỘT người chơi."""

    def __init__(self, path, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = list(ck["classes"])
        self.net = SeqNet(hidden=ck["hidden"]).eval()
        self.net.load_state_dict(ck["state"])
        self.mu, self.sd = np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)
        self.info = {"checkpoint": str(path), "kind": "gru-stream", "classes": self.classes,
                     "fps": ck.get("fps", FPS), "loso_macro_f1": ck.get("loso_macro_f1")}

    def new_stream(self):
        return _Stream(self)


class _Stream:
    def __init__(self, clf):
        self.clf, self.feat, self.h = clf, StreamFeaturizer(), None

    def reset(self):
        self.feat.reset(); self.h = None

    @torch.no_grad()
    def step(self, kp):
        f = self.feat.step(kp)
        if f is None:
            return None
        x = torch.from_numpy(((f - self.clf.mu) / self.clf.sd)[None, None])
        y, self.h = self.clf.net(x, self.h)
        return torch.softmax(y[0, 0], -1).numpy()
