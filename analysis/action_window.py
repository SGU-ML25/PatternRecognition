"""Cửa sổ chuỗi khớp + đặc trưng cho bộ phân loại hành động (xem report/PHUONG_AN_PHAN_LOAI_HANH_DONG.md, mục 3).

Hàm ở đây DÙNG CHUNG cho train (scripts/train_action.py) và chạy thật (server) để hai bên không lệch nhau.

  make_window(t, kp, t_end)  -> seq (n, 6, 3): 6 khớp [LS, RS, LE, RE, LW, RW] x (x, y, conf), đã
                                nội suy theo thời gian về n mốc đều, dời gốc về trung điểm hai vai,
                                chia cho độ rộng vai (trung vị trong cửa sổ). Khớp conf < thr -> x = y = 0.
  window_features(seq)       -> vector đặc trưng tính sẵn (cho SVM / RF / MLP)
  flip_seq(seq)              -> lật ngang: đổi khớp trái/phải và x -> -x (nhớ đổi cả nhãn trái/phải)
"""
import numpy as np

LS, RS, LE, RE, LW, RW = 5, 6, 7, 8, 9, 10
JOINTS = [LS, RS, LE, RE, LW, RW]            # chỉ số trong 17 khớp COCO
J_NAMES = ["LS", "RS", "LE", "RE", "LW", "RW"]
FLIP_PERM = [1, 0, 3, 2, 5, 4]                # đổi trái <-> phải trong thứ tự JOINTS
CONF_THR = 0.3


def make_window(t, kp, t_end, win=0.8, n=12, conf_thr=CONF_THR, min_span=0.8):
    """Cửa sổ nhân quả (t_end - win, t_end] -> seq (n, 6, 3) hoặc None nếu không dùng được.

    t (T,) giây tăng dần; kp (T,17,3) (x, y pixel, conf). Trả None khi: quá ít khung, khung không phủ
    >= min_span * win, hoặc không thấy đủ hai vai ở nửa số mốc."""
    lo = np.searchsorted(t, t_end - win, side="right")
    hi = np.searchsorted(t, t_end, side="right")
    if hi - lo < 3:
        return None
    tt, k = t[lo:hi], kp[lo:hi][:, JOINTS]
    if tt[-1] - tt[0] < min_span * win:
        return None
    grid = np.linspace(t_end - win, t_end, n)
    xy = np.zeros((n, 6, 2))
    cf = np.zeros((n, 6))
    for j in range(6):
        ok = k[:, j, 2] > conf_thr
        cf[:, j] = np.interp(grid, tt, k[:, j, 2])
        if ok.sum() >= 2:
            xy[:, j, 0] = np.interp(grid, tt[ok], k[ok, j, 0])
            xy[:, j, 1] = np.interp(grid, tt[ok], k[ok, j, 1])
        else:
            cf[:, j] = 0.0
    sh_ok = (cf[:, 0] > conf_thr) & (cf[:, 1] > conf_thr)
    if sh_ok.sum() < n // 2:
        return None
    width = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    scale = np.median(width[sh_ok]) + 1e-6
    mid = (xy[:, 0] + xy[:, 1]) / 2
    xy = (xy - mid[:, None, :]) / scale
    xy[cf < conf_thr] = 0.0
    return np.concatenate([xy, cf[..., None]], axis=2).astype(np.float32)


def flip_seq(seq):
    """Lật ngang một cửa sổ (n,6,3) hoặc lô (N,n,6,3)."""
    out = seq[..., FLIP_PERM, :].copy()
    out[..., 0] *= -1
    return out


def _series_stats(x, dt):
    """mean, std, min, max, độ dốc (đầu->cuối), trung bình |v|, số lần đổi chiều v (có vùng chết)."""
    v = np.diff(x) / dt
    dead = 0.15  # (độ rộng vai)/giây: dưới ngưỡng này coi là đứng yên
    s = np.sign(np.where(np.abs(v) > dead, v, 0.0))
    s = s[s != 0]
    flips = float(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0.0
    k = max(len(x) // 4, 1)
    slope = (x[-k:].mean() - x[:k].mean()) / (dt * (len(x) - k))
    return [x.mean(), x.std(), x.min(), x.max(), slope, np.abs(v).mean(), flips]


def window_features(seq, win=0.8):
    """seq (n,6,3) -> vector đặc trưng (float32). Tên ở FEATURE_NAMES."""
    n = len(seq)
    dt = win / (n - 1)
    xy, cf = seq[..., :2], seq[..., 2]
    f = []
    f += list(xy.mean(0).ravel()) + list(xy.std(0).ravel()) + list(cf.mean(0))   # 12 + 12 + 6
    lw, rw, ls, rs = xy[:, 4], xy[:, 5], xy[:, 0], xy[:, 1]
    elev = ((ls[:, 1] - lw[:, 1]) + (rs[:, 1] - rw[:, 1])) / 2                   # >0 khi tay cao hơn vai
    elev_l, elev_r = ls[:, 1] - lw[:, 1], rs[:, 1] - rw[:, 1]
    spread = np.abs(lw[:, 0] - rw[:, 0])
    below = (lw[:, 1] + rw[:, 1]) / 2
    roll = np.arctan2(lw[:, 1] - rw[:, 1], np.abs(lw[:, 0] - rw[:, 0]) + 1e-6)
    for x in (elev, elev_l, elev_r, spread, below, roll):
        f += _series_stats(x, dt)                                                 # 6 x 7
    return np.asarray(f, np.float32)


_STAT = ["mean", "std", "min", "max", "slope", "absv", "flips"]
FEATURE_NAMES = (
    [f"{j}_{a}:mean" for j in J_NAMES for a in "xy"] + [f"{j}_{a}:std" for j in J_NAMES for a in "xy"]
    + [f"{j}:conf" for j in J_NAMES]
    + [f"{s}:{st}" for s in ("elev", "elev_l", "elev_r", "spread", "below", "roll") for st in _STAT])


def features_batch(seqs, win=0.8):
    return np.stack([window_features(s, win) for s in seqs]) if len(seqs) else np.zeros((0, len(FEATURE_NAMES)), np.float32)


def session_windows(sess, win=0.8, n=12, stride_s=0.1, purity=0.7):
    """Cắt một session thành các cửa sổ có nhãn. Nhãn = nhãn chiếm nhiều nhất trong cửa sổ; giữ nếu chiếm
    >= purity số khung (khung nhãn -1 tính là không thuộc nhãn nào).
    -> seq (N,n,6,3), y (N,), t_end (N,), dropped = số cửa sổ đủ nhãn nhưng bị loại vì thiếu khung/vai
    (fps thấp hoặc mất người; cao => so sánh giữa các `win` không còn công bằng)"""
    t, kp, lab = sess["t"], sess["kp"], sess["label"]
    seqs, ys, ends, dropped = [], [], [], 0
    for te in np.arange(t[0] + win, t[-1] + 1e-9, stride_s):
        lo = np.searchsorted(t, te - win, side="right")
        hi = np.searchsorted(t, te, side="right")
        if hi <= lo:
            continue
        l = lab[lo:hi]
        counts = np.bincount(l[l >= 0], minlength=5)
        if counts.sum() == 0 or counts.max() < purity * len(l):
            continue
        seq = make_window(t, kp, te, win, n)
        if seq is None:
            dropped += 1
            continue
        seqs.append(seq); ys.append(int(counts.argmax())); ends.append(te)
    return (np.stack(seqs) if seqs else np.zeros((0, n, 6, 3), np.float32), np.asarray(ys, int), np.asarray(ends), dropped)
