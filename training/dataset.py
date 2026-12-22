"""Dataset COCO-Keypoints đọc từ các crop 320px do prepare_data.py tạo ra."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from paths import CROPS_DIR as CROPS
from pose_utils import FLIP_INDEX, INPUT_SIZE, apply_affine, make_heatmaps, square_affine, to_uint8_chw

CROP = 320
BASE_SIDE = CROP / 1.5 * 1.25   # bbox nằm gọn, chừa 25% lề như SimpleBaseline
UPPER = list(range(13))         # đầu, vai, tay, hông — giống khung hình webcam


# Các mức tăng cường cho thí nghiệm ablation (mức sau gồm cả mức trước)
AUG_LEVELS = ["none",     # không tăng cường
              "geom",     # + lật, phóng/thu, dịch, xoay
              "color",    # + màu và che ngẫu nhiên
              "full"]     # + nửa người trên (cấu hình mặc định)


class CocoPoseCrops(Dataset):
    def __init__(self, split, train, aug="full", upper=False, sigma=2.0):
        """upper=True (chỉ để đánh giá): mô phỏng webcam, cắt quanh nửa người trên, giữ người thấy >= 4 khớp trên."""
        assert aug in AUG_LEVELS
        self.split, self.train, self.aug, self.upper = split, train, aug, upper
        self.sigma = sigma
        idx = np.load(CROPS / f"{split}_index.npz")
        self.ann_id = idx["ann_id"]
        self.image_id = idx["image_id"]
        self.kps = idx["keypoints"]
        self.center = idx["center"]
        self.side = idx["side"]
        self.area = idx["area"]
        if upper:
            keep = (self.kps[:, UPPER, 2] > 0).sum(1) >= 4
            for k in ("ann_id", "image_id", "kps", "center", "side", "area"):
                setattr(self, k, getattr(self, k)[keep])

    def __len__(self):
        return len(self.ann_id)

    def _upper_box(self, kp):
        pts = kp[[j for j in UPPER if kp[j, 2] > 0], :2]
        lo, hi = pts.min(0), pts.max(0)
        return (lo + hi) / 2, max(float((hi - lo).max()) * 1.5, 48.0)

    def _augment_box(self, kp):
        c = np.array([CROP / 2, CROP / 2], np.float32)
        side = BASE_SIDE
        vis = kp[:, 2] > 0
        # Half-body: chỉ lấy nửa người trên -> mô phỏng webcam
        up = [j for j in UPPER if vis[j]]
        if self.aug == "full" and np.random.rand() < 0.4 and len(up) >= 4:
            c, side = self._upper_box(kp)
        side *= np.random.uniform(0.7, 1.35)
        c = c + np.random.uniform(-0.1, 0.1, 2) * side
        rot = np.random.uniform(-30, 30) if np.random.rand() < 0.6 else 0.0
        flip = np.random.rand() < 0.5
        return c, side, rot, flip

    def _color(self, img):
        # Tính trực tiếp trên uint8 bằng OpenCV (tự cắt về [0,255]) — nhanh hơn ~6 lần so với float32
        img = cv2.addWeighted(img, np.random.uniform(0.6, 1.4), img, 0, np.random.uniform(-30, 30))  # contrast, brightness
        if np.random.rand() < 0.5:  # saturation: trộn với ảnh xám (trung bình 3 kênh)
            gray = cv2.cvtColor(cv2.transform(img, np.full((1, 3), 1 / 3)), cv2.COLOR_GRAY2BGR)
            s = np.random.uniform(0.5, 1.5)
            img = cv2.addWeighted(img, s, gray, 1 - s, 0)
        if np.random.rand() < 0.3:  # random erasing: mô phỏng che khuất / tay ra khỏi khung
            h, w = np.random.randint(20, 90, 2)
            y, x = np.random.randint(0, INPUT_SIZE - h), np.random.randint(0, INPUT_SIZE - w)
            img[y:y + h, x:x + w] = np.random.randint(0, 256, 3, dtype=np.uint8)
        return img

    def __getitem__(self, i):
        img = cv2.imread(str(CROPS / self.split / f"{self.ann_id[i]}.jpg"))
        kp = self.kps[i].copy()
        if self.train and self.aug != "none":
            c, side, rot, flip = self._augment_box(kp)
        elif self.upper:
            (c, side), rot, flip = self._upper_box(kp), 0.0, False
        else:
            c, side, rot, flip = np.array([CROP / 2, CROP / 2]), BASE_SIDE, 0.0, False
        M = square_affine(c, side, INPUT_SIZE, rot, flip)
        inp = cv2.warpAffine(img, M, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR)
        kp_in = apply_affine(kp[:, :2], M)
        vis = kp[:, 2].copy()
        if flip:
            kp_in, vis = kp_in[FLIP_INDEX], vis[FLIP_INDEX]
        if self.train and self.aug in ("color", "full"):
            inp = self._color(inp)
        hm, w = make_heatmaps(kp_in, vis, self.sigma)
        return (torch.from_numpy(to_uint8_chw(inp)), torch.from_numpy(hm), torch.from_numpy(w),
                torch.from_numpy(M), i)
