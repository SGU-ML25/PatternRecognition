"""Huấn luyện PoseNet (SimpleBaseline) trên COCO-Keypoints crops."""
import argparse
import csv
import ctypes
import gc
import math
import os
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from dataset import AUG_LEVELS, CocoPoseCrops
from evaluate import coco_ap, pck, predict
from model import BACKBONES, PoseNet, vit_param_groups
from pose_utils import normalize_batch

ROOT = Path(__file__).resolve().parents[1]
LOG_FILE = None  # <out>/train.log — đặt trong main()


def log(msg):
    """In ra màn hình và ghi thêm vào train.log (kèm thời gian) để lưu trữ."""
    print(msg, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as f:
            f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}\n")


def ram_info():
    """RAM của tiến trình train và RAM máy còn trống (GB). Chỉ đọc được trên Linux."""
    def read(path, key):
        with open(path) as f:
            return next(int(line.split()[1]) / 1024 ** 2 for line in f if line.startswith(key))
    try:
        return (f"RAM train {read('/proc/self/status', 'VmRSS:'):.1f} GB, "
                f"máy còn {read('/proc/meminfo', 'MemAvailable:'):.1f} GB")
    except (OSError, StopIteration):
        return "RAM n/a"


def release_memory():
    """Dọn rác Python và trả phần heap đang rảnh về hệ điều hành (glibc)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # Windows / libc khác
        pass


def weighted_mse(pred, target, w):
    return (((pred - target) ** 2).mean((2, 3)) * w).mean() * 0.5


def main():
    global LOG_FILE
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="resnet18", choices=BACKBONES)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--aug", default="full", choices=AUG_LEVELS, help="mức tăng cường (thí nghiệm ablation)")
    ap.add_argument("--sigma", type=float, default=2.0, help="độ lệch chuẩn đốm Gauss của heatmap (ablation)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="mặc định: 1e-3 (CNN), 5e-4 (vit_s)")
    ap.add_argument("--max-hours", type=float, default=0,
                    help="dừng gọn sau một epoch nếu epoch kế tiếp sẽ vượt giới hạn (0 = không giới hạn)")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N mẫu (chạy thử)")
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "checkpoints"))
    ap.add_argument("--seed", type=int, default=None, help="cố định seed (so sánh giữa các cấu hình)")
    ap.add_argument("--scratch", action="store_true", help="không dùng trọng số ImageNet")
    ap.add_argument("--resume", action="store_true", help="train tiếp từ <out>/last.pt")
    ap.add_argument("--resume-from", default=None, help="train tiếp từ một last.pt ở nơi khác")
    args = ap.parse_args()
    t_start = time.time()
    is_vit = args.backbone == "vit_s"
    if args.lr is None:
        args.lr = 5e-4 if is_vit else 1e-3

    if args.seed is not None:
        torch.manual_seed(args.seed)  # DataLoader suy seed của từng worker (kể cả NumPy) từ đây
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "train.log"
    resume_ck = Path(args.resume_from) if args.resume_from else out / "last.pt"
    if args.resume_from and (resume_ck.parent / "train.log").exists() and not LOG_FILE.exists():
        shutil.copy(resume_ck.parent / "train.log", LOG_FILE)  # nối tiếp log của lần train trước
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    log(f"===== Bắt đầu: {' '.join(sys.argv)}")
    log(f"config: {vars(args)}")
    log(f"torch {torch.__version__} | GPU: {gpus}")

    train_ds = CocoPoseCrops("train", train=True, aug=args.aug, sigma=args.sigma)
    val_ds = CocoPoseCrops("val", train=False)
    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
    if args.eval_limit:  # chạy thử: đánh giá trên tập con (AP chỉ mang tính tham khảo)
        for k in ("ann_id", "image_id", "kps", "center", "side", "area"):
            setattr(val_ds, k, getattr(val_ds, k)[:args.eval_limit])
    dl = DataLoader(train_ds, args.bs, shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=True, prefetch_factor=4)

    model = PoseNet(args.backbone, pretrained=not args.scratch).to(device).to(memory_format=torch.channels_last)
    core = model  # model gốc (để lưu state_dict không có tiền tố "module.")
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        log(f"DataParallel trên {torch.cuda.device_count()} GPU")
    if is_vit:
        opt = torch.optim.AdamW(vit_param_groups(core, args.lr), lr=args.lr)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total, warm = args.epochs * len(dl), min(1000, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler()
    start, best = 1, -1.0
    log_path = out / "train_log.csv"
    if (args.resume or args.resume_from) and resume_ck.exists():
        ck = torch.load(resume_ck, map_location="cpu", weights_only=False)
        assert ck["backbone"] == args.backbone, f"checkpoint là {ck['backbone']}"
        core.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        log(f"Resume từ epoch {ck['epoch']} ({resume_ck}), best AP={best:.4f}")
        old_best = resume_ck.parent / "best.pt"
        if old_best.exists() and not (out / "best.pt").exists():
            shutil.copy(old_best, out / "best.pt")
        old_log = resume_ck.parent / "train_log.csv"
        if old_log.exists() and not log_path.exists():
            shutil.copy(old_log, log_path)  # giữ lịch sử các epoch trước

    if start == 1 or not log_path.exists():
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "lr", "AP", "AP50", "AP75", "AR",
                                    "PCK@0.1_control", "minutes"])
    log(f"{args.backbone}: {len(train_ds)} mẫu train, {len(dl)} iter/epoch, {len(val_ds)} mẫu val")

    for ep in range(start, args.epochs + 1):
        model.train()
        t0, run, n = time.time(), 0.0, 0
        for it, (x, hm, w, _, _) in enumerate(dl):
            x = normalize_batch(x.to(device, non_blocking=True))
            hm, w = hm.to(device, non_blocking=True), w.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(x)
            loss = weighted_mse(pred.float(), hm, w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if is_vit:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); n += 1
            if it % 200 == 0:
                log(f"ep {ep} it {it}/{len(dl)} loss {run / n:.6f} lr {max(sched.get_last_lr()):.2e} "
                    f"{(it + 1) * args.bs / (time.time() - t0):.0f} img/s | {ram_info()}")
        xy, conf = predict(model, val_ds, device, flip=True)
        coco, pk = coco_ap(val_ds, xy, conf), pck(val_ds, xy)
        mins = (time.time() - t0) / 60
        log(f"== ep {ep}: loss {run / n:.6f} AP {coco['AP']:.4f} AP50 {coco['AP50']:.4f} "
            f"PCK@0.1(control) {pk['PCK@0.1']['control_joints']:.4f} ({mins:.1f} phút)")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([ep, run / n, max(sched.get_last_lr()), coco["AP"], coco["AP50"],
                                    coco["AP75"], coco["AR"], pk["PCK@0.1"]["control_joints"], mins])
        ck = {"model": core.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "scaler": scaler.state_dict(), "epoch": ep, "best": max(best, coco["AP"]),
              "backbone": args.backbone, "coco": coco}
        torch.save(ck, out / "last.pt")
        if coco["AP"] > best:
            best = coco["AP"]
            torch.save({"model": core.state_dict(), "backbone": args.backbone, "epoch": ep, "coco": coco},
                       out / "best.pt")
            log(f"   -> best.pt (AP {best:.4f})")
        del ck, xy, conf
        before = ram_info()
        release_memory()
        log(f"   sau epoch {ep}: {before} -> dọn: {ram_info()}")
        used = (time.time() - t_start) / 3600
        if args.max_hours and ep < args.epochs and used + (time.time() - t0) / 3600 > args.max_hours:
            log(f"===== Dừng sau epoch {ep}/{args.epochs}: đã dùng {used:.1f}h, giới hạn {args.max_hours}h. "
                f"Train tiếp bằng --resume-from {out / 'last.pt'}")
            break
    log(f"===== Xong: best AP {best:.4f}")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # ghi lại lỗi / Ctrl+C vào train.log trước khi thoát
        if LOG_FILE is not None and not isinstance(e, SystemExit):
            log(f"===== DỪNG do {type(e).__name__}: {e}\n{traceback.format_exc()}")
        raise
