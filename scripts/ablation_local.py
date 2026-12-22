"""Ablation thu nhỏ chạy được trên laptop: 4 mức tăng cường + 1 cấu hình không khởi tạo ImageNet.
    .venv/bin/python scripts/ablation_local.py <thư mục tạm cho checkpoint>
Log và kết quả chép vào runs/ablation_local/<cấu hình>/; bảng tóm tắt ở runs/ablation_local/summary.json.
"""
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/ablation_local"
SAMPLES, EPOCHS, BS, SEED = 16000, 6, 32, 0
CONFIGS = {"none": ["--aug", "none"], "geom": ["--aug", "geom"], "color": ["--aug", "color"],
           "full": ["--aug", "full"], "scratch": ["--aug", "full", "--scratch"],
           "sigma1.5": ["--aug", "full", "--sigma", "1.5"], "sigma3": ["--aug", "full", "--sigma", "3"]}


def run(*cmd):
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True)


def main(tmp):
    rows = {}
    for name, extra in CONFIGS.items():
        ckpt, dst = Path(tmp) / name, OUT / name
        dst.mkdir(parents=True, exist_ok=True)
        if not (dst / "result.json").exists():
            shutil.rmtree(ckpt, ignore_errors=True)
            run("training/train.py", "--backbone", "resnet18", "--epochs", EPOCHS, "--bs", BS, "--limit", SAMPLES,
                "--seed", SEED, "--workers", 6, "--out", ckpt, *extra)
            # đánh giá model ở epoch cuối (không chọn epoch theo val)
            last = __import__("torch").load(ckpt / "last.pt", map_location="cpu", weights_only=False)
            __import__("torch").save({k: last[k] for k in ("model", "backbone", "epoch")}, ckpt / "final.pt")
            run("training/evaluate.py", "--ckpt", ckpt / "final.pt", "--out", dst / "result.json")
            for f in ("train.log", "train_log.csv"):
                shutil.copy(ckpt / f, dst / f)
            (ckpt / "last.pt").unlink()
        r = json.loads((dst / "result.json").read_text())
        losses = [float(x["train_loss"]) for x in csv.DictReader(open(dst / "train_log.csv"))]
        rows[name] = {"AP": r["coco"]["AP"], "AP50": r["coco"]["AP50"],
                      "PCK_control": r["pck"]["PCK@0.1"]["control_joints"],
                      "PCK_upper": r["upper_body"]["PCK@0.1"], "train_loss": losses[-1]}
        (OUT / "summary.json").write_text(json.dumps(
            {"samples": SAMPLES, "epochs": EPOCHS, "batch": BS, "seed": SEED, "rows": rows}, indent=2))
        print("XONG", name, rows[name], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
