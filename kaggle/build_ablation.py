"""Dựng notebook ablation từ skypose_train_kaggle.py: giữ phần chuẩn bị, thay phần train/đánh giá bằng vòng lặp
qua các mức tăng cường. Chỉ dùng thư viện chuẩn:  python kaggle/build_ablation.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "skypose_train_kaggle.py").read_text()

head = src[:src.index("# %% [markdown]\n# ## 6. Huấn luyện")]
tail = src[src.index("# %% [markdown]\n# ## 9. Đóng gói"):]

head = head.replace("# # SkyPose — Train model Pose Estimation trên Kaggle (chạy code từ GitHub)",
                    "# # SkyPose — Ablation tăng cường dữ liệu trên Kaggle (chạy code từ GitHub)")
head, n1 = re.subn(r'^BACKBONE = .*$', 'BACKBONE = "resnet18"\nAUGS = ["none", "geom", "color", "full"]  '
                   '# chạy không kịp 12h thì chia làm 2 phiên', head, count=1, flags=re.M)
head, n2 = re.subn(r'^EPOCHS = .*$', 'EPOCHS = 8               # như nhau cho mọi mức; ~16 phút/epoch trên T4 x2',
                   head, count=1, flags=re.M)
head, n3 = re.subn(r'_\{BACKBONE\}_\{', '_ablation_{', head, count=1)
assert n1 == n2 == n3 == 1

body = '''# %% [markdown]
# ## 6. Train + đánh giá từng mức tăng cường
# Kết quả: `ablation_<mức>.json` (không đặt tên `eval_*` để không lẫn với kết quả model chính) và bảng tóm tắt.

# %%
rows = []
for aug in AUGS:
    if not OK:
        break
    ckpt, res = OUT / aug, OUT / f"ablation_{aug}.json"
    cmd = [sys.executable, TRAIN / "train.py", "--backbone", BACKBONE, "--aug", aug, "--epochs", EPOCHS,
           "--bs", BATCH_SIZE, "--out", ckpt]
    if SMOKE_TEST:
        cmd += ["--limit", 320, "--eval-limit", 200]
    OK = run(f"04_train_{aug}", cmd)
    if OK:
        OK = run(f"05_evaluate_{aug}", [sys.executable, TRAIN / "evaluate.py", "--ckpt", ckpt / "best.pt", "--out", res])
    if OK:
        r = json.loads(res.read_text())
        rows.append((aug, r["coco"]["AP"], r["pck"]["PCK@0.1"]["control_joints"], r["upper_body"]["PCK@0.1"]))
        (ckpt / "last.pt").unlink(missing_ok=True)
        table = "| Tăng cường | COCO AP | PCK@0.1 điều khiển | PCK@0.1 nửa thân trên |\\n|---|---|---|---|\\n"
        table += "".join(f"| {a} | {x*100:.1f} | {y*100:.1f} | {z*100:.1f} |\\n" for a, x, y, z in rows)
        (OUT / "ablation.md").write_text(table)
        print(table)

'''

cells, kind, buf = [], None, []


def flush():
    text = "\n".join(buf).strip("\n")
    if kind == "md":
        text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
    elif kind == "code" and text:
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": text.splitlines(True)})


for line in (head + body + tail).splitlines():
    if line.startswith("# %%"):
        flush()
        kind, buf = ("md" if "[markdown]" in line else "code"), []
    else:
        buf.append(line)
flush()
for i, c in enumerate(cells):
    c["id"] = f"abl{i:02d}"
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}}}
out = HERE / "skypose_ablation.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print(f"{out} ({len(cells)} cells)")
