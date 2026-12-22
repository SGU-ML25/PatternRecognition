"""Sinh các bảng nhiều số của báo cáo từ file kết quả -> Report/chapters/bang/*.tex
    python Report/scripts/sinh_bang.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Report/chapters/bang"
RUN = {"resnet18": ROOT / "runs/20261002-1405_resnet18_kaggle", "vit_s": ROOT / "runs/20261208-1554_vit_s_kaggle",
       "mobileone_s1": ROOT / "runs/20261214-1116_mobileone_s1_kaggle"}
JOINT = ["Mũi", "Mắt trái", "Mắt phải", "Tai trái", "Tai phải", "Vai trái", "Vai phải", "Khuỷu trái",
         "Khuỷu phải", "Cổ tay trái", "Cổ tay phải", "Hông trái", "Hông phải", "Gối trái", "Gối phải",
         "Cổ chân trái", "Cổ chân phải"]


def vn(x, n=1):
    return f"{x:.{n}f}".replace(".", ",")


def table(name, caption, label, spec, head, rows):
    body = "\n".join("    " + " & ".join(r) + " \\\\" for r in rows)
    (OUT / f"{name}.tex").write_text(f"""% Sinh bởi Report/scripts/sinh_bang.py --- không sửa tay
\\begin{{table}}[H]
  \\centering
  \\small
  \\caption{{{caption}}}
  \\label{{{label}}}
  \\begin{{tabular}}{{{spec}}}
    \\toprule
    {head} \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table}}
""")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logs = {k: {int(r["epoch"]): r for r in csv.DictReader(open(v / k / "train_log.csv"))} for k, v in RUN.items()}
    rows = []
    for ep in (1, 2, 3, 5, 10, 11, 15, 20, 25, 30):
        r = [str(ep)]
        for k in RUN:
            x = logs[k].get(ep)
            r += [vn(1e4 * float(x["train_loss"]), 2), vn(100 * float(x["AP"])),
                  vn(100 * float(x["PCK@0.1_control"]))] if x else ["---"] * 3
        rows.append(r)
    table("epoch", "Diễn biến theo epoch. Loss nhân $10^4$; AP và PCK@0.1 (khớp điều khiển) tính theo \\%",
          "tab:epoch", "r rrr rrr rrr",
          "& \\multicolumn{3}{c}{\\textbf{ResNet18}} & \\multicolumn{3}{c}{\\textbf{ViT-S}} "
          "& \\multicolumn{3}{c}{\\textbf{MobileOne-S1}} \\\\\n"
          "    \\textbf{Epoch} & Loss & AP & PCK & Loss & AP & PCK & Loss & AP & PCK", rows)

    ev = {k: json.loads((v / f"eval_{k}.json").read_text())["pck"] for k, v in RUN.items()}
    keys = list(ev["resnet18"]["PCK@0.1"]["per_joint"])
    rows = [[JOINT[i]] + [vn(100 * ev[k][t]["per_joint"][j]) for t in ("PCK@0.05", "PCK@0.1", "PCK@0.2") for k in RUN]
            for i, j in enumerate(keys)]
    table("tung-khop", "PCK theo từng khớp (\\%). R = ResNet18, V = ViT-S, M = MobileOne-S1", "tab:tung-khop",
          "l rrr rrr rrr",
          "& \\multicolumn{3}{c}{\\textbf{@0.05}} & \\multicolumn{3}{c}{\\textbf{@0.1}} & "
          "\\multicolumn{3}{c}{\\textbf{@0.2}} \\\\\n    \\textbf{Khớp} & R & V & M & R & V & M & R & V & M", rows)

    res = json.loads((ROOT / "docs/action_clf/results.json").read_text())
    best = next(r for r in res if r["model"] == "rf" and r["win"] == 0.4)
    cm, names = best["cm"], ["idle", "left", "right", "flap", "dive"]
    rows = []
    for i, n in enumerate(names):
        p = cm[i][i] / sum(row[i] for row in cm)
        r = cm[i][i] / sum(cm[i])
        rows.append([f"\\texttt{{{n}}}", vn(p, 2), vn(r, 2), vn(2 * p * r / (p + r), 2), str(sum(cm[i]))])
    table("theo-lop", "Random Forest, cửa sổ 0,4\\,s: kết quả theo lớp (kiểm chéo LOSO)", "tab:theo-lop",
          "l rrr r", "\\textbf{Lớp} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1} & \\textbf{Số cửa sổ}",
          rows)

    ab = json.loads((ROOT / "runs/ablation_local/summary.json").read_text())["rows"]
    names = [("none", "Không tăng cường"), ("geom", "Hình học (xoay, phóng, dịch, lật)"),
             ("color", "Màu sắc và che ngẫu nhiên"), ("full", "Đầy đủ, $\\sigma=2$ (đang dùng)"),
             ("sigma1.5", "Đầy đủ, $\\sigma=1{,}5$"), ("sigma3", "Đầy đủ, $\\sigma=3$"),
             ("scratch", "Đầy đủ, không khởi tạo ImageNet")]
    rows = [[n, vn(100 * ab[k]["AP"]), vn(100 * ab[k]["AP50"]), vn(100 * ab[k]["PCK_control"]),
             vn(100 * ab[k]["PCK_upper"]), vn(1e4 * ab[k]["train_loss"], 2)] for k, n in names if k in ab]
    table("ablation", "Ablation thu nhỏ (ResNet18, 16.000 mẫu, 6 epoch, 1 seed). AP, PCK@0.1 tính theo \\%; loss nhân $10^4$",
          "tab:ablation", "l rrrrr", "\\textbf{Cấu hình} & \\textbf{AP} & \\textbf{AP50} & \\textbf{PCK điều khiển} & "
          "\\textbf{PCK thân trên} & \\textbf{Loss}", rows)


if __name__ == "__main__":
    main()
