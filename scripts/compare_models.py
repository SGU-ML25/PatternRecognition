"""Gộp kết quả các lần train trong runs/ thành bảng + biểu đồ so sánh model.

  python scripts/compare_models.py              # đọc runs/*/eval_*.json
  python scripts/compare_models.py --latency    # đo thêm tốc độ trên máy này (cần runs/*/<backbone>/best.pt)

Kết quả: report/model_compare/{compare.md, compare.png}
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))


def local_latency(ckpt, n=100):
    """ms cho một khung như server chạy thật: batch 2 (ảnh gốc + lật)."""
    import torch
    from model import PoseNet, reparameterize
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = PoseNet(ck["backbone"], pretrained=False)
    m.load_state_dict(ck["model"])
    m = reparameterize(m.eval()).to(dev)
    x = torch.randn(2, 3, 256, 256, device=dev)
    with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"):
        for _ in range(10):
            m(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            m(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000, dev


def collect(runs_dir):
    """Mỗi backbone lấy lần chạy mới nhất (tên thư mục bắt đầu bằng thời gian)."""
    best = {}
    for f in sorted(Path(runs_dir).glob("*/eval_*.json")):
        ev = json.loads(f.read_text())
        best[ev["backbone"]] = (f.parent, ev)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "report" / "model_compare"))
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    runs = collect(args.runs)
    if not runs:
        raise SystemExit(f"Không thấy eval_*.json trong {args.runs}")

    rows, dev = [], None
    for name, (d, ev) in sorted(runs.items(), key=lambda kv: kv[1][1]["coco"]["AP"]):
        per = ev["pck"]["PCK@0.1"]["per_joint"]
        params = ev.get("params_M")
        ckpt = d / name / "best.pt"
        if params is None or args.latency:
            from model import PoseNet
            params = params or sum(p.numel() for p in PoseNet(name, pretrained=False).parameters()) / 1e6
        lat = None
        if args.latency and ckpt.exists():
            lat, dev = local_latency(ckpt)
        rows.append({"model": name, "epoch": ev.get("epoch"), "params": params, "AP": ev["coco"]["AP"] * 100,
                     "AP50": ev["coco"]["AP50"] * 100, "AP75": ev["coco"]["AP75"] * 100,
                     "pck": ev["pck"]["PCK@0.1"]["control_joints"] * 100,
                     "elbow": (per["left_elbow"] + per["right_elbow"]) * 50,
                     "wrist": (per["left_wrist"] + per["right_wrist"]) * 50, "lat": lat, "run": d.name})

    md = ["| Model | Epoch tốt nhất | Tham số (M) | AP | AP50 | AP75 | PCK@0.1 điều khiển | PCK khuỷu | PCK cổ tay | "
          "Tốc độ (ms/khung) | Lần chạy |", "|" + "---|" * 11]
    for r in rows:
        lat = f"{r['lat']:.1f}" if r["lat"] else "-"
        md.append(f"| {r['model']} | {r['epoch']} | {r['params']:.1f} | {r['AP']:.1f} | {r['AP50']:.1f} | {r['AP75']:.1f} | "
                  f"{r['pck']:.1f} | {r['elbow']:.1f} | {r['wrist']:.1f} | {lat} | {r['run']} |")
    if dev:
        md += ["", f"Tốc độ đo trên máy này ({dev}), batch 2 (ảnh gốc + lật)."]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["model"] for r in rows]
    panels = [("AP", "COCO AP (%)"), ("wrist", "PCK@0.1 cổ tay (%)"), ("params", "Tham số (triệu)")]
    if all(r["lat"] for r in rows):
        panels.append(("lat", f"ms/khung ({dev})"))
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.8))
    for a, (key, title) in zip(axes, panels):
        bars = a.bar(names, [r[key] for r in rows], color="#2a78d6")
        a.bar_label(bars, fmt="%.1f", fontsize=8)
        a.set_title(title, fontsize=10)
        a.tick_params(axis="x", rotation=20)
        a.margins(y=0.12)
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=150)
    print("\n".join(md))
    print(f"\nĐã ghi {out}/compare.{{md,png}}")


if __name__ == "__main__":
    main()
