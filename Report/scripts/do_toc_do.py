"""Đo độ trễ suy luận của các backbone trên máy hiện tại (đúng như server: batch 2 do flip-test).
    .venv/bin/python Report/scripts/do_toc_do.py
Trọng số không ảnh hưởng tốc độ nên model được tạo với pretrained=False. Ghi Report/scripts/toc_do.json.
"""
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "training"))
from model import PoseNet, reparameterize  # noqa: E402


def median_ms(m, dev, n):
    m = m.to(dev)
    x = torch.randn(2, 3, 256, 256, device=dev)
    ts = []
    with torch.inference_mode(), torch.autocast(dev, enabled=dev == "cuda"):
        for _ in range(20 if dev == "cuda" else 3):
            m(x)
        for _ in range(n):
            t = time.perf_counter()
            m(x).cpu()
            ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000


res = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "models": {}}
for name in ("resnet18", "vit_s", "mobileone_s1"):
    m = reparameterize(PoseNet(name, pretrained=False).eval())
    res["models"][name] = {"params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                           "gpu_ms": median_ms(m, "cuda", 200), "cpu_ms": median_ms(m, "cpu", 30)}
    print(name, res["models"][name])
(HERE / "toc_do.json").write_text(json.dumps(res, indent=2))
