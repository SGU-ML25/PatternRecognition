"""Đo độ trễ từ đầu đến cuối: Chrome headless (webcam giả) -> web/pose.js -> server -> vẽ khung xương.

    .venv/bin/python -m analysis.latency_e2e          # cần google-chrome, data/coco/val2017

Không tính được trễ của cảm biến camera và màn hình. Kết quả: docs/feature_eval/latency_e2e.json
"""
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[1]
PORT, CDP = 8799, 9333
MODELS = {"resnet18": "checkpoints/resnet18/best.pt", "vit_s": "checkpoints/vit_s/best.pt",
          "mobileone_s1": "checkpoints/mobileone_s1/best.pt"}
N_WARM, N = 50, 300

# Bọc các hàm của PoseClient để lấy mốc thời gian, không sửa mã của game
HOOK = """(async () => {
  const { PoseClient } = await import('./pose.js');
  const p = PoseClient.prototype, send = p._send, on = p._onResult;
  window.__rows = []; let t0, t1;
  p._send = function () {
    if (!this._wrapped && this.ws) {
      const raw = this.ws.send.bind(this.ws);
      this.ws.send = (b) => { t1 = performance.now(); raw(b); };
      this._wrapped = true;
    }
    t0 = performance.now(); send.call(this);
  };
  p._onResult = function (r) {
    const a = t0, b = t1, c = performance.now();
    const realSend = this._send; this._send = () => {};   // tách phần vẽ khỏi khung kế tiếp
    on.call(this, r);
    const d = performance.now(); this._send = realSend;
    window.__rows.push({ encode: b - a, rtt: c - b, server: r.latency_ms, draw: d - c, total: d - a,
                         present: r.control.present });
    this._send();
  };
  document.getElementById('btn-cam').click();
})()"""


def make_video(path):
    """Ảnh một người trong val2017 đặt giữa khung 640x480, lặp lại (định dạng y4m cho webcam giả)."""
    z = np.load(ROOT / "data/crops/val_index.npz")
    vis = (z["keypoints"][:, :, 2] > 0).sum(1)
    i = int(np.flatnonzero((vis >= 15) & (z["side"] > 300) & (z["side"] < 600))[3])
    img = cv2.imread(str(ROOT / "data/coco/val2017" / f"{z['image_id'][i]:012d}.jpg"))
    (cx, cy), s = z["center"][i], float(z["side"][i])
    M = np.float32([[480 / s, 0, 320 - cx * 480 / s], [0, 480 / s, 240 - cy * 480 / s]])
    frame = cv2.warpAffine(img, M, (640, 480))
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).tobytes()
    with open(path, "wb") as f:
        f.write(b"YUV4MPEG2 W640 H480 F30:1 Ip A1:1 C420jpeg\n")
        for _ in range(30):
            f.write(b"FRAME\n" + yuv)


def wait_http(url):
    for _ in range(120):
        try:
            return urllib.request.urlopen(url, timeout=2).read()
        except OSError:
            time.sleep(0.5)
    raise TimeoutError(url)


async def drive(ws_url):
    async with websockets.connect(ws_url, max_size=None) as ws:
        n = 0

        async def call(method, **params):
            nonlocal n
            n += 1
            await ws.send(json.dumps({"id": n, "method": method, "params": params}))
            while True:
                m = json.loads(await ws.recv())
                if m.get("id") == n:
                    return m["result"]

        async def js(expr):
            r = await call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True)
            assert "exceptionDetails" not in r, r["exceptionDetails"]
            return r["result"].get("value")

        await call("Page.navigate", url=f"http://127.0.0.1:{PORT}/")
        await asyncio.sleep(3)
        renderer = await js("(() => { const g = document.createElement('canvas').getContext('webgl2');"
                            "return g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL) })()")
        print("WebGL:", renderer, flush=True)
        await js(HOOK)
        for _ in range(240):
            if await js("window.__rows.length") >= N_WARM + N:
                break
            await asyncio.sleep(0.5)
        rows = await js("window.__rows")
        if len(rows) < N_WARM + N:
            print({k: float(np.median([r[k] for r in rows])) for k in ("encode", "rtt", "server", "draw", "total")})
        assert len(rows) >= N_WARM + N, f"chỉ có {len(rows)} khung"
        return rows[N_WARM:N_WARM + N]


def measure(ckpt, video, profile):
    env = {**os.environ, "SKYPOSE_CKPT": str(ROOT / ckpt)}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "server.app:app", "--port", str(PORT),
                               "--log-level", "warning"], cwd=ROOT, env=env)
    chrome = None
    try:
        wait_http(f"http://127.0.0.1:{PORT}/api/health")
        chrome = subprocess.Popen(["google-chrome", "--headless=new", "--use-angle=gl-egl", "--enable-gpu", "--ignore-gpu-blocklist",
                                   f"--remote-debugging-port={CDP}",
                                   f"--user-data-dir={profile}", "--no-first-run", "--use-fake-ui-for-media-stream",
                                   "--use-fake-device-for-media-stream", f"--use-file-for-fake-video-capture={video}",
                                   "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        tabs = json.loads(wait_http(f"http://127.0.0.1:{CDP}/json"))
        ws_url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
        rows = asyncio.run(drive(ws_url))
    finally:
        for p in (chrome, server):
            if p:
                p.terminate()
                p.wait(timeout=20)
    out = {k: {"median": float(np.median([r[k] for r in rows])), "p95": float(np.percentile([r[k] for r in rows], 95))}
           for k in ("encode", "rtt", "server", "draw", "total")}
    out["present_pct"] = 100 * sum(r["present"] for r in rows) / len(rows)
    return out


def main():
    tmp = Path(tempfile.mkdtemp())
    try:
        video = tmp / "person.y4m"
        make_video(video)
        res = {"frames": N, "models": {}}
        for name, ckpt in MODELS.items():
            res["models"][name] = measure(ckpt, video, tmp / f"chrome_{name}")
            print(name, json.dumps(res["models"][name]), flush=True)
        (ROOT / "docs/feature_eval/latency_e2e.json").write_text(json.dumps(res, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
