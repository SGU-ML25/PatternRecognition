"""Chụp toàn màn hình sau N giây (cho lúc đứng xa máy, không với tới bàn phím). GNOME/Wayland qua xdg-desktop-portal.

  .venv/bin/python scripts/screenshot_delay.py --delay 10 --count 3 --every 8 --out Report/figures/ui --prefix game

Lần đầu GNOME có thể hỏi quyền chụp màn hình: bấm cho phép. Chạy bằng python hệ thống nếu venv không có `gi`:
  python3 scripts/screenshot_delay.py ...
"""
import argparse
import shutil
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

import gi
gi.require_version("Gio", "2.0")
from gi.repository import Gio, GLib  # noqa: E402


def grab():
    bus = Gio.bus_get_sync(Gio.BusType.SESSION)
    loop, out = GLib.MainLoop(), {}
    token = f"sky{int(time.time() * 1000)}"
    sender = bus.get_unique_name()[1:].replace(".", "_")
    path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"

    def on_resp(_c, _s, _p, _i, _sig, params):
        code, res = params.unpack()
        out["uri"] = res.get("uri") if code == 0 else None
        loop.quit()
    bus.signal_subscribe("org.freedesktop.portal.Desktop", "org.freedesktop.portal.Request", "Response",
                         path, None, Gio.DBusSignalFlags.NONE, on_resp)
    bus.call_sync("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
                  "org.freedesktop.portal.Screenshot", "Screenshot",
                  GLib.Variant("(sa{sv})", ("", {"handle_token": GLib.Variant("s", token),
                                                  "interactive": GLib.Variant("b", False)})),
                  None, Gio.DBusCallFlags.NONE, -1)
    GLib.timeout_add_seconds(30, loop.quit)
    loop.run()
    return unquote(urlparse(out["uri"]).path) if out.get("uri") else None


ap = argparse.ArgumentParser()
ap.add_argument("--delay", type=float, default=10, help="giây chờ trước ảnh đầu")
ap.add_argument("--count", type=int, default=1)
ap.add_argument("--every", type=float, default=8, help="giây giữa các ảnh")
ap.add_argument("--out", default=".")
ap.add_argument("--prefix", default="shot")
a = ap.parse_args()
Path(a.out).mkdir(parents=True, exist_ok=True)
time.sleep(a.delay)
for i in range(a.count):
    src = grab()
    if not src:
        raise SystemExit("Không chụp được (bị từ chối quyền?)")
    dst = Path(a.out) / f"{a.prefix}_{i + 1}.png"
    shutil.move(src, dst)
    print("đã lưu", dst, flush=True)
    if i < a.count - 1:
        time.sleep(a.every)
