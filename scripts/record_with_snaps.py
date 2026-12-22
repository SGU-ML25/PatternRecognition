"""Chạy scripts/record_session.py và tự chụp ảnh giao diện (không sửa record_session.py).

Dùng đúng các tham số của record_session.py; chỉ thêm --snap-dir mặc định data/snapshots/<người>_<khoảng cách>_<thời gian>/
để đứng xa máy vẫn có ảnh minh hoạ (ui_chuanbi, ui_idle, ui_left, ui_right, ui_flap, ui_dive).

  SKYPOSE_CKPT=checkpoints/resnet18/best.pt .venv/bin/python scripts/record_with_snaps.py --person ten --distance 1m --rounds 4
"""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_session  # noqa: E402


def _opt(name, default):
    a = sys.argv
    for i, x in enumerate(a):
        if x == name and i + 1 < len(a):
            return a[i + 1]
        if x.startswith(name + "="):
            return x.split("=", 1)[1]
    return default


if "--snap-dir" not in " ".join(sys.argv) and _opt("--mode", "guided") == "guided":
    stamp = f"{_opt('--person', 'p1')}_{_opt('--distance', '1m')}_{datetime.now():%Y%m%d-%H%M%S}"
    sys.argv += ["--snap-dir", str(Path(__file__).resolve().parents[1] / "data" / "snapshots" / stamp)]
record_session.main()
