"""Start the dashboard:  python -m src.dashboard.run   (the prediction API must be running: python -m src.serving.run)"""
from __future__ import annotations

import subprocess
import sys

from src.dashboard.api import load_settings


def main() -> int:
    port = load_settings()["server"]["port"]
    cmd = [sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py", "--server.port", str(port)]
    print(f"Dashboard: http://localhost:{port}")
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
