"""Start the combined application: python run.py [--demo] [--port 8000]."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--demo', action='store_true', help='synthetic sensors; no AWS or Bluetooth needed')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--posture-mode', choices=['ml', 'dbr'], default='ml')
    args = p.parse_args()
    env = dict(os.environ, DASHBOARD_PORT=str(args.port), POSTURE_LIVE_MODE=args.posture_mode)
    command = [sys.executable, str(Path(__file__).resolve().parent/'backend/serve_dashboard.py')]
    if args.demo:
        command.append('--demo')
    try:
        raise SystemExit(subprocess.call(command, env=env))
    except KeyboardInterrupt:
        pass
