"""Start CHAP: the API, the dashboard (/) and the mobile app (/m/).

    python run.py                       real sensors only, http://127.0.0.1:8000
    python run.py --demo                plus a simulated five-worker crew (labelled "demo")
    python run.py --demo --speed 4      the simulated crew runs 4x faster than real time
    python run.py --replay-posture 5    also replay posture participant 5's real recording as "P05"
    python run.py --worker-code W03     print W03's mobile login code (needs CHAP_SECRET)

On a network address, logins are required: set CHAP_SECRET (16+ characters) and
CHAP_SUPERVISOR_PASSWORD, and serve over HTTPS (--certfile/--keyfile, or a TLS reverse proxy).
Web Bluetooth and the mobile app's offline support also need HTTPS away from localhost.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / ".local"


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", help="SQLite file (default .local/chap.sqlite3; demo: .local/chap-demo.sqlite3, reset each start)")
    parser.add_argument("--config", help="CHAP config JSON (default config/chap.json)")
    parser.add_argument("--demo", action="store_true", help="run the simulated crew")
    parser.add_argument("--speed", type=float, default=1.0, help="demo sensor seconds per real second")
    parser.add_argument("--history", type=float, default=30.0, help="demo minutes generated before start")
    parser.add_argument("--replay-posture", type=int, metavar="PARTICIPANT",
                        help="replay a recorded posture session (team_models/posture/data)")
    parser.add_argument("--certfile")
    parser.add_argument("--keyfile")
    parser.add_argument("--worker-code", metavar="ID", help="print the login code for an anonymised ID and exit")
    args = parser.parse_args(argv)

    from chap.api import create_app, is_loopback
    from chap.auth import Auth
    from chap.config import load_config
    from chap.engine import CHAPEngine
    from chap.store import Store

    if args.worker_code:
        if not os.environ.get("CHAP_SECRET"):
            sys.exit("Set CHAP_SECRET first; codes are derived from it.")
        print(Auth(required=False).worker_code(args.worker_code))
        return

    local = is_loopback(args.host)
    auth = Auth(required=None if local else True)
    if not local and not args.certfile:
        print("WARNING: serving on a network address without --certfile. Put a TLS reverse proxy in front.")

    db = Path(args.db) if args.db else LOCAL / ("chap-demo.sqlite3" if args.demo else "chap.sqlite3")
    if args.demo and not args.db:
        for suffix in ("", "-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)
    engine = CHAPEngine(load_config(args.config) if args.config else None, Store(db))

    if args.replay_posture is not None:
        from chap.simulate import replay_posture_csv
        pid = f"P{args.replay_posture:02d}"
        replay_posture_csv(engine, pid, args.replay_posture, start_t=time.time() - 3 * 3600)
        print(f"Replayed posture participant {args.replay_posture} as {pid}.")

    if args.demo:
        from chap.simulate import CrewSimulator
        print(f"Demo: generating {args.history:.0f} minutes of simulated crew history...")
        CrewSimulator(engine, speed=args.speed, history_minutes=args.history).start_thread()

    import uvicorn
    app = create_app(engine, auth, demo=args.demo)
    scheme = "https" if args.certfile else "http"
    shown = "localhost" if local else args.host
    print(f"CHAP dashboard  {scheme}://{shown}:{args.port}/\nMobile app      {scheme}://{shown}:{args.port}/m/\n"
          f"Logins          {'required' if auth.required else 'off (local only)'}\nDatabase        {db}")
    uvicorn.run(app, host=args.host, port=args.port, ssl_certfile=args.certfile, ssl_keyfile=args.keyfile,
                log_level="warning")


if __name__ == "__main__":
    main()
