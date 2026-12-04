# CHAP: Construction Health and Alert Platform

CHAP combines four worker-state models into one system:

| Model | Sensors | What it is | Team |
| --- | --- | --- | --- |
| Posture | Polar H10 chest accelerometer | Logistic regression forecasting next-second trunk-lean risk | Posture team |
| Fatigue | Polar H10 heartbeats (or wrist beats) | HRV rules against a personal baseline | Fatigue / Team 3 |
| Stress / frustration | Empatica wrist EDA and skin temperature | Extra-Trees on 12 window features | Team 3 |
| Cognitive load | Empatica wrist EDA and skin temperature | SVC from the original biomarker package | Biomarker package |

Each model sits behind the same adapter interface. CHAP computes all four on one 30 s window every 10 s, fuses them into one combined risk with interaction rules, and raises one stream of alerts. It follows each alert until the worker's risk drops. One dashboard and one mobile app replace the earlier separate dashboards.

Design, evaluation and decisions: [docs/CHAP_ARCHITECTURE.md](docs/CHAP_ARCHITECTURE.md).

## Run it

Python 3.12 (3.11 works).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py --demo
```

Then open:

- **http://127.0.0.1:8000**: the supervisor dashboard.
- **http://127.0.0.1:8000/m/**: the mobile app for workers and supervisors.

`--demo` adds a simulated five-person crew, labelled "demo" everywhere it appears. It starts with 30 minutes of history, and each worker shows a different pattern:

- W01: steady.
- W02: repeated forward bending.
- W03: building fatigue.
- W04: stress episodes under high load.
- W05: tired and bending on a hot site.

In that history the simulated workers and supervisor answer most alerts, so the closed loop is already visible. Alerts raised after start-up are left for you to answer in the dashboard or the phone app.

Use `--speed 4` to run the crew four times faster than real time. Use `--replay-posture 7` to also replay the posture team's real recording for participant 7.

## Real sensors

- **Polar H10 (posture and fatigue).** In Chrome or Edge, open **System → Connect a Polar H10** on the dashboard, or **Connect my chest strap** in the mobile app's menu. One Bluetooth connection streams the accelerometer and the heartbeats. Then calibrate the posture model:
  1. Open the worker's detail view and choose **Posture calibration**.
  2. Stand upright for the neutral pose.
  3. Lean forward when prompted.
- **Empatica EmbracePlus (stress and cognitive load).** Empatica uploads raw files to S3 every 30 minutes, so this data always arrives late. `tools/empatica_bridge.py` sends it to CHAP in *batch* mode. In batch mode CHAP scores every window and records the alerts that would have fired, but never sends them to anyone. The device has no real-time route: see [docs/REALTIME_RESEARCH.md](docs/REALTIME_RESEARCH.md).

  ```bash
  python tools/empatica_bridge.py --list                                # who has data today and yesterday
  python tools/empatica_bridge.py --participant 11 --as W11 --poll 60   # keep sending new files
  ```

  The bridge reads AWS keys from the environment or `.env`. Enrollment names can identify people, so CHAP only ever receives the anonymised ID given with `--as`. Without `--as`, the ID is a hash of the enrollment name.
- **Any other device** can post samples to `/api/ingest` or `/predict`. The format is in [chap/schema.py](chap/schema.py).

## Logins and HTTPS

On `127.0.0.1` with no secret set, logins are off for development. Any other address requires them:

```bash
# .env (never committed)
CHAP_SECRET=<32+ random characters>
CHAP_SUPERVISOR_PASSWORD=<supervisor password>
```

```bash
python run.py --host 0.0.0.0 --certfile cert.pem --keyfile key.pem
python run.py --worker-code W03      # print W03's code for the mobile login
```

- Supervisors see the whole crew.
- A worker signs in with their ID and code and sees only their own data.
- Web Bluetooth and the mobile app's offline mode both need HTTPS when not on localhost.

## Layout

```
run.py                 start the server
config/chap.json       window, weights, interaction rules, alert timing, forecast, breaks
chap/                  the combined system
  schema.py            shared input / output format
  features.py          time sync and shared features, computed once per window
  adapters/            one adapter per model: required_features(), predict()
  risk.py fusion.py    the 1-4 risk scale; weighted composite plus interaction rules
  alerts.py            unified alerts, escalation, adaptive personal thresholds
  insights.py          forecast, break recommender, end-of-shift summary
  engine.py store.py   pipeline and SQLite storage
  api.py auth.py       FastAPI app (/predict, /api/...) and logins
  simulate.py          demo crew and the posture recording replay
team_models/           each team's model, training code, saved Pipeline and model card
web/                   dashboard;  web/m/ mobile PWA (worker and supervisor views)
tools/                 Empatica S3 bridge
tests/                 CHAP tests; the teams' own tests are in team_models/
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
node --test tests/js/polar.test.mjs    # Polar H10 frame parsing
```

The tests cover:

- adapters against each team's standalone code;
- the shared format and clocks;
- latency;
- sensor and model failures;
- fusion, alerts and the closed loop;
- real posture recordings replayed through CHAP;
- the API, logins and the Empatica bridge.

The real frustration sessions stay out of git. To run that test too, set `CHAP_FRUSTRATION_DATA` to a local copy.

## Data

Study data, the SQLite database and recordings live under `.local/`, which git ignores. Never commit participant data, enrollment names or device serials.
