# VIP Integrated Risk Dashboard

| Pathway                | Implementation used                                                                                                                      |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Posture                | VIP trained next-window Low/Medium/High model, window features and feedback state machine; optional calibrated pitch/roll decision rules |
| Fatigue                | AutoRobotics HR/RR → HRV → personal baseline → Low/Medium/High rules                                                                  |
| Frustration            | AutoRobotics Empatica baseline, cause-specific decision rules and escalating feedback                                                    |
| Mental demand          | AutoRobotics saved ML model                                                                                                              |
| Check-ins and research | VIP worker responses, persistence and agreement statistics                                                                               |

One dashboard, one Polar H10 browser connection for both posture and fatigue,
and one shared feedback feed. Browser speech is opt-in; no voice model download is
needed for the combined application. Historical charts remain available.

## Quick start

Python 3.11 or 3.12 recommended. Run these commands inside the extracted `VIP_Integrated` folder:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --demo
```

Open **http://127.0.0.1:8000**. This demo generates synthetic signals and runs the actual
posture model, fatigue engine, frustration rules and feedback gates. One real second
represents approximately one sensor minute; it repeats after a simulated hour.
The simulation label is shown explicitly. Click **Enable spoken feedback** if desired.

### Mobile supervisor view

Open `http://127.0.0.1:8000/mobile` for the phone-friendly crew view and
`http://127.0.0.1:8000/mobile-qr` for a QR code that opens it on this same computer.
The server stays bound to localhost. A QR containing `127.0.0.1` will not open this
computer's page when scanned by a phone; phone access requires deliberately binding
the server to the local network and using the computer's LAN IP. The QR page loads
QRCode.js from a CDN; the mobile view itself uses the existing same-origin dashboard API.

This is a supervisor crew view that sorts available sessions by latest risk and shows
details when tapped. The prototype does not provide worker accounts, authentication,
private per-worker access, acknowledgement persistence, push notifications, or escalation
delivery. It also does not use HTTPS. Use only on a trusted local network and do not
expose the server port publicly. A production rollout requires secure hosting and
authenticated worker/supervisor roles before using real worker data.

## Real sensors

1. Start `python run.py` without `--demo`.
2. In Chrome or Edge, open the **Posture** tab, click **Connect Polar H10**, then
   **Start session**. The same Bluetooth connection streams heartbeats for fatigue.
   No separate `polar_coach.py` process is needed. Close other apps connected to the strap.
3. Posture defaults to the supplied ML model. Its input assumes the original chest-axis
   orientation; the first window collects a reference pose. To use the alternative
   calibrated pitch/roll rules, run `python run.py --posture-mode dbr`, hold neutral for
   the first calibration phase, then lean forward for the second as prompted.
4. Fatigue establishes its personal baseline over approximately four minutes. Low and
   Medium do not trigger high-risk feedback. Three High predictions trigger feedback;
   Low/Medium resets the count. Fatigue predictions are minute-level; posture windows
   contain ten downsampled readings, approximately one second.
5. For live frustration and mental demand, configure your AWS credentials in the shell
   or normal AWS credential chain and run in a second terminal:

```bash
python backend/avro_stream_poller_with_ml.py
```

The Empatica poller serves port **7000**; the dashboard serves **8000**.
Override the dashboard's upstream URL with `BIOMARKER_API_URL`; override its port using
`python run.py --port 8001`.

### Frustration inputs

The newer source's frustration pathway is **rule-based, not its older frustration ML
model**. It uses EDA, SCR, HR, RMSSD, SDNN and task observations against a three-minute
personal baseline. The integrated panel shows missing inputs rather than treating them
as Low. The first baseline samples are pending.

Expand **Task context for frustration rules**, enter the exact live Empatica participant
ID, and enter repeated failures, delay percentage, interruptions, waiting time and
clarification requests. Zero means observed none. Saved observations apply to new
samples for five minutes and must be renewed. The S3 feed must actually contain the
required physiological measurements; missing SCR/HRV cannot be supplied by this form.
Polar HRV is deliberately not substituted for Empatica measurements.

Frustration feedback uses three consecutive High minute samples with cause-specific
check-in, micro-break and continuing-High escalation. Duplicate timestamps do not count;
participant changes and gaps over 90 seconds reset the dashboard coach. Missing model
predictions retain the source engine's skip policy. If the poller catches up several
minutes at once, `/latest` exposes only the newest sample; gaps reset the feedback gate
rather than inventing missing predictions.

## Project layout

- `run.py`: combined launcher.
- `backend/`: server, ingest, fatigue/frustration rules, bridges and check-ins.
- `frontend/`: only files published by the HTTP server.
- `posture/`: original VIP posture dataset, models, training, evaluation and documentation.
- `models/`: AutoRobotics biomarker artifacts; only mental demand is loaded at runtime.
- `tests/`, `pytest.ini`: original rule/check-in tests plus integration coverage.
- `docs/MERGE_NOTES.md`: merge choices and validation details.
- `docs/SOURCE_*.md`: original READMEs, retained as historical references; their old
  commands and default ports do not override this README.

The combined app publishes `/api/dashboard-data`, `/api/live-status`, `/api/posture/*`,
`/api/fatigue/latest`, `/api/fatigue/beats`, `/api/feedback`, `/api/checkin/*` and
`/api/task-context`. Check-ins persist under `backend/live_output/`.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The saved posture pickle was produced with scikit-learn 1.9.0, while the biomarker
models use 1.8.0. For the combined runtime, posture inference uses an exact numerical
export of the original scaler and logistic-regression coefficients in
`posture/models/posture_risk_portable.json`. It does not retrain or change the model.
Original joblib artifacts remain included. After deliberately retraining posture,
regenerate the portable artifact using its training environment:

```bash
python posture/posture_ml/portable.py posture/models/posture_risk_forecast_model.joblib posture/models/posture_risk_forecast_model_metadata.json posture/models/posture_risk_portable.json
```

## Scope and retained tools

This is a local, single-worker live-monitoring prototype with historical multi-worker
views. It is not an authenticated multi-user deployment. Hardware Bluetooth and live
AWS access require testing on your actual devices and account.

The original standalone Polar CLI (`backend/polar_coach.py`) is retained for offline
rule research and recording replay; it still includes the older posture rules and is
**not** the combined application's posture path. Do not run it against the same live
strap while the combined dashboard is connected. The original EXG bundle is retained
but its separate connection panel is not mounted in the combined UI.

Optional standalone speech dependencies are in `requirements-voice.txt`; Python BLE
recording dependencies are in `requirements-polar.txt`. The old posture replay is a
separate port-7002 utility, not the merged demo. `backend/retrain_from_checkins.py` remains
an explicit research command; changing an older frustration ML artifact has no effect
on the active rule-based frustration pathway.

Historical fatigue/stress composite chart scores are heuristic proxies, distinct from
the live Polar fatigue panel. Models and rules remain research prototypes; a merge
does not establish new predictive accuracy or real-world validation.
