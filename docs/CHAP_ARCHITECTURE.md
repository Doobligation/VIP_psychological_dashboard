# CHAP architecture and report

This report covers how the four team models became one system and what each part does. It also lists the decisions made along the way, how the models score, and what is still weak. Section numbers in brackets refer to the CHAP assignment brief.

## 1. What came together

| Source | What it contributed |
| --- | --- |
| Posture team ([gleecode04/VIP_psycosocial_dashboard](https://github.com/gleecode04/VIP_psycosocial_dashboard)) | Next-second posture risk model (logistic regression, LOPO-selected), the recorded posture sessions, posture feedback rules (3 consecutive High), pitch/roll decision rules with two-phase calibration |
| AutoRobotics ([andrewlangie/autorobotics-construction](https://github.com/andrewlangie/autorobotics-construction)) | Fatigue framework rules on HRV, frustration cause rules, Empatica S3 poller, cognitive-load (mental demand) SVC, English/Spanish voice coach lines |
| Team 3 ([PR #4](https://github.com/Doobligation/VIP_psychological_dashboard/pull/4) and follow-ups) | Frustration Extra-Trees model with rolling-z features, Empatica signal quality (wear, EDA floor, wrist beat cleaning), delayed batch mode, check-ins, alert feedback and closed loop |

Before this change the repository had three dashboards: the integrated HTML page, the posture tab with its own Flask replay service, and the Polar coach panel. It also had about 25 backend scripts, each running its own model on its own clock. CHAP replaces all of that with one pipeline, one API, one dashboard and one mobile app. Commit 37a6b22 removed part of Team 3's work, and those ideas are carried into CHAP here. Section 12 maps every removed file to where its idea went.

## 2. Pipeline [Part A, Figure 1]

```
sensors ─► /api/ingest or /predict ─► ParticipantSignals (one clock, per worker)
        ─► shared features, once per window ─► 4 adapters ─► fusion ─► alerts / closed loop
        ─► SQLite ─► dashboard, mobile app, end-of-shift summary
```

- **Windows.** Every model sees the same 30 s window, advanced every 10 s (`config/chap.json → window`).
- **Sensor time.** Windows run on sensor time, not wall-clock time. A window is computed once the newest sample is 2 s past its end, so a sample still in flight from another stream is not missed. As a result, live, replayed and late batch data produce identical windows. Replaying the same data twice gives the same predictions (tested).
- **Gaps.** A silence over 60 s skips ahead and resets alert streaks. One over 30 minutes starts a new session, with new baselines and a new posture calibration.
- **Shared features ([chap/features.py](../chap/features.py)).** Computed once per window and handed to every adapter:
  - HRV feeds fatigue and the frustration cause rules.
  - EDA and skin temperature feed frustration and cognitive load.
- **Signal quality (kept from the teams' code):**
  - Accelerometer readings are averaged into 100 ms bins, so posture sees 10 Hz, the rate it was trained on.
  - Chest beats are cleaned with the fatigue team's rule: 300–2000 ms, under a 20 % jump.
  - Wrist beats use Team 3's local-median filter. HRV is withheld when under 60 % of a window's wrist beats are clean.
  - EDA under 0.05 µS counts as not measured.
  - Wrist data is ignored while the device reports it is not worn.
- **Wrist settling (new).** After the wrist band goes on, skin temperature climbs for a few minutes. During those first 5 minutes the frustration model read the climb as stress, so frustration and cognitive load now report `warming_up` for that period. Settling data is also kept out of the frustration model's rolling history.

## 3. Shared data format [Part A step 2]

**Input** ([chap/schema.py](../chap/schema.py)): one object per participant. `t` is Unix seconds in UTC.

```json
{"participant_id": "W01", "mode": "live", "source": "polar_h10",
 "samples": [{"stream": "acc",  "t": 1764790000.10, "ax": 0.02, "ay": -0.01, "az": 0.99},
             {"stream": "rr",   "t": 1764790000.95, "rr_ms": [812, 790], "hr": 74},
             {"stream": "eda",  "t": 1764790001.00, "eda": 1.23},
             {"stream": "temp", "t": 1764790001.00, "temp": 33.1},
             {"stream": "wear", "t": 1764790001.00, "worn": true},
             {"stream": "env",  "t": 1764790001.00, "air_temp_c": 31.0, "humidity_pct": 60}]}
```

`mode` is one of three values:

- `live`: alerts are delivered.
- `demo`: simulated or replayed data. Alerts are delivered and labelled demo.
- `batch`: real data that arrived late. Alerts are recorded as *would have alerted* and never delivered.

**Output:** every adapter returns one record per window in the same format. This is a real response from `POST /predict`, trimmed:

```json
{"participant_id": "W07", "model": "posture", "version": "posture-logreg-2.0",
 "timestamp_utc": "2025-12-03T19:33:10Z", "timestamp_est": "2025-12-03T14:33:10-05:00", "date": "2025-12-03",
 "status": "ok", "label": "high", "score": 0.8172, "risk_level": 4, "risk_name": "Critical",
 "cause": "forward_bending", "cause_label": "Forward bending",
 "top_features": [{"feature": "min", "value": 47.557, "contribution": 3.278, "toward": "high"}, ...],
 "details": {"probabilities": {"low": 0.0098, "medium": 0.3558, "high": 0.6344}, "pitch_mean_deg": 49.8, ...}}
```

- `timestamp_est` is US Eastern time (EST, or EDT in summer), and `date` is the Eastern calendar date.
- `status` is `ok`, `warming_up` or `unavailable`. When it is not `ok`, `reason` explains why, and label, score and level are null.

## 4. The four models [Part A steps 4–6]

Each team's code lives in `team_models/<team>/` with its training script, saved scikit-learn Pipeline (joblib) and a `model_card.json`. The card records the version, library versions, artifact SHA-256, inputs, evaluation, calibration decision and limitations.

Each adapter in [chap/adapters/](../chap/adapters/) implements the same two methods:

- `required_features()`
- `predict(features, state, participant_id)`

If a required feature is missing, the adapter returns `unavailable`. A model that raises an exception is contained: only that model shows `unavailable`, and the others keep running (tested).

| Model | Version | Evaluation (leave-one-participant-out) | Notes |
| --- | --- | --- | --- |
| Posture | posture-logreg-2.0 | accuracy 0.72, macro-F1 0.67, High recall 0.66 (6 participants, 282 one-second windows) | Refit with the pinned scikit-learn 1.8.0. Reproduces the team's saved model exactly (agreement 1.0). |
| Fatigue | fatigue-dbr-1.1 | none: no labelled fatigue sessions exist | The framework sheet's rules against the first 3 minutes of the session (HR, RMSSD, SDNN % change). |
| Stress / frustration | frustration-et-2.0 | accuracy 0.64, macro-F1 0.60, High recall 0.37 (15 participants, 27 sessions). Nested LOPO 0.66. Label-permutation p = 0.015. | Fake per-participant labels still score 0.59, so some person recognition remains. |
| Cognitive load | cognitive-svc-1.0 | accuracy 0.52, macro-F1 0.52, as reported by the original package (split undocumented) | Training data is not in the repository. |

**Corrections made while integrating:**

- **Cognitive load inputs.** The old runtime fed this model raw µS and °C. The model was trained on per-file min-max scaled values, so skin temperature sat about 80 standard deviations off its training range. CHAP now scales both signals by the session's running range.
  - It turned out that the SVC mostly reads skin temperature relative to that range: below roughly 80 % of the range it says High.
  - This is recorded as a limitation in its model card. It is the weakest of the four models and needs labelled site data.
- **Posture angle.** The posture model's input assumed one strap orientation. CHAP measures the angle from the wearer's own calibrated neutral pose, using the posture team's two-phase calibration, so it no longer depends on how the strap sits.

### Calibration decision [Part A step 3]

Isotonic calibration (`CalibratedClassifierCV`, folds grouped by participant) was evaluated against the uncalibrated model for both trained models. Both variants and their confusion matrices are in the model cards.

| | Uncalibrated (deployed) | Isotonic |
| --- | --- | --- |
| Posture accuracy / macro-F1 / High recall | 0.72 / 0.67 / **0.66** | 0.75 / 0.51 / **0.03** |
| Frustration accuracy / macro-F1 / High recall | 0.64 / 0.60 / **0.37** | 0.56 / 0.49 / **0.17** |

With so few people, every calibration fold has to hold out whole participants, and isotonic calibration then almost never predicts High. Missing High is the costly error, so both models ship uncalibrated. Rebuilding with `--calibration isotonic` deploys the calibrated variant. The cognitive-load SVC keeps its built-in Platt scaling, and fatigue is rule-based.

### Risk levels [Part A step 3]

All models map onto one scale: 1 Low, 2 Moderate, 3 High, 4 Critical ([chap/risk.py](../chap/risk.py)).

- The predicted class sets the level, and the model's confidence places the score inside that level's band, so a label and its level never disagree:
  - predicted low → score in [0, 0.25)
  - predicted medium → score in [0.25, 0.5)
  - predicted high → score in [0.5, 1]
- Critical means P(high) ≥ 0.5.
- Fatigue's Very High band, from the framework sheet, maps to Critical.

## 5. Fusion [Part A step 8]

[chap/fusion.py](../chap/fusion.py), configured in `config/chap.json → fusion`:

1. **Weighted composite.** Posture 0.30, fatigue 0.30, stress 0.20, cognitive load 0.20. Missing models are left out and the weights renormalised; the output lists which models contributed.
2. **Floor.** The combined level is at least one below the worst single model, so a single Critical model cannot be averaged down to Moderate.
3. **Interaction rules:**
   - *Fatigue with poor posture*: both High → escalate one level.
   - *Fatigue in heat*: fatigue Moderate or worse with heat index ≥ 32 °C → escalate one level.
   - *High load and stress*: cognitive load and stress both High → at least High, and recommend a break.

   Each rule that fires is reported and can raise its own alert.

Heat index comes from the `env` stream, which can be a site weather station or the supervisor's **Task & site** form.

## 6. Alerts and the closed loop [Part A steps 9–10]

[chap/alerts.py](../chap/alerts.py). Each worker has one alert track per model plus one per interaction rule.

**When an alert fires:**

- After **3 consecutive High-or-worse windows** on a track. Low or Moderate resets the count. An unavailable window neither counts nor resets. A data gap resets everything.
- At most one new alert per window per worker, by priority: posture, fatigue, the combined rules, stress, cognitive load. Tracks that lose out keep their count and fire later.
- Cooldowns:
  - 5 minutes per track;
  - no identical message within 15 minutes;
  - at least 30 s between any two alerts.
- Messages are in English and Spanish ([chap/messages.py](../chap/messages.py)), taken from the teams' feedback sheets and the AutoRobotics coach.

**After it fires**, every delivered alert stays open and is followed window by window:

- **Escalation.** Still High after 2 minutes → tier 2 (stronger message). Still High after 2 more → tier 3, the supervisor is notified and the alert appears under "Needs you now". A worker's "I need help" goes straight to tier 3.
- **Supervisor answer.** When the supervisor taps *I'm on my way*, the notice clears, escalation stops, and the worker's phone shows "Your supervisor is on the way". CHAP keeps following the alert until the risk drops.
- **Resolution.** 3 windows below High → resolved, outcome `risk_dropped`, with the minutes it took.
- **Worker response.** The worker answers *OK*, *Taking a break*, *I need help* or *Not helpful*, then *Did you feel this?*. "Taking a break" records a break, which the break recommender uses.
- **Adaptive personal thresholds.** "No, I didn't feel it" or "Not helpful" adds one window to that worker's required streak for that track. "Yes" removes one, within 2–6. Every change is logged in `adaptations`.
  - This applies to fatigue, stress and cognitive load only. Posture is never adapted, because it is a physical-safety track.
  - Supervisor answers never adapt anyone's thresholds.

The end-of-shift summary measures whether alerts help: it compares the alerted track's score in the 5 minutes after each alert with the 5 minutes before.

## 7. Added features [Section 5]

- **Personal baselines.**
  - Fatigue compares against the worker's first 3 minutes.
  - Frustration features are rolling-z scored against the worker's own history.
  - The cause rules use the worker's 20-minute rolling median.
- **Forecast, 10 and 15 minutes ahead.** Holt linear-trend smoothing on the combined score's per-minute means over the last 15 minutes. It needs 12 minutes of data first.
- **Break recommender.** Recommends a break, with a length of 5, 10 or 15 minutes by level, when any of these holds:
  - the load + stress rule fired;
  - fatigue is High;
  - the forecast reaches High within 10 minutes;
  - the worker has spent over 45 minutes at Moderate or above since their last break.
- **End-of-shift summary.** Printable from the dashboard. It shows:
  - minutes at each level, per model and combined;
  - alerts by track;
  - acknowledgement rate and median response time;
  - escalations;
  - the closed-loop result.
- **Environmental inputs.** Site temperature and humidity feed the heat interaction rule.
- **Check-ins.** "How do you feel?" answers are stored with the predictions of that moment. `/api/stats/checkins` shows how self-reports agree with the models. They are the labels the fatigue and cognitive-load models currently lack.

## 8. Storage [Part A step 7]

SQLite ([chap/store.py](../chap/store.py)), in WAL mode, at `.local/chap.sqlite3`, which git ignores.

| Table | One row per |
| --- | --- |
| `participants` | worker: first and last seen, mode, sources |
| `windows` | window: times (UTC, Eastern, date), mode, latency, the shared features |
| `predictions` | model per window: version, status, label, score, level, cause, top features, details |
| `fused` | window: combined score and level, fired rules, contributions, available models |
| `alerts`, `alert_events` | alert and each step in its life: created, escalated, acknowledged, resolved |
| `checkins` | check-in with the predictions at that moment |
| `personal_settings`, `adaptations` | each worker's alert timing per track and every change to it |
| `breaks` | break taken |
| `model_versions` | model version first loaded, with its model card |

## 9. API [Part A step 6]

FastAPI ([chap/api.py](../chap/api.py)). The interactive docs are at `/docs` while the server runs.

| | |
| --- | --- |
| `POST /predict` | samples in, the latest window's four predictions plus the fused result out (shared format) |
| `POST /api/ingest` | samples in, a compact summary of computed windows out (for sensor bridges) |
| `GET /api/site` | crew sorted by risk |
| `GET /api/participants/{id}` | gauges, timeline, alerts, forecast, break, sensors, calibration |
| `GET /api/participants/{id}/summary` | end-of-shift summary |
| `POST /api/participants/{id}/context` and `/posture/calibrate` | task and site conditions; posture calibration |
| `GET /api/alerts`, `POST /api/alerts/{id}/ack` | alerts and responses |
| `POST /api/checkins`, `GET /api/stats/checkins` | check-ins and agreement |
| `GET /api/models`, `GET /api/health` | model cards; latency, sensor and model status |
| `POST /api/login`, `GET /api/session` | logins |

Errors come back as clean HTTP responses: invalid input is 422, an unknown participant is 404.

## 10. Interfaces [Part B]

**Dashboard (`/`).** One page with four tabs.

- **Crew** has two parts:
  - The site overview: every worker sorted by risk, with level, top cause and a "supervisor needed" flag.
  - The worker detail view:
    - the combined gauge and four model gauges, each with what drove it;
    - the timeline: combined score, 15-minute forecast, alert markers and one lane per model;
    - forecast, break, sensor and alert cards;
    - the summary, calibration and Task & site dialogs.
- **Check-ins** shows self-reports against predictions.
- **Models** shows each model's card and evaluation.
- **System** shows latency against the 10 s budget, per-worker sensor status, and the Polar H10 connection.

Risk always appears as colour, level name and shape together (● ▲ ◆ ■), never colour alone. The page can speak alerts, and switches between English and Spanish.

**Mobile app (`/m/`, installable PWA).**

- **Worker view:**
  - a large status banner (All good / Take care / Act now / Stop now) and the current alert with one-tap answers;
  - a break timer, four tiles, "How do you feel?" and recent alerts.
- **Supervisor view:**
  - "Needs you now" (tier-3 alerts) with an *I'm on my way* acknowledgement;
  - the crew list and member details.
- **On a new alert** the phone vibrates and can speak. If the app is in the background, it shows a system notification.
- **Offline.** Answers given offline are queued on the phone and sent on reconnect. The app shell is cached, and API responses never are.

**Security.**

- Signed, expiring tokens (HMAC-SHA256, 12 h).
- Supervisor password; per-worker codes derived from the server secret.
- Workers can read and act on their own ID only (tested).
- Lockout after 10 failed logins in 5 minutes.
- Logins are required on any network address, where `run.py` warns until HTTPS is configured.
- Headers: CSP (`script-src 'self'`), nosniff, no referrer, HSTS over HTTPS, `no-store` on the API.
- Participant IDs are anonymous codes. The Empatica bridge replaces enrollment names with `--as` IDs or a hash.

## 11. Testing [Part A step 11]

`pytest` runs 165 tests, including the teams' own, and `node --test tests/js/polar.test.mjs` checks the Polar frame parsing. The CHAP-level tests show the following:

| Check | Test |
| --- | --- |
| Adapter matches standalone code | frustration features and predictions equal the training pipeline's; fatigue equals the original `FatigueState`; posture equals the team's portable model (`tests/test_adapters.py`) |
| Real sessions through CHAP | three posture recordings: CHAP's per-second angles match the recording, and High stretches reach High risk. A real 15-minute frustration session: live features equal the training features window for window. That test needs `CHAP_FRUSTRATION_DATA`, because the data is not in git. (`tests/test_replay.py`) |
| Latency under one step | median about 22 ms per window for all four models, fusion and storage, max under 30 ms, against a 10 s budget (`test_engine.py`, M-series laptop) |
| Failures | missing sensor → only its models `unavailable`; crashing model contained; wrist settling → `warming_up`; bad samples rejected with reasons |
| Fusion and alerts | renormalisation, floor, each interaction rule, 3-window rule, priority, cooldowns, escalation, resolution, adaptation bounds, restart recovery |
| Closed loop | simulated worker W03: fatigue alert → *Taking a break* → rest → fatigue falls → resolved `risk_dropped` |
| API and security | shared format, worker isolation, forged/expired tokens, lockout |

## 12. What was removed and where it went

| Removed | Now |
| --- | --- |
| `frontend/psychosocial_dashboard.html`, `frontend/assets/*-panel.js`, `frontend/sensor/*` | one dashboard in `web/` and the mobile app in `web/m/`. Polar Web Bluetooth is `web/polar.js`. |
| `backend/live_dashboard_backend.py`, `serve_dashboard.py`, `build_dashboard.py`, `dashboard_data.json` | `chap/api.py` and `chap/engine.py` (computed live, nothing pre-built) |
| `backend/feedback_engine.py`, `feedback_bus.py`, `notify_policy.py` | `chap/alerts.py` (one alert manager) and `chap/messages.py`. The fatigue state machine moved to `team_models/fatigue/model.py`. |
| `backend/frustration_bridge.py`, `fatigue_bridge.py`, `posture_live_bridge.py`, `biomarker_runtime.py` | the adapters in `chap/adapters/` |
| `backend/avro_stream_poller_with_ml.py` | `tools/empatica_bridge.py` (sends data to CHAP; the models run in CHAP) |
| `backend/polar_reader.py`, `polar_coach.py`, `polar_status.py`, `polar_simulator.py`, `requirements-polar.txt` | browser Bluetooth (`web/polar.js`); sensor status in `/api/health`; simulation in `chap/simulate.py` |
| `backend/speak_biomarker_labels.py`, `speech_lock.py`, `posture/tts_utils.py`, `docs/TTS_SETUP.md`, `requirements-voice.txt` | browser speech on the dashboard and phone; the coach's English/Spanish lines are in `chap/messages.py` |
| `backend/checkin.py`, `checkin_bridge.py` | `/api/checkins` and `/api/stats/checkins`, stored with that moment's predictions |
| `backend/retrain_from_checkins.py` | not carried over yet: there are no check-in labels to train on. Check-ins are stored in the form needed to train on later. |
| `backend/evaluate_rules.py` (rules against hand labels) | check-in agreement statistics, plus the replay tests |
| `backend/task_context.py` | the Task & site form → `/api/participants/{id}/context` |
| `backend/integrated_demo.py`, `posture/posture_live_replay.py` | `chap/simulate.py` (demo crew, posture recording replay: `run.py --replay-posture N`) |
| `posture/posture_feedback.py` | the 3-consecutive-High rule in `chap/alerts.py`; the posture messages in `chap/messages.py` |
| `backend/hrv.py`, `fatigue_rules.py`, `frustration_rules.py`, `frustration_math.py`, `posture_dbr.py`, `posture_math.py`, `posture_rules.py`, `train_biomarker_models.py`, `posture/*` | moved under `team_models/` (the history is kept as renames); posture angle maths is in `chap/features.py` |
| `models/frustration_model.joblib` | `team_models/frustration/frustration_model.joblib`, rebuilt as one Pipeline with a model card |
| `docs/MERGE_NOTES.md`, `SOURCE_*.md`, `VALIDATION.md` | this document |
| old `tests/*` | `tests/` (CHAP) and `team_models/*/test_*.py` (teams' own) |

## 13. Known limitations

- **Late samples.** A sample arriving more than 2 s after its window was computed does not feed that window. Empatica data is unaffected, because whole files arrive together in batch mode.
- **Labels.** Fatigue has no labelled data, and cognitive load is weak (52 %) and temperature-driven. Check-ins are the route to labels for both.
- **Training data size.** Posture and frustration were trained on 6 and 15 people, with no construction-site recordings. Treat their numbers as directional.
- **Supervisor notification** is in the dashboard and the supervisor's phone app while it is open. There is no SMS or push server.
- **Spanish.** The posture, fatigue, cognitive-load, combined-rule and supervisor messages in Spanish are drafts and need a native speaker's review. Cause labels such as "Forward bending" are still English on the Spanish screens.
- **Hardware.** The Polar H10 heart-rate and accelerometer frame parsing is unit-tested (`tests/js/polar.test.mjs`). The Bluetooth connection in `web/polar.js` has not yet been run against a strap in this branch, so the demo uses the simulator.
