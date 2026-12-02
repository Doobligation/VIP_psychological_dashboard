# Merge notes

## Integration choices

- AutoRobotics backend and biomarker models with the VIP tabbed frontend, posture
  pipeline and check-in system. Frontend-only static serving protects backend/data paths.
- Removed the second active Polar connector. The VIP accelerometer driver's existing
  HR notification channel now forwards all RR intervals to the AutoRobotics fatigue
  engine. RR timestamps are reconstructed individually; disconnects and missing-data
  gaps clear the fatigue baseline and streak. Optional Energy Expended fields in BLE
  heart-rate notifications are skipped before parsing RR intervals.
- VIP posture ML is the default, retaining DBR as an explicit alternative. Duplicate
  and out-of-order posture readings are ignored; gaps reset the feedback streak.
- A shared in-memory feedback feed combines posture, fatigue and AutoRobotics
  frustration messages. Browser speech serializes utterances, starts muted and does
  not replay old events on page load. Feed holds the latest 100 events; it is not a
  persistent alert audit log.
- Task-context input supplies the newer frustration rules' missing non-sensor inputs.
  It is participant-bound, expires after five minutes and applies to subsequent samples.
  Missing physiological/context inputs produce pending rather than a false Low.
- Original test fixtures now use paths relative to their own files. Frustration test
  fixtures explicitly distinguish observed zero task events from missing context.
- Posture numeric export avoids mixing sklearn pickle versions. Compared against the
  supplied joblib pipeline on 1,000 input rows: every predicted class matched. Original
  training weights and datasets are included unchanged.

## Validation

See `VALIDATION.md` for final test results. Live Bluetooth acquisition, actual strap
mounting, AWS credentials/data availability and audible browser speech require local
hardware verification. The supplied data does not establish construction-site accuracy.
