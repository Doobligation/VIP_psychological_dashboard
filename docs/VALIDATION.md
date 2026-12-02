# Validation — November 30, 2026

- Python 3.12, scikit-learn 1.8.0.
- `python -m pytest -q` from the project root: **196 passed, 30 subtests passed**.
  Five non-failing warnings originate from pytest plugin/fixture deprecations and
  expected class-coverage warnings during leave-one-participant-out evaluation.
- Python compilation succeeded.
- Node syntax checks passed for both active frontend bundles and every inline script.
- Real server with `--demo`: root page, both bundles, dashboard data, posture, fatigue,
  shared feedback, live status and check-in stats responded successfully with parseable
  JSON where applicable. Model inference, completed fatigue baseline and cause-specific
  frustration feedback were observed during the synthetic run.
- Backend/model static paths returned 404. Invalid JSON, invalid heartbeat payload and
  incomplete task context returned 400.
- Portable posture coefficients matched all 1,000 reference-pipeline class predictions.

Not verified: real Bluetooth acquisition, physical strap orientation, live AWS access,
real browser audio, or visual page rendering. Browser validation was attempted, but the
installed Chromium launcher lacked its binary and the download endpoint returned HTTP
403. No claim of a completed visual/browser test is made.

The demo uses synthetic readings and is not an accuracy evaluation. Original source
model evaluation reports remain in `posture/docs/`, `posture/results/` and model metadata.
