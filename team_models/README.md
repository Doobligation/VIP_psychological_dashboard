# Team models

Each folder belongs to one team. It holds that team's training code, saved model, tests, and a `model_card.json` with the version, library versions, artifact SHA-256, evaluation, calibration decision and limitations. CHAP loads these through the adapters in `chap/adapters/`. The adapters read the card, and the dashboard's **Models** tab shows it.

| Folder | Saved model | Rebuild |
| --- | --- | --- |
| `posture/` | `models/posture_chap_model.joblib` (Pipeline) | `python team_models/posture/package_chap_model.py [--calibration isotonic]` |
| `frustration/` | `frustration_model.joblib` (Pipeline) | `python team_models/frustration/train.py --data <session CSVs> [--calibration isotonic]` |
| `fatigue/` | none: rules in `rules.py`, state in `model.py` | edit the thresholds in `rules.py` |
| `cognitive_load/` | `mental_demand_model.joblib` (Pipeline) | `train_biomarker_models.py` needs the original labelled files, which are not in this repository |

## Changing a model

1. **Keep the output classes and features.** The classes must stay `low` / `medium` / `high`. If the features change, update the adapter's `required_features()` and the shared features in `chap/features.py`.
2. **Write the card.** Save the model as one scikit-learn Pipeline with joblib and write its card. For the trained models, the packaging scripts above do both.
3. **Bump the version** in the card. CHAP stores the version with every prediction, so results from old and new models stay distinguishable.
4. **Run the tests.** `pytest` runs both suites:
   - `tests/test_adapters.py` checks that the adapter still matches your standalone code;
   - `tests/test_replay.py` replays real sessions through CHAP.

Library versions are pinned in `requirements.txt`. If a model card names a different scikit-learn version, `tests/test_adapters.py` fails, so a model saved with another version is caught before it ships.

Session data stays out of git (`.local/`).
