"""Frustration cause rules (Andrew's DBR sheet) and the % change math they read.
Moved from the old tests/test_frustration.py; the runtime and voice-coach tests it also held
covered code CHAP replaced (chap.adapters.frustration, chap.alerts, chap.messages)."""
import math
import unittest

from team_models.frustration import causes as fr
from team_models.frustration import signals as fm

H, M, L = "high", "medium", "low"

# Signals/context that satisfy EVERY condition of one cause at one level.
RULE_CASES = {
    ("rework", fr.LOW): ({"eda_pct": 12, "scr_pct": 12, "hr_pct": 6, "rmssd_pct": -12, "sdnn_pct": -12},
                         {"repeated_failures": 2}),
    ("rework", fr.MEDIUM): ({"eda_pct": 22, "scr_pct": 30, "hr_pct": 12, "rmssd_pct": -18, "sdnn_pct": -18},
                            {"repeated_failures": 4}),
    ("rework", fr.HIGH): ({"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30, "sdnn_pct": -30},
                          {"repeated_failures": 6}),
    ("schedule_pressure", fr.LOW): ({"eda_pct": 12, "hr_pct": 12, "rmssd_pct": -12, "sdnn_pct": -12},
                                    {"delay_pct": 7}),
    ("schedule_pressure", fr.MEDIUM): ({"eda_pct": 18, "hr_pct": 17, "rmssd_pct": -22, "sdnn_pct": -22},
                                       {"delay_pct": 15}),
    ("schedule_pressure", fr.HIGH): ({"eda_pct": 28, "hr_pct": 22, "rmssd_pct": -32, "sdnn_pct": -32},
                                     {"delay_pct": 25}),
    ("equipment", fr.LOW): ({"eda_pct": 12, "scr_pct": 12, "hr_pct": 6}, {"interruptions": 1}),
    ("equipment", fr.MEDIUM): ({"eda_pct": 22, "scr_pct": 30, "hr_pct": 12}, {"interruptions": 2}),
    ("equipment", fr.HIGH): ({"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30, "sdnn_pct": -30},
                             {"interruptions": 4}),
    ("material_shortage", fr.LOW): ({"eda_pct": 7, "hr_pct": 6, "rmssd_pct": -12}, {"waiting_min": 7}),
    ("material_shortage", fr.MEDIUM): ({"eda_pct": 18, "hr_pct": 12, "rmssd_pct": -18, "sdnn_pct": -18},
                                       {"waiting_min": 15}),
    ("material_shortage", fr.HIGH): ({"eda_pct": 28, "hr_pct": 18, "rmssd_pct": -28, "sdnn_pct": -28},
                                     {"waiting_min": 40}),
    ("poor_communication", fr.LOW): ({"eda_pct": 12, "hr_pct": 6}, {"clarification_requests": 1}),
    ("poor_communication", fr.MEDIUM): ({"eda_pct": 22, "hr_pct": 12, "rmssd_pct": -18, "sdnn_pct": -18},
                                        {"clarification_requests": 2}),
    ("poor_communication", fr.HIGH): ({"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30,
                                       "sdnn_pct": -30}, {"clarification_requests": 4}),
}


class PercentChangeTests(unittest.TestCase):
    def test_formula(self):
        self.assertAlmostEqual(fm.percent_change(3.2, 2.5), 28.0)
        self.assertAlmostEqual(fm.percent_change(31, 38), -18.421052, places=5)

    def test_unusable_values_give_none(self):
        self.assertIsNone(fm.percent_change(None, 2.0))
        self.assertIsNone(fm.percent_change(2.0, None))
        self.assertIsNone(fm.percent_change(2.0, 0))            # no divide by zero
        self.assertIsNone(fm.percent_change(2.0, -1))
        self.assertIsNone(fm.percent_change(float("nan"), 2.0))
        self.assertIsNone(fm.percent_change(True, 2.0))

    def test_compute_signals_names_and_gaps(self):
        out = fm.compute_signals({"eda": 3.0, "hr": 84}, {"eda": 2.5, "scr": 4.0, "hr": 75})
        self.assertEqual(set(out), {"eda_pct", "scr_pct", "hr_pct", "rmssd_pct", "sdnn_pct"})
        self.assertAlmostEqual(out["eda_pct"], 20.0)
        self.assertAlmostEqual(out["hr_pct"], 12.0)
        self.assertIsNone(out["scr_pct"])                       # no current value
        self.assertIsNone(out["rmssd_pct"])


class BaselineTrackerTests(unittest.TestCase):
    def test_ready_after_n_samples_then_frozen(self):
        b = fm.BaselineTracker(minutes=3, keys=("eda", "hr"))
        for eda in (1.0, 2.0, 3.0):
            self.assertFalse(b.ready)
            b.add({"eda": eda, "hr": 70})
        self.assertTrue(b.ready)
        b.add({"eda": 100, "hr": 200})                          # ignored once ready
        self.assertEqual(b.values(), {"eda": 2.0, "hr": 70.0})

    def test_missing_values_are_skipped_but_minute_still_counts(self):
        b = fm.BaselineTracker(minutes=3, keys=("eda", "scr"))
        b.add({"eda": 2.0})
        b.add({"eda": 4.0, "scr": float("nan")})
        b.add(None)
        self.assertTrue(b.ready)
        self.assertEqual(b.values(), {"eda": 3.0, "scr": None})


class RuleTests(unittest.TestCase):
    def test_every_cause_and_level(self):
        for (cause, level), (signals, context) in RULE_CASES.items():
            with self.subTest(cause=cause, level=level):
                result = fr.evaluate(signals, context)
                self.assertEqual((result.cause, result.level), (cause, level))

    def test_nothing_matches_means_low_without_cause(self):
        result = fr.evaluate({"eda_pct": 1, "hr_pct": 0}, {})
        self.assertEqual((result.level, result.cause), (fr.LOW, None))

    def test_strong_signals_alone_are_not_enough(self):
        signals, _ = RULE_CASES[("rework", fr.HIGH)]
        result = fr.evaluate(signals, {"repeated_failures": 0})   # context condition missing
        self.assertIsNone(result.cause)
        self.assertEqual(result.level, fr.LOW)

    def test_missing_signal_means_condition_not_met(self):
        signals, context = RULE_CASES[("rework", fr.HIGH)]
        for bad in (None, float("nan")):
            result = fr.evaluate(dict(signals, scr_pct=bad), context)
            self.assertNotEqual(result.level, fr.HIGH)

    def test_thresholds_are_strict(self):
        signals, context = RULE_CASES[("rework", fr.HIGH)]
        self.assertEqual(fr.evaluate(dict(signals, eda_pct=30), context).level, fr.LOW)   # not > 30
        self.assertEqual(fr.evaluate(dict(signals, eda_pct=30.1), context).level, fr.HIGH)

    def test_context_ranges_include_both_ends(self):
        signals, _ = RULE_CASES[("rework", fr.MEDIUM)]
        for failures in (4, 5):
            self.assertEqual(fr.evaluate(signals, {"repeated_failures": failures}).level, fr.MEDIUM)
        self.assertNotEqual(fr.evaluate(signals, {"repeated_failures": 6}).level, fr.MEDIUM)

    def test_tie_goes_to_the_first_cause_in_sheet_order(self):
        signals, _ = RULE_CASES[("rework", fr.HIGH)]
        result = fr.evaluate(signals, {"repeated_failures": 6, "interruptions": 4,
                                       "clarification_requests": 4})
        self.assertEqual((result.cause, result.level), ("rework", fr.HIGH))

    def test_higher_level_beats_sheet_order(self):
        signals, _ = RULE_CASES[("poor_communication", fr.HIGH)]
        result = fr.evaluate(signals, {"repeated_failures": 2, "clarification_requests": 4})
        self.assertEqual((result.cause, result.level), ("poor_communication", fr.HIGH))

    def test_severity_bands(self):
        self.assertEqual(fr.score_to_level(0.39), fr.LOW)
        self.assertEqual(fr.score_to_level(0.40), fr.MEDIUM)
        self.assertEqual(fr.score_to_level(0.69), fr.MEDIUM)
        self.assertEqual(fr.score_to_level(0.70), fr.HIGH)
        self.assertEqual(fr.score_to_level(1.0), fr.HIGH)

    def test_prediction_shape_matches_what_the_coach_reads(self):
        pred = fr.as_prediction(fr.evaluate(*RULE_CASES[("equipment", fr.HIGH)]))
        self.assertEqual(pred["label"], "high")
        self.assertIsNone(pred["confidence"])
        self.assertTrue(pred["ready"])
        self.assertEqual((pred["cause"], pred["source"]), ("equipment", "rules"))
        self.assertFalse(fr.as_prediction(None)["ready"])

    def test_evaluate_raw_goes_from_readings_to_result(self):
        base = {"eda": 2.0, "scr": 4.0, "hr": 70, "rmssd": 40, "sdnn": 50}
        cur = {"eda": 2.8, "scr": 6.0, "hr": 84, "rmssd": 28, "sdnn": 35}   # +40, +50, +20, -30, -30
        result = fm.evaluate_raw(cur, base, {"repeated_failures": 6})
        self.assertEqual((result.cause, result.level), ("rework", fr.HIGH))
