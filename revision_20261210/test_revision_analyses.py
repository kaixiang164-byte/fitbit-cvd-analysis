"""Synthetic/static tests for scientifically important portable-adapter rules."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from common import (ACUTE, OUTPATIENT, multinomial_contrasts, normalize_id,
                    output_directory, validate_cohort)
from run_disease_groups import (DISEASE_ORDER, MODEL_GROUPS, composition,
                                fit_groups)
from run_habit_timing import analyze, prepare_comparison


def synthetic_cohort(n=540, seed=173):
    rng = np.random.default_rng(seed)
    y = np.resize([0, 1, 2], n)
    rng.shuffle(y)
    return pd.DataFrame({
        "person_id": [f"synthetic-{i}" for i in range(n)],
        "Group": np.where(y == 0, "Control", "Heart Disease"),
        "Onset_Type": np.select([y == 0, y == 1], ["N/A (Control)", OUTPATIENT], default=ACUTE),
        "avg_steps": rng.uniform(1000, 14000, n), "age": rng.uniform(30, 80, n),
        "sex_at_birth": rng.choice(["Female", "Male"], n),
        "is_smoker": rng.integers(0, 2, n), "is_drinker": rng.integers(0, 3, n),
    })


class InputAndTimingTests(unittest.TestCase):
    def test_numeric_ids_are_compared_without_float_precision_loss(self):
        self.assertEqual(normalize_id("9007199254740993.0"), "9007199254740993")
        self.assertNotEqual(normalize_id("9007199254740993"), normalize_id("9007199254740992"))
        self.assertEqual(normalize_id("synthetic-a"), "synthetic-a")

    def test_duplicate_ids_fail_before_modeling(self):
        d = synthetic_cohort()
        d.loc[1, "person_id"] = d.loc[0, "person_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            validate_cohort(d)

    def test_common_sample_keeps_full_original_scales(self):
        d = synthetic_cohort()
        earlier = d[["person_id", "is_smoker", "is_drinker"]].copy()
        remove = d.avg_steps.nlargest(30).index
        earlier.loc[remove, "is_drinker"] = np.nan
        baseline, common, changed, scale, flow, _ = prepare_comparison(d, earlier)
        self.assertEqual(len(baseline), len(d))
        self.assertEqual(len(common), len(d) - 30)
        self.assertEqual(scale["steps_sd"], d.avg_steps.std(ddof=1))
        self.assertNotAlmostEqual(scale["steps_sd"], common.avg_steps.std(ddof=1), places=3)
        pd.testing.assert_frame_equal(common, changed, check_dtype=False)
        self.assertEqual(int(flow.earlier_habits_missing_n.sum()), 30)

    def test_nonhabit_changes_are_rejected(self):
        d = synthetic_cohort()
        earlier = d.copy()
        earlier.loc[0, "avg_steps"] += 10
        with self.assertRaisesRegex(ValueError, "non-habit"):
            prepare_comparison(d, earlier)

    def test_equal_habits_give_equal_multinomial_estimates(self):
        d = synthetic_cohort()
        results, steps, diagnostics, _, _, changes = analyze(
            d, d[["person_id", "is_smoker", "is_drinker"]].copy())
        original = results.loc[results.model.eq("Original M1")].reset_index(drop=True)
        earlier = results.loc[results.model.eq("Earlier habits, common sample")].reset_index(drop=True)
        np.testing.assert_allclose(original.OR, earlier.OR, rtol=0, atol=1e-12)
        self.assertEqual(len(steps), 6)
        self.assertTrue(all(row["converged"] for row in diagnostics))
        self.assertEqual(int(changes.changed_n.sum()), 0)

    def test_cross_equation_covariance_enters_acute_outpatient_interval(self):
        params = pd.DataFrame({0: [0.2], 1: [0.7]}, index=["steps_z"])
        cov = np.array([[0.04, 0.03], [0.03, 0.09]])
        row = multinomial_contrasts(params, cov, "synthetic", 100)[2]
        self.assertAlmostEqual(row["log_OR"], 0.5)
        self.assertAlmostEqual(row["SE"] ** 2, 0.04 + 0.09 - 2 * 0.03)
        self.assertNotAlmostEqual(row["SE"] ** 2, 0.04 + 0.09)

    def test_output_cannot_overwrite_or_live_in_source_tree(self):
        with self.assertRaises(ValueError):
            output_directory(Path(__file__).resolve().parent / "forbidden-output", [])
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileExistsError):
                output_directory(folder, [])


class DiseaseTests(unittest.TestCase):
    def test_composition_primary_and_complementary_suppression(self):
        rows = []
        for disease_index, disease in enumerate(DISEASE_ORDER):
            for setting in [OUTPATIENT, ACUTE, "Other/Unknown"]:
                count = 5 if disease_index == 0 else 30
                for _ in range(count):
                    rows.append({"Group": "Heart Disease", "cvd_type": None if disease == "Missing disease category" else disease,
                                 "Onset_Type": setting})
        display, totals = composition(pd.DataFrame(rows))
        self.assertEqual(list(display.disease_category), DISEASE_ORDER)
        self.assertEqual(set(display.columns), {"disease_category", "outpatient_n_pct", "acute_n_pct", "unclassified_n_pct"})
        self.assertTrue(display.iloc[0, 1:].eq("S").all())
        self.assertEqual(display.iloc[-1].unclassified_n_pct, "S")
        for column in display.columns[1:]:
            self.assertGreaterEqual(int(display[column].eq("S").sum()), 2)
        self.assertTrue(all(total > 0 for total in totals.values()))

    def test_all_five_models_and_single_five_test_holm_family(self):
        parts = []
        for i, disease in enumerate(MODEL_GROUPS):
            d = synthetic_cohort(n=360, seed=204 + i)
            d = d.loc[d.Group.eq("Heart Disease")].copy()
            d["cvd_type"] = disease
            d["person_id"] = [f"synthetic-{i}-{j}" for j in range(len(d))]
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        # Both fits must exclude the same participant when an adjustment field is missing.
        d.loc[0, "is_smoker"] = np.nan
        result, adjusted, _, diagnostics = fit_groups(validate_cohort(d, require_disease=True))
        self.assertEqual(list(adjusted.disease_group), MODEL_GROUPS)
        self.assertEqual(len(result), 10)
        self.assertTrue(result.groupby("disease_group").n.nunique().eq(1).all())
        p = adjusted.p_value.to_numpy()
        order = np.argsort(p)
        expected = np.empty(5)
        expected[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(5, 0, -1)))
        np.testing.assert_allclose(adjusted.p_holm_five_adjusted_steps_tests, expected)
        self.assertTrue(all(row["converged"] for row in diagnostics))


if __name__ == "__main__":
    unittest.main()
