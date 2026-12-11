#!/usr/bin/env python3
"""S19: original M1 versus earlier smoking/drinking classifications.

The earlier classifications must already have been obtained from eligible
records before the Steps window (t0 minus 12 months). This program cannot
verify that upstream cutoff without source-record dates. It retains the
original outcomes and all non-habit model inputs, with fixed original scales.
"""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import (MODEL_FIELDS, categorical_model_data, digest,
                    multinomial_contrasts, outcome, output_directory,
                    read_csv, software_versions, validate_cohort, write_json)

HABITS = ["is_smoker", "is_drinker"]
FORMULA = "Outcome_Status ~ steps_z + age_z + C(sex_at_birth) + C(is_smoker) + C(is_drinker)"
GROUPS = {0: "No recorded CVD", 1: "Outpatient", 2: "Acute care"}


def equal_export_values(a, b, column):
    """Allow only export precision and equivalent date-string representations."""
    if pd.api.types.is_numeric_dtype(a):
        return np.isclose(a.to_numpy(), pd.to_numeric(b, errors="raise").to_numpy(),
                          rtol=1e-12, atol=1e-10, equal_nan=True)
    same = a.fillna("").eq(b.fillna("")).to_numpy()
    if "date" in column:
        da = pd.to_datetime(a, errors="coerce", utc=True)
        db = pd.to_datetime(b, errors="coerce", utc=True)
        same |= (da.eq(db) | (a.isna() & b.isna())).to_numpy()
    return same


def prepare_comparison(original, earlier):
    """Return original-full/common/earlier-common samples and fixed scales.

    Earlier input can contain only person_id and the two habits. If additional
    columns overlap with the original input, they must agree within export
    precision. In all cases the original supplies every non-habit model field.
    Both input files must describe the same prepared participant-ID set; a
    missing earlier classification is represented by an empty habit field.
    """
    original = validate_cohort(original).set_index("person_id")
    required = {"person_id", *HABITS}
    if not required.issubset(earlier.columns):
        raise ValueError("Earlier input requires person_id, is_smoker and is_drinker.")
    earlier = earlier.copy()
    from common import normalize_id
    earlier["person_id"] = earlier.person_id.map(normalize_id)
    if not earlier.person_id.is_unique:
        raise ValueError("Earlier classifications have duplicate participant identifiers.")
    earlier = earlier.set_index("person_id")
    if set(original.index) != set(earlier.index):
        raise ValueError("Original and earlier inputs must have the same prepared participant-ID set.")
    earlier = earlier.loc[original.index]
    for field, allowed in [("is_smoker", [0, 1]), ("is_drinker", [0, 1, 2])]:
        earlier[field] = pd.to_numeric(earlier[field], errors="raise")
        if not earlier[field].dropna().isin(allowed).all():
            raise ValueError("Invalid earlier classification in " + field)
    for field in original.columns.intersection(earlier.columns):
        if field not in HABITS and not equal_export_values(original[field], earlier[field], field).all():
            raise ValueError("A non-habit input column differs: " + field)
    original["Outcome_Status"] = outcome(original)
    baseline = original.dropna(subset=["Outcome_Status", *MODEL_FIELDS]).copy()
    if set(baseline.Outcome_Status.unique()) != {0, 1, 2}:
        raise ValueError("The original M1 sample must contain all three outcomes.")
    scale = {"steps_mean": float(baseline.avg_steps.mean()),
             "steps_sd": float(baseline.avg_steps.std(ddof=1)),
             "age_mean": float(baseline.age.mean()),
             "age_sd": float(baseline.age.std(ddof=1)), "ddof": 1}
    if not all(np.isfinite(v) for v in scale.values()) or min(scale["steps_sd"], scale["age_sd"]) <= 0:
        raise ValueError("Original M1 scales must be finite and positive.")
    common_ids = baseline.index[earlier.loc[baseline.index, HABITS].notna().all(axis=1)]
    original_common = baseline.loc[common_ids].copy()
    earlier_common = original_common.copy()
    earlier_common[HABITS] = earlier.loc[common_ids, HABITS]
    if set(earlier_common.Outcome_Status.unique()) != {0, 1, 2}:
        raise ValueError("The common comparison sample must contain all three outcomes.")
    flow = []
    for code, name in GROUPS.items():
        original_n = int(baseline.Outcome_Status.eq(code).sum())
        common_n = int(original_common.Outcome_Status.eq(code).sum())
        flow.append({"outcome_group": name, "original_n": original_n,
                     "earlier_habits_complete_n": common_n,
                     "earlier_habits_missing_n": original_n - common_n})
    # Do not construct transitions, group-specific change counts, or their union.
    changes = [{"variable": field, "changed_n": int(original_common[field].ne(earlier_common[field]).sum()),
                "denominator": len(common_ids)} for field in HABITS]
    return baseline, original_common, earlier_common, scale, pd.DataFrame(flow), pd.DataFrame(changes)


def fit_model(data, label, scale):
    d = categorical_model_data(data)
    d["steps_z"] = (d.avg_steps - scale["steps_mean"]) / scale["steps_sd"]
    d["age_z"] = (d.age - scale["age_mean"]) / scale["age_sd"]
    d["Outcome_Status"] = d.Outcome_Status.astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = smf.mnlogit(FORMULA, data=d).fit(method="newton", maxiter=200, disp=False)
    covariance = fit.cov_params().to_numpy()
    rank = int(np.linalg.matrix_rank(fit.model.exog))
    if (not fit.mle_retvals.get("converged", False) or rank != fit.model.exog.shape[1]
            or not np.isfinite(fit.params.to_numpy()).all()
            or not np.isfinite(covariance).all() or np.linalg.eigvalsh(covariance).min() <= 0):
        raise RuntimeError("Multinomial convergence/rank/covariance check failed.")
    # With outcome codes 0, 1, 2, columns are outpatient/control and acute/control.
    if list(fit.params.columns) != [0, 1]:
        raise RuntimeError("Unexpected statsmodels outcome parameter order.")
    rows = multinomial_contrasts(fit.params, covariance, label, len(d))
    diagnostics = {"model": label, "n": len(d), "converged": True,
                   "log_likelihood": float(fit.llf),
                   "iterations": int(fit.mle_retvals["iterations"]),
                   "design_rank": rank, "design_columns": len(fit.params.index),
                   "covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance).min()),
                   "max_abs_score_per_person": float(np.max(np.abs(
                       fit.model.score(fit.params.to_numpy().ravel(order="F"))))) / len(d),
                   "warnings": [str(w.message) for w in caught]}
    return rows, diagnostics


def analyze(original, earlier):
    baseline, original_common, earlier_common, scale, flow, changes = prepare_comparison(original, earlier)
    models = [("Original M1", baseline)]
    if len(original_common) != len(baseline):
        models.append(("Original habits, common sample", original_common))
    models.append(("Earlier habits, common sample", earlier_common))
    rows, diagnostics = [], []
    for label, data in models:
        result, checks = fit_model(data, label, scale)
        rows.extend(result)
        diagnostics.append(checks)
    results = pd.DataFrame(rows)
    steps = results.loc[results.term.eq("steps_z")].copy()
    steps["unit"] = "Original pooled SD"
    steps["steps_sd_steps_per_day"] = scale["steps_sd"]
    return results, steps, diagnostics, scale, flow, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-cohort", required=True, type=Path)
    parser.add_argument("--earlier-habits", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result, steps, checks, scale, flow, changes = analyze(
        read_csv(args.original_cohort), read_csv(args.earlier_habits))
    out = output_directory(args.output_dir, [args.original_cohort, args.earlier_habits])
    result.to_csv(out / "all_pairwise_coefficients.csv", index=False)
    steps.to_csv(out / "S19_steps_comparison.csv", index=False)
    flow.to_csv(out / "sample_flow.csv", index=False)
    changes.to_csv(out / "habit_changes_summary.csv", index=False)
    write_json(out / "model_diagnostics.json", checks)
    write_json(out / "analysis_specification.json", {
        "original_input_sha256": digest(args.original_cohort),
        "earlier_input_sha256": digest(args.earlier_habits), "script_sha256": digest(__file__),
        "software": software_versions(), "formula": FORMULA,
        "scale_fixed_from_original_full_M1": scale,
        "references": {"outcome": "Control", "sex": "Female", "smoking": 0, "drinking": 0},
        "original_habits": "Most recent eligible records before t0, supplied upstream.",
        "earlier_habits": "Classifications from eligible records before t0 minus 12 months, supplied upstream.",
        "time_verification": "The prepared input does not establish source-record dates; no upstream date-filter reconstruction is claimed.",
        "inference": "Nominal model-based 95% Wald intervals using 1.96; full joint covariance for all outcome contrasts.",
        "scope": "Retains original selected cohort and non-habit model fields. No new comorbidity adjustment, mediation refit or future-EHR-contact sensitivity.",
        "disclosure": "Runtime aggregate counts and estimates require review before sharing. No participant records or transition tables are exported.",
    })
    print("Completed S19 fixed-scale habit-timing comparison. Runtime aggregates require disclosure review.")


if __name__ == "__main__":
    main()
