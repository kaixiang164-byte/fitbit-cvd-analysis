#!/usr/bin/env python3
"""S17 composition and S18 five-group exploratory recording-setting models.

Input is a normal CSV containing prepared covariates, outcomes and the broad
category of each participant's first qualifying primary CVD record. No source
diagnoses, date windows, same-day ties or eligibility rules are reconstructed.
"""
import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from common import (ACUTE, OUTPATIENT, MODEL_FIELDS, categorical_model_data,
                    digest, output_directory, read_csv, software_versions,
                    validate_cohort, write_json)

DISEASE_ORDER = [
    "Coronary/ischaemic heart disease", "Cerebrovascular disease",
    "Peripheral arterial disease", "Heart failure", "Cardiac arrhythmias",
    "Valvular heart disease", "Rheumatic heart disease", "Congenital heart disease",
    "Aortic disease", "Pericardial disease", "Venous thromboembolic conditions",
    "Cardiomyopathy", "Missing disease category",
]
MODEL_GROUPS = ["Heart failure", "Coronary/ischaemic heart disease",
                "Cerebrovascular disease", "Cardiac arrhythmias",
                "Venous thromboembolic conditions"]
FORMULAS = {
    "Unadjusted": "acute ~ steps_per_1000",
    "Adjusted": "acute ~ steps_per_1000 + age_per_10_centered "
                "+ C(sex_at_birth) + C(is_smoker) + C(is_drinker)",
}
SETTING_ORDER = ["Outpatient", "Acute care", "Unclassified"]


def composition(data):
    """Return only the study's disclosure-controlled S17 display.

    Do not export row totals or separate missing/other setting components.
    Missing-category/unclassified is additionally masked because the total
    missing-label count is reported elsewhere in the manuscript. If a column
    would have only one hidden cell, mask a second nonzero cell as well.
    This reproduces the reviewed study display; other datasets still require
    a disclosure review considering all associated releases.
    """
    d = data.loc[data.Group.eq("Heart Disease")].copy()
    d["disease_category"] = d.cvd_type.fillna("Missing disease category")
    if not d.disease_category.isin(DISEASE_ORDER).all():
        raise ValueError("Unknown disease category; no automatic recoding is performed.")
    d["setting"] = d.Onset_Type.map({OUTPATIENT: "Outpatient", ACUTE: "Acute care"}).fillna("Unclassified")
    counts = pd.crosstab(d.disease_category, d.setting).reindex(
        index=DISEASE_ORDER, columns=SETTING_ORDER, fill_value=0)
    denominators = counts.sum(axis=0)
    if (denominators <= 0).any():
        raise ValueError("Composition requires at least one case in each setting column.")
    hidden = (counts >= 1) & (counts <= 20)
    hidden.loc["Missing disease category", "Unclassified"] = True
    for setting in SETTING_ORDER:
        if int(hidden[setting].sum()) == 1:
            candidates = counts.loc[(~hidden[setting]) & counts[setting].gt(0), setting]
            if candidates.empty:
                raise ValueError("Cannot protect a lone suppressed cell in this setting column.")
            hidden.loc[candidates.idxmin(), setting] = True
    rows = []
    for name in DISEASE_ORDER:
        row = {"disease_category": name}
        for setting, key in zip(SETTING_ORDER, ["outpatient_n_pct", "acute_n_pct", "unclassified_n_pct"]):
            n = int(counts.loc[name, setting])
            row[key] = ("S" if hidden.loc[name, setting]
                        else f"{n:,} ({100 * n / denominators[setting]:.1f})")
        rows.append(row)
    return pd.DataFrame(rows), {setting: int(denominators[setting]) for setting in SETTING_ORDER}


def fit_groups(data):
    """Fit all five fixed revision-stage groups; never select by p value."""
    results, coefficients, diagnostics = [], [], []
    for group in MODEL_GROUPS:
        selected = data.loc[data.Group.eq("Heart Disease") & data.cvd_type.eq(group)
                            & data.Onset_Type.isin([OUTPATIENT, ACUTE])].copy()
        d = selected.dropna(subset=MODEL_FIELDS).copy()
        d["acute"] = d.Onset_Type.eq(ACUTE).astype(int)
        outpatient_n, acute_n = int(d.acute.eq(0).sum()), int(d.acute.eq(1).sum())
        if min(outpatient_n, acute_n) <= 20:
            raise ValueError("A specified disease group has insufficient classified cases for the reported analysis.")
        d["steps_per_1000"] = d.avg_steps / 1000
        d["age_per_10_centered"] = (d.age - 60) / 10
        d = categorical_model_data(d)
        for name, formula in FORMULAS.items():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = smf.logit(formula, data=d)
                fitted = model.fit(method="newton", maxiter=200, tol=1e-10, disp=False)
            information = -model.hessian(fitted.params)
            rank = int(np.linalg.matrix_rank(model.exog))
            eigenvalues = np.linalg.eigvalsh(information)
            if (not fitted.mle_retvals.get("converged", False)
                    or rank != model.exog.shape[1] or eigenvalues.min() <= 0
                    or not np.isfinite(fitted.params).all()
                    or not np.isfinite(fitted.bse).all()):
                raise RuntimeError("Logistic model convergence/rank/information check failed.")
            ci = fitted.conf_int(alpha=0.05)
            for term in fitted.params.index:
                item = {"disease_group": group, "model": name, "term": term,
                        "coefficient": float(fitted.params[term]),
                        "standard_error": float(fitted.bse[term]),
                        "odds_ratio": float(np.exp(fitted.params[term])),
                        "ci_95_lower": float(np.exp(ci.loc[term, 0])),
                        "ci_95_upper": float(np.exp(ci.loc[term, 1])),
                        "p_value": float(fitted.pvalues[term])}
                coefficients.append(item)
                if term == "steps_per_1000":
                    results.append({"disease_group": group, "model": name,
                                    "n": len(d), "outpatient_n": outpatient_n, "acute_n": acute_n,
                                    "steps_unit": "1000 steps/day", "log_or": item["coefficient"],
                                    **{k: item[k] for k in ["standard_error", "odds_ratio", "ci_95_lower", "ci_95_upper", "p_value"]}})
            diagnostics.append({"disease_group": group, "model": name,
                                "converged": True, "iterations": int(fitted.mle_retvals["iterations"]),
                                "design_rank": rank, "parameters": int(model.exog.shape[1]),
                                "max_abs_score": float(np.max(np.abs(model.score(fitted.params)))),
                                "information_min_eigenvalue": float(eigenvalues.min()),
                                "log_likelihood": float(fitted.llf),
                                "warnings": [str(w.message) for w in caught]})
    results = pd.DataFrame(results)
    adjusted = results.loc[results.model.eq("Adjusted")].copy()
    if list(adjusted.disease_group) != MODEL_GROUPS:
        raise RuntimeError("The Holm family must contain all five specified adjusted Steps tests.")
    adjusted["p_holm_five_adjusted_steps_tests"] = multipletests(adjusted.p_value, method="holm")[1]
    return results, adjusted, pd.DataFrame(coefficients), diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path, help="Prepared cohort CSV with cvd_type.")
    parser.add_argument("--output-dir", required=True, type=Path, help="New runtime directory outside this source folder.")
    args = parser.parse_args()
    data = validate_cohort(read_csv(args.cohort), require_disease=True)
    display, counts = composition(data)
    results, adjusted, coefficients, diagnostics = fit_groups(data)
    out = output_directory(args.output_dir, [args.cohort])
    display.to_csv(out / "S17_composition_display.csv", index=False)
    results.to_csv(out / "S18_all_five_groups_steps_results.csv", index=False)
    adjusted.to_csv(out / "S18_all_five_groups_adjusted_results.csv", index=False)
    coefficients.to_csv(out / "model_coefficients.csv", index=False)
    write_json(out / "model_diagnostics.json", diagnostics)
    write_json(out / "analysis_specification.json", {
        "input_sha256": digest(args.cohort), "script_sha256": digest(__file__),
        "software": software_versions(), "model_groups": MODEL_GROUPS,
        "composition_column_denominators": counts, "formulas": FORMULAS,
        "references": {"outcome": "Outpatient", "sex": "Female", "smoking": 0, "drinking": 0},
        "scale": "Steps/1000; (age-60)/10; same linear predictors as unscaled variables",
        "complete_cases": "Unadjusted and adjusted models use identical complete cases within each disease group.",
        "inference": "Nominal two-sided model-based 95% Wald CIs; Holm adjustment only across five adjusted Steps tests.",
        "scope": "Revision-stage exploratory case-only setting comparisons; no source-code, date-window or upstream cohort reconstruction.",
        "disclosure": "S17 suppresses small and complementary cells. Other runtime aggregates require review before any sharing.",
    })
    print("Completed S17 composition and all five S18 exploratory models. Runtime aggregates require disclosure review.")


if __name__ == "__main__":
    main()
