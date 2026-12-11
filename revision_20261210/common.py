"""Shared validation and model summaries for the December 2026 revision.

These functions operate on already-prepared cohorts. They do not query source
records, reconstruct eligibility, or validate upstream measurement dates.
"""
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.stats import norm
import statsmodels

OUTPATIENT = "Chronic (Office/Outpatient)"
ACUTE = "Acute (Hospital/ER)"
MODEL_FIELDS = ["avg_steps", "age", "sex_at_birth", "is_smoker", "is_drinker"]
LEVELS = {"sex_at_birth": ["Female", "Male"], "is_smoker": [0, 1],
          "is_drinker": [0, 1, 2]}


def normalize_id(value):
    """Compare numeric export representations without float-rounding IDs."""
    if pd.isna(value) or not str(value).strip():
        raise ValueError("Missing participant identifier.")
    value = str(value).strip()
    try:
        number = Decimal(value)
    except InvalidOperation:
        return value
    if not number.is_finite():
        raise ValueError("Nonfinite participant identifier.")
    return format(number.normalize(), "f")


def read_csv(path):
    data = pd.read_csv(path, dtype={"person_id": str}, encoding="utf-8-sig")
    if "person_id" not in data:
        raise ValueError("Input requires a person_id column.")
    data["person_id"] = data.person_id.map(normalize_id)
    if not data.person_id.is_unique:
        raise ValueError("Participant identifiers must be unique.")
    return data


def validate_cohort(data, require_disease=False):
    required = ["person_id", "Group", "Onset_Type", *MODEL_FIELDS]
    if require_disease:
        required.append("cvd_type")
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    d = data.copy()
    d["person_id"] = d.person_id.map(normalize_id)
    if not d.person_id.is_unique:
        raise ValueError("Participant identifiers must be unique.")
    if not d.Group.isin(["Control", "Heart Disease"]).all():
        raise ValueError("Unexpected Group label.")
    allowed = [OUTPATIENT, ACUTE, "Other/Unknown", "N/A (Control)"]
    if not (d.Onset_Type.isna() | d.Onset_Type.isin(allowed)).all():
        raise ValueError("Unexpected Onset_Type label.")
    control = d.Group.eq("Control")
    if (control & d.Onset_Type.isin([OUTPATIENT, ACUTE, "Other/Unknown"])).any():
        raise ValueError("Control participants cannot carry a CVD setting.")
    if ((~control) & d.Onset_Type.eq("N/A (Control)")).any():
        raise ValueError("CVD participants cannot carry a control setting.")
    for field in ["avg_steps", "age", "is_smoker", "is_drinker"]:
        d[field] = pd.to_numeric(d[field], errors="raise")
        if not np.isfinite(d[field].dropna().to_numpy(dtype=float)).all():
            raise ValueError("Nonfinite values in " + field)
    if (d[["avg_steps", "age"]] < 0).any().any():
        raise ValueError("Steps and age cannot be negative.")
    for field, levels in LEVELS.items():
        if not d[field].dropna().isin(levels).all():
            raise ValueError("Unexpected category in " + field)
    return d


def categorical_model_data(data):
    d = data.copy()
    for field, levels in LEVELS.items():
        d[field] = pd.Categorical(d[field], categories=levels)
    return d


def outcome(data):
    return pd.Series(np.select([
        data.Group.eq("Control"), data.Onset_Type.eq(OUTPATIENT),
        data.Onset_Type.eq(ACUTE)], [0, 1, 2], default=np.nan), index=data.index)


def multinomial_contrasts(params, covariance, label, n):
    """All coefficient contrasts with covariance ordered by outcome equation.

    The factor 1.96 deliberately reproduces the reported M1 implementation.
    The third contrast is acute minus outpatient in the same multinomial fit.
    """
    k = len(params.index)
    matrix = np.asarray(covariance, dtype=float)
    if params.shape[1] != 2 or matrix.shape != (2 * k, 2 * k):
        raise ValueError("Expected two nonreference equations and their joint covariance.")
    rows = []
    for pos, term in enumerate(params.index):
        for name, weights in [
            ("Outpatient vs control", [1., 0.]),
            ("Acute vs control", [0., 1.]),
            ("Acute vs outpatient", [-1., 1.]),
        ]:
            vector = np.zeros(2 * k)
            vector[pos], vector[pos + k] = weights
            beta = float(np.dot(weights, params.iloc[pos].to_numpy()))
            variance = float(vector @ matrix @ vector)
            if not np.isfinite(variance) or variance <= 0:
                raise RuntimeError("Contrast variance must be positive and finite.")
            se = float(np.sqrt(variance))
            rows.append({"model": label, "term": term, "contrast": name,
                         "log_OR": beta, "SE": se, "OR": float(np.exp(beta)),
                         "CI_lower": float(np.exp(beta - 1.96 * se)),
                         "CI_upper": float(np.exp(beta + 1.96 * se)),
                         "p_value": float(2 * norm.sf(abs(beta / se))), "n": int(n)})
    return rows


def software_versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def output_directory(path, inputs):
    """Use a new runtime directory outside this source package."""
    destination = Path(path).expanduser().resolve()
    source_root = Path(__file__).resolve().parent.parent
    if destination == source_root or source_root in destination.parents:
        raise ValueError("Runtime outputs must be outside the source package.")
    if any(destination == Path(p).expanduser().resolve() for p in inputs):
        raise ValueError("Output directory cannot be an input file.")
    if destination.exists():
        raise FileExistsError("Refusing to overwrite an existing output directory.")
    destination.mkdir(parents=True)
    return destination


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
