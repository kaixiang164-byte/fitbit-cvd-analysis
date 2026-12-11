# Prepared CSV input contract

These are downstream inputs, not source database extracts. Records used to
construct them must be obtained under the appropriate All of Us permissions.
CSV headers are case-sensitive; an optional UTF-8 byte-order mark is accepted.
Files with a `.csv` suffix that actually contain spreadsheet workbooks are not
accepted. Export them as ordinary CSV within the authorised environment first.

## Original prepared cohort

| Field | Required for | Meaning and allowed values |
| --- | --- | --- |
| `person_id` | Both programs | Nonmissing unique linkage identifier. Read as a string; numerically equivalent decimal/scientific export representations are normalised without conversion to binary float. |
| `Group` | Both | `Control` or legacy label `Heart Disease`. `Control` means no recorded CVD under the study definition, not clinically established absence of disease. |
| `Onset_Type` | Both | `Chronic (Office/Outpatient)`, `Acute (Hospital/ER)`, `Other/Unknown`, or missing for cases; `N/A (Control)` or missing for controls. The legacy labels describe recording setting and do not establish biological onset or chronicity. |
| `avg_steps` | Both | Original mean daily steps; finite nonnegative numeric value, or missing before complete-case selection. |
| `age` | Both | Age at `t0`; finite nonnegative numeric value, or missing. |
| `sex_at_birth` | Both | `Female` or `Male`, or missing. |
| `is_smoker` | Both | Original most recent eligible pre-`t0` status: 0 documented never/non-smoker, 1 specified smoker concepts; or missing. Upstream former-smoker and other eligibility restrictions are already reflected in this prepared cohort. |
| `is_drinker` | Both | Original pre-`t0` drinking-frequency category: 0 never/monthly or less; 1 2–4/month or 2–3/week; 2 at least 4/week; or missing. These are categorical frequency groups, not alcohol quantity or severity. |
| `cvd_type` | Disease program only | First qualifying primary CVD diagnosis category, exactly one of the 12 labels below, or missing. No diagnosis-category tie-breaking rule is inferred. |

The model programs retain classified control/outpatient/acute groups as
appropriate. S17 additionally retains unclassified CVD cases. Missing model
covariates are handled by complete-case selection, never recoded to zero.
Unadjusted S18 models use the same complete cases as the adjusted models.
Unsupported codes, duplicate IDs and contradictory control/setting labels
raise errors rather than being silently recoded.

Allowed `cvd_type` values:

```text
Coronary/ischaemic heart disease
Cerebrovascular disease
Peripheral arterial disease
Heart failure
Cardiac arrhythmias
Valvular heart disease
Rheumatic heart disease
Congenital heart disease
Aortic disease
Pericardial disease
Venous thromboembolic conditions
Cardiomyopathy
```

The label `Missing disease category` is created only for the S17 display.
An empty `cvd_type` is not a no-CVD classification and does not contribute to
within-disease models. Other CVD categories never become control participants.

## Earlier-habit input for S19

The minimum input has exactly the linkage field and the two classification
columns: `person_id`, `is_smoker`, `is_drinker`. It must contain the same
prepared participant-ID set as the original cohort; represent unavailable
earlier classifications as missing cells rather than omitting those people.
Identifiers must be unique. Earlier categories use the same coding as the
original columns and must come from eligible records **before `t0 - 12
months`**, the start of the Steps assessment window. That date selection is an
upstream requirement; these programs do not implement it.

A larger earlier file is accepted. Overlapping non-habit fields must agree
with the original within documented export precision. New unrelated columns
are ignored; they cannot replace the original model fields. Numeric comparison
uses `rtol=1e-12`, `atol=1e-10`; equivalent date representations are allowed.

The programs never substitute `diagnosis_date`, `first_wear_date` or
`last_wear_date` for habit-record dates or for `t0`. They do not require these
unrelated fields in the minimum input.
