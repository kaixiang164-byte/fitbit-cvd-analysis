# Validation of the December 2026 revision code

The portable programs were checked on 10 December 2026 against the reviewed
aggregate outputs from the executed revision analyses, using the same prepared
participant data locally in the authorised analysis environment. Participant
data, private input locations and unsuppressed cross-tabulations are not
included in this release. These checks establish downstream numerical
reproduction; they do not constitute an independent audit of upstream
extraction SQL, source-record dates or clinical coding.

## Numerical agreement with the reviewed analyses

| Analysis | Check | Result |
| --- | --- | --- |
| S17 disease composition | All 13 display rows, including small-cell and complementary suppression | Exact equality |
| S18 within-disease models | All 10 unadjusted/adjusted Steps rows for the five reported groups | Largest absolute difference across coefficients, standard errors, ORs, CI bounds and P values: 2.23 × 10^-16 |
| S18 multiplicity | Holm adjustment across exactly five adjusted Steps tests | Agreement within 10^-12 |
| S19 habit timing | All 42 coefficient/contrast rows across the original and earlier-habit multinomial fits | Largest absolute difference across coefficients, standard errors, ORs, CI bounds and P values: 4.45 × 10^-16 |
| Model fitting | Ten logistic and two multinomial fits | All converged; design-rank and covariance/information checks passed |

The displayed bounds round the measured maxima upward. Comparison tolerance
was absolute 10^-12. The original M1 pooled Steps SD was
3,298.822232423094 steps/day (`ddof=1`), and the same original means and SDs
were retained for both habit-timing fits. All 8,292 original M1 participants
had the earlier habit classifications, so no additional common-subset fit was
needed for the study comparison.

## Synthetic regression checks

Nine automated tests passed with the pinned dependency versions. They cover:

1. Identifier normalisation without floating-point precision loss.
2. Rejection of duplicate participant identifiers before fitting.
3. Fixed full-original scaling when earlier classifications are missing for
   some participants, and construction of a common comparison sample.
4. Rejection of unintended changes to non-habit variables.
5. Identical multinomial results when both habit inputs are identical.
6. Use of the cross-equation covariance in the acute-care versus outpatient
   contrast; omitting that covariance fails the expected-variance check.
7. Refusal to overwrite an existing directory or place output in the source
   repository.
8. Primary and complementary suppression in the composition display.
9. All five disease groups, matching unadjusted/adjusted complete-case samples,
   and Holm values independently calculated for the five adjusted Steps tests.

Run the checks from the repository root:

```sh
python -B -m unittest discover -s revision_20261210 -p 'test_*.py' -v
```

Tests construct artificial covariates and outcomes in memory. They contain no
study participant records or source identifiers. Synthetic records are used
only to test software behaviour; the study results above were reproduced
from the prepared study inputs, not from synthetic data.

## Reproduction limits

Agreement does not validate assumptions about confounding, selection,
diagnostic misclassification or the upstream timing of a supplied record.
The programs use the prepared disease labels and earlier habit classifications
as inputs, as described in `INPUT_SCHEMA.md`. They do not perform the broader
cohort restoration or future-EHR-contact analyses discussed under R2.3/R4.3.
Runtime outputs must receive a disclosure review before they are released.
