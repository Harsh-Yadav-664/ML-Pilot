# [diskaver-it/bank-marketing-ml](https://github.com/diskaver-it/bank-marketing-ml/tree/ce99d5b65271677cc04fafd116276d2d264a4e61)

Source snapshot 2026-09-11, [MIT code](https://github.com/diskaver-it/bank-marketing-ml/tree/ce99d5b65271677cc04fafd116276d2d264a4e61). Independent reconstruction.
[UCI Bank Marketing](https://doi.org/10.24432/C5K306), CC BY 4.0.
Use the [shared verified fetch and replay](../README.md) with case ID `diskaver-it`.

Logistic regression in measure_leakage_effect. Stratified 80/20, seed 42. Separate a previous-contact flag from elapsed days, group rare levels at 10. Use UCI names instead of OpenML aliases. Complete data need no imputation.

Expected evidence is a finding identifying duration as unavailable before the
call. Mere drift, high model accuracy or weak groups cannot establish this.
