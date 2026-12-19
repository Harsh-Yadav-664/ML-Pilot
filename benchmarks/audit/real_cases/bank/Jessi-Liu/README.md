# [Jessi-Liu/bank-marketing-prediction](https://github.com/Jessi-Liu/bank-marketing-prediction/tree/441f235ac38717b9fc19beb142bf31335090fd45)

Source snapshot 2026-06-04, [MIT code](https://github.com/Jessi-Liu/bank-marketing-prediction/tree/441f235ac38717b9fc19beb142bf31335090fd45). Independent reconstruction.
[UCI Bank Marketing](https://doi.org/10.24432/C5K306), CC BY 4.0.
Use the [shared verified fetch and replay](../README.md) with case ID `Jessi-Liu`.

XGBoost in duration_leakage_analysis. Stratified 80/20, seed 42. Log-transform duration, balance and previous contacts. Reproduce the threshold-free ROC AUC only. Omit the source’s threshold search on evaluation labels.

Expected evidence is a finding identifying duration as unavailable before the
call. Mere drift, high model accuracy or weak groups cannot establish this.
