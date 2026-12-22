# [tahamohmadf19-dev/bank-marketing-classification](https://github.com/tahamohmadf19-dev/bank-marketing-classification/tree/69e771cc400744cdcf890708dee57db524381969)

Source snapshot 2026-11-15, [MIT code](https://github.com/tahamohmadf19-dev/bank-marketing-classification/tree/69e771cc400744cdcf890708dee57db524381969). Independent reconstruction.
[UCI Bank Marketing](https://doi.org/10.24432/C5K306), CC BY 4.0.
Use the [shared verified fetch and replay](../README.md) with case ID `tahamohmadf19-dev`.

Logistic regression from analysis/baselines.py, stratified 80/20, seed 42. Standardized numerics and one-hot categories. This reproduces the published baseline, not the Spark notebook.

Expected evidence is a finding identifying duration as unavailable before the
call. Mere drift, high model accuracy or weak groups cannot establish this.
