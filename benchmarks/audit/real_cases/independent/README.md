# Documented leaks on three other datasets (#193)

Each case is replayed twice: as it was first done, and as its source corrected it. Both go through
`mlpilot audit` with no availability declaration. The replay code is ours; no downloaded code is run.
Data is fetched at run time, checked against a SHA-256 in `replay.py`, and not redistributed here.

```
python benchmarks/audit/real_cases/independent/replay.py /tmp/real-cases
```

Run with Python 3.13, scikit-learn 1.9.1, pandas 3.1.2 and NumPy 2.6.0. The first run downloads the data.

| Case | Source of the leak and its correction | Data and its licence | Documented leak | What counts as found |
|---|---|---|---|---|
| credit | [Kaggle's data leakage lesson](https://www.kaggle.com/code/alexisbcook/data-leakage): 0.98 falls to 0.83 | `CreditCard` from the R package AER (GPL-2 or GPL-3), via [Rdatasets](https://github.com/vincentarelbundock/Rdatasets). No separate data licence is stated | Card spending (four columns) predicts who was given a card | A leakage finding on one of the four columns |
| har | [Saeb et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5441397/) (CC BY 4.0): record-wise error about 2%, subject-wise 7 to 9% | UCI smartphone activity data (CC BY 4.0), from a [Hugging Face copy](https://huggingface.co/datasets/Beothuk/uci-har-federated) | One person's windows on both sides of the split | A train and test overlap finding |
| colon | [Ambroise and McLachlan 2002](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442/): selection bias in gene studies | [OpenML 45087](https://www.openml.org/d/45087), licence given only as "Public" | Genes chosen using the labels of the evaluation samples | A feature selection finding |

Two of the three licences are less clear than the issue asks for, so treat `credit` and `colon` as
extra evidence. `har`, with the five analyses in [bank](../bank/), does not depend on them.

The colon replay is not the paper's method (20 genes by F test and a linear SVM, not recursive
elimination) and shows a much smaller gap than the paper's.

The colon rule first also counted scaler findings as "found". Those are a different problem from the
documented one, so the rule was narrowed after seeing the output. It changes no other case.
