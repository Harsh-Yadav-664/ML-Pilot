# Public case intake · benchmark B

Admit only cases with an identifiable original analysis, documented correction,
redistribution or reuse rights for **both** data and code, matched metric and
population, pinned artifact hashes and a local CPU replay. Record model fitting
boundaries, source date, held-out period and exact expected evidence before
auditing. Keep a corrected negative control. Never run downloaded scripts on fetch.

## Exclusions pending evidence

* [Kapoor and Narayanan (2023)](https://doi.org/10.1016/j.patter.2023.100804)
  re-examine civil war prediction. For Muchlinski et al., the [replication notes](https://github.com/somiasaeed/dm_study_reproduce)
  describe already-imputed [archive files](https://doi.org/10.7910/DVN/KRKWK8).
  They cannot establish the original fit boundary. Neither the replication nor
  the [raw mirror](https://github.com/jordan-klein/muchlinksi_replication)
  had a reuse license verified in this review. Do not substitute synthetic data.
* The [synthetic demo](https://github.com/e-biswas/reproforensics-muchlinski-demo)
  explicitly plants a mechanism. It is ineligible even if a license is supplied.

[Three documented leaks on other datasets](independent/).
[Selection](selection/) is a pipeline control only. See [five public pipeline replays](bank/) on one real dataset.
For tool context, [Cleanlab 2.9.0](https://github.com/cleanlab/cleanlab/tree/v2.9.0/cleanlab/datalab/internal/issue_manager)
separates duplicate and underperforming-group checks. Keep those signals distinct
from evidence about the selector fit boundary. No comparative run was performed.
