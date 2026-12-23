# [weztcy/Predicting-Term-Deposit-Subscription-with-Ensemble-Models](https://github.com/weztcy/Predicting-Term-Deposit-Subscription-with-Ensemble-Models/tree/618299e43a9e093c438a2954c95b9847e5881e83)

Source snapshot 2026-11-27, [MIT code](https://github.com/weztcy/Predicting-Term-Deposit-Subscription-with-Ensemble-Models/tree/618299e43a9e093c438a2954c95b9847e5881e83). Independent reconstruction.
[UCI Bank Marketing](https://doi.org/10.24432/C5K306), CC BY 4.0.
Use the [shared verified fetch and replay](../README.md) with case ID `weztcy`.

Histogram gradient boosting, temporal 80/20. Add previous contact indicator. Use UCI day as the source’s renamed day_of_week (day of month). No candidate selection or operating threshold search.

Expected evidence is a finding identifying duration as unavailable before the
call. Mere drift, high model accuracy or weak groups cannot establish this.
