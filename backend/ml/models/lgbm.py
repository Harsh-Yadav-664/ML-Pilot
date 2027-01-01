"""LightGBM's scikit-learn classes for tables with any column names.

LightGBM refuses names that contain JSON characters (``Rate [%]``, ``a,b``, ``x:y``) and two names
that differ only in spaces. Such a table is passed on with plain names (``c0``, ``c1``, ...) in the
same order; every other table is passed on as it is. Callers read results by column position.
"""

from __future__ import annotations

import re
from typing import Any

import lightgbm as lgb
import pandas as pd

_REFUSED = re.compile(r'[",:\[\]{}]')


def plain_names(x: Any) -> Any:
    if not isinstance(x, pd.DataFrame):
        return x
    names = [re.sub(r"\s", "_", str(c)) for c in x.columns]
    if len(set(names)) == len(names) and not any(map(_REFUSED.search, names)):
        return x
    return x.set_axis([f"c{i}" for i in range(x.shape[1])], axis=1)


class _AnyNames:
    def fit(self, X: Any, y: Any, *args: Any, eval_set: Any = None, **kwargs: Any) -> Any:
        if eval_set is not None:
            eval_set = [(plain_names(a), b) for a, b in eval_set]
        return super().fit(plain_names(X), y, *args, eval_set=eval_set, **kwargs)  # type: ignore[misc]

    def predict(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        return super().predict(plain_names(X), *args, **kwargs)  # type: ignore[misc]


class LGBMClassifier(_AnyNames, lgb.LGBMClassifier):
    def predict_proba(self, X: Any, *args: Any, **kwargs: Any) -> Any:
        return super().predict_proba(plain_names(X), *args, **kwargs)


class LGBMRegressor(_AnyNames, lgb.LGBMRegressor):
    pass
