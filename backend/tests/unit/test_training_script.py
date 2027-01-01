"""The exported training script holds text from the data and the language model only as data."""

from __future__ import annotations

import ast

from app.db.models import Experiment
from app.services.export_service import training_script


def test_model_text_and_column_names_cannot_become_code():
    exp = Experiment(
        id="e",
        hypothesis="Ratio helps\nimport os\nos.system('echo pwned')\r\x0c\u2028os.abort()",
        model_name="LGBMClassifier",
        dataset_version="data.csv",
        parameters={"target_encoding": {"classes": ["a", "b"]}, "target_column": 'y"]; boom(); ["'},
    )
    tree = ast.parse(training_script(exp))
    called = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not called & {"os.system", "os.abort", "boom"}
