import json
from pathlib import Path

import pytest
from study import score


def test_response(tmp_path: Path):
    key = tmp_path / "key"
    key.write_text(
        json.dumps(
            {
                "R01": {"hit": False, "kind": "copy", "seconds": 2},
                "R02": {"hit": True, "kind": "clean", "seconds": 1},
            }
        )
    )
    form = tmp_path / "form"
    header = "case,decision,seconds,evidence\n"
    row = "R01,copy,45,equal\n"
    form.write_text(header + row + "R02,clear,60,checked\n")
    result = score(key, form)
    assert result["human"]["detection_rate"] == 1 and result["human"]["alarm_rate"] == 0
    assert (
        result["machine"]["detection_rate"] == 0
        and result["machine"]["alarm_rate"] == 1
    )
    assert result["human"]["total_seconds"] == 105
    assert result["disagreements"] == [
        {"case": "R01", "control": False, "human_detected": True},
        {"case": "R02", "control": True, "human_alert": False},
    ]
    form.write_text(
        header + "R01,uncertain,600,no provenance\nR02,copy|slice,32,observed\n"
    )
    abstention = score(key, form)
    assert abstention["abstained"] == 1 and abstention["human"]["detected"] == 0
    assert abstention["human"]["alarms"] == 1
    for bad in (row, "R02,clear,nan,ok\n", "R02,copy,601,ok\n", "R02,clear,4,\n"):
        form.write_text(header + row + bad)
        with pytest.raises(ValueError):
            score(key, form)
