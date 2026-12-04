"""No non-permissive runtime dependency (AGENTS.md rule 9; #199 adds CatBoost)."""

from __future__ import annotations

from pathlib import Path

from scripts import check_licences as lic


def test_every_installed_runtime_dependency_has_a_permissive_licence() -> None:
    found = lic.closure()
    assert "catboost" in found and "lightgbm" in found
    assert lic.problems(found) == []


def test_catboost_is_apache_2() -> None:
    licence = lic.closure()["catboost"]
    assert licence is not None and "Apache" in licence and lic.is_permissive(licence)


def test_the_check_refuses_copyleft_non_commercial_and_unknown_licences(tmp_path: Path) -> None:
    assert lic.is_permissive("MIT") and lic.is_permissive("BSD-3-Clause | BSD License")
    for licence in ("GPL-3.0-only", "AGPL-3.0", "CC-BY-NC-4.0", "Other/Proprietary License", ""):
        assert not lic.is_permissive(licence)
    assert lic.problems({"somepkg": "GPL-3.0", "gone": None, "ok": "Apache-2.0"}) == [
        "gone: not installed here, licence not checked",
        "somepkg: GPL-3.0",
    ]
    reqs = tmp_path / "requirements.txt"
    reqs.write_text("lightgbm>=4  # a comment\n\n", encoding="utf-8")
    assert "lightgbm" in lic.closure(reqs) and "numpy" in lic.closure(reqs)
