"""End-to-end CLI tests on the synthetic book."""

from __future__ import annotations

import json

import pytest

from sa_credit_scorecard import __version__, main


def test_json_output_is_complete(applications_csv, capsys):
    assert main(["--data", applications_csv, "--json", "--bins", "5"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["data"]["rows"] > 0
    assert set(payload["metrics"]) == {"train", "holdout"}
    assert "gini" in payload["metrics"]["holdout"]
    assert payload["psi_holdout"]["band"] in {"stable", "monitor", "shifted"}


def test_table_output_renders(applications_csv, capsys):
    assert main(["--data", applications_csv, "--bins", "5"]) == 0
    out = capsys.readouterr().out
    assert "gini" in out and "KS" and "PSI" in out
    assert "Adverse-action reasons" in out


def test_cutoff_effect_is_reported(applications_csv, capsys):
    assert (
        main(["--data", applications_csv, "--json", "--bins", "5", "--cutoff", "620"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    effect = payload["cutoff_effect"]
    assert 0.0 <= effect["approval_rate"] <= 1.0
    assert 0.0 <= effect["bad_rate_among_declined"] <= 1.0


def test_points_table_is_written(applications_csv, tmp_path, capsys):
    target = tmp_path / "points.csv"
    assert (
        main(
            [
                "--data",
                applications_csv,
                "--json",
                "--bins",
                "5",
                "--write-points",
                str(target),
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert target.exists()
    header = target.read_text().splitlines()[0]
    assert header == "feature,bin,count,bad_rate,woe,points"


def test_holdout_split_is_respected(applications_csv, capsys):
    assert (
        main(["--data", applications_csv, "--json", "--holdout", "0.25", "--bins", "5"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    rows = payload["data"]["rows"]
    holdout = payload["data"]["holdout_rows"]
    assert holdout == pytest.approx(rows * 0.25, abs=3)


def test_version_is_exposed():
    assert __version__ == "0.1.0"
