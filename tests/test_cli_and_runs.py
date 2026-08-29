from __future__ import annotations

import json

import pytest

from cellreg import paths, runs
from cellreg.cli import build_parser
from cellreg.operators import resolve_operator


@pytest.fixture(autouse=True)
def _isolated_runs(tmp_path, monkeypatch):
    """Keep the tests out of the project's real runs/ directory."""
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    yield


def test_every_subcommand_parses():
    parser = build_parser()
    commands = [
        ["info"],
        ["build-pairs", "--sequences", "B1", "--stride", "4"],
        ["train", "--model", "uno", "--epochs", "1"],
        ["eval-landmarks", "--operators", "fem", "uno"],
        ["stats", "--from-run", "x", "--reference", "uno"],
        ["severity", "--k", "1", "3"],
        ["robustness", "--operators", "fem", "uno", "--masks", "generated"],
        ["runtime", "--n-pairs", "2"],
        ["figures", "all"],
        ["runs", "--kind", "train"],
        ["identify", "a.pth"],
    ]
    for argv in commands:
        args = parser.parse_args(argv)
        assert callable(args.func), argv


def test_unknown_subcommand_is_rejected():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["not-a-command"])


def test_run_writes_config_manifest_and_index():
    run = runs.Run.create("eval", name="unit-test", config={"a": 1}, note="hello")
    run.log(step=0, loss=1.5)
    run.log(step=1, loss=1.0)
    run.save_summary({"result": 42}, headline="ok")

    record = runs.load_run("unit-test")
    assert record["config"] == {"a": 1}
    assert record["summary"] == {"result": 42}
    assert record["manifest"]["status"] == "done"
    assert record["manifest"]["note"] == "hello"
    assert "python" in record["manifest"]["versions"]

    lines = (run.dir / "metrics.jsonl").read_text().strip().split("\n")
    assert [json.loads(x)["step"] for x in lines] == [0, 1]

    index = runs.list_runs()
    assert index.loc[index["run_id"] == "unit-test", "status"].item() == "done"


def test_run_refuses_to_clobber_without_overwrite():
    runs.Run.create("eval", name="dup", config={})
    with pytest.raises(FileExistsError, match="already exists"):
        runs.Run.create("eval", name="dup", config={})
    runs.Run.create("eval", name="dup", config={}, overwrite=True)  # allowed


def test_failed_runs_are_recorded_as_failed():
    run = runs.Run.create("train", name="broken", config={})
    run.fail("RuntimeError: out of memory")
    index = runs.list_runs("train")
    assert index.loc[index["run_id"] == "broken", "status"].item() == "failed"


def test_find_run_matches_on_config():
    runs.Run.create("train", name="a", config={"model": "uno"}).save_summary({})
    runs.Run.create("train", name="b", config={"model": "fno_small"}).save_summary({})
    assert runs.find_run("train", model="uno") == "a"
    assert runs.find_run("train", model="nope") is None


def test_resolve_operator_understands_fem_and_suffixes(tmp_path):
    assert resolve_operator("fem").kind == "fem"

    weights = tmp_path / "w.pth"
    weights.write_bytes(b"")
    op = resolve_operator(f"uno:{weights}")
    assert op.kind == "model" and op.model == "uno" and op.checkpoint == weights
    assert op.label == "U-NO"


def test_resolve_operator_rejects_unknown_models():
    with pytest.raises(KeyError, match="unknown operator"):
        resolve_operator("not_a_model", checkpoint="x.pth")


def test_resolve_operator_reports_missing_weights():
    with pytest.raises(FileNotFoundError, match="no weights"):
        resolve_operator("uno", checkpoint="/definitely/not/here.pth")
