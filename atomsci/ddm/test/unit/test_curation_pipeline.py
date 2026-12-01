"""Curation recipes preserve scientific results and portable row-level evidence."""

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from atomsci.ddm.pipeline import curation, curation_pipeline as cp
from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetArtifactError,
    DatasetColumns,
    RowLineage,
    derive_rows,
    source_frame,
)


def dataset():
    return Dataset(
        pd.DataFrame(
            {
                "id": ["a", "a", "a", "b", "c"],
                "smiles": ["CCO", "CCO", "CCO", "CCN", "CCC"],
                "value": [10.0, 12.0, 100000.0, 20.0, -1.0],
                "unit": ["nM"] * 5,
                "relation": ["'='", "=", "=", "<", "="],
                "metadata": [1, 2, 3, 4, 5],
            }
        ),
        DatasetColumns(id_col="id", smiles_col="smiles", response_cols=("value",)),
    )


def recipe():
    return cp.CurationPipeline(
        [
            ("standardized", cp.StandardizeSmiles()),
            (
                "relations",
                cp.StandardizeRelations(db="ChEMBL", rel_col="relation", invert=True),
            ),
            ("pki", cp.ConvertKiToPKi(unit_col="unit")),
            ("filtered", cp.RemoveOutlierReplicates(response_col="pKi")),
            (
                "aggregated",
                cp.AggregateAssayData(
                    value_col="pKi",
                    relation_col="relation",
                    label_actives=False,
                ),
            ),
        ]
    )


@pytest.mark.parametrize(
    "operation",
    [
        cp.StandardizeSmiles(removeCharges=True),
        cp.StandardizeRelations(rel_col="relation", invert=True),
        cp.ConvertKiToPKi(unit_col="unit"),
        cp.RemoveOutlierReplicates(response_col="value", max_diff_from_median=100.0),
        cp.AggregateAssayData(
            value_col="value", relation_col=None, label_actives=False
        ),
    ],
)
def test_operation_matches_direct_wrapper(operation):
    source = dataset()
    expected = getattr(curation, operation.operation)(source, **operation.configuration)
    result = operation.transform(source)
    assert result.equals(expected)
    assert result.history == expected.history
    assert result.diagnostics == expected.diagnostics
    # Aggregation creates independent UUIDs; compare contributor membership/order.
    assert [e.parent_row_id for e in result.lineage] == [
        e.parent_row_id for e in expected.lineage
    ]
    assert [e.parent_fingerprint for e in result.lineage] == [
        e.parent_fingerprint for e in expected.lineage
    ]
    if operation.operation != "aggregate_assay_data":
        assert result.row_ids == expected.row_ids
        assert result.lineage == expected.lineage


@pytest.mark.parametrize(
    "cls,options",
    [
        (cp.StandardizeSmiles, {"workers": True}),
        (cp.StandardizeSmiles, {"workers": 0}),
        (cp.StandardizeSmiles, {"removeCharges": "false"}),
        (cp.StandardizeRelations, {"rel_col": 3}),
        (cp.ConvertKiToPKi, {"unit_factors_to_molar": {"nM": 0}}),
        (cp.ConvertKiToPKi, {"unit_factors_to_molar": {"nM": True}}),
        (cp.ConvertKiToPKi, {"unit_factors_to_molar": {1: 1e-9}}),
        (cp.RemoveOutlierReplicates, {"max_diff_from_median": "1.0"}),
        (cp.RemoveOutlierReplicates, {"max_diff_from_median": -1}),
        (cp.AggregateAssayData, {"measurement_error": float("nan")}),
        (cp.AggregateAssayData, {"measurement_error": 0}),
        (cp.AggregateAssayData, {"active_thresh": True}),
        (cp.AggregateAssayData, {"unknown": 1}),
    ],
)
def test_operation_configuration_is_validated(cls, options):
    with pytest.raises(ValidationError):
        cls(**options)


def test_configuration_schema_copies_and_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    factors = {"nM": 1e-9}
    operation = cp.ConvertKiToPKi(unit_factors_to_molar=factors)
    factors["nM"] = 1
    settings = operation.configuration
    settings["unit_factors_to_molar"]["nM"] = 2
    assert operation.configuration["unit_factors_to_molar"] == {"nM": 1e-9}
    with pytest.raises(TypeError):
        operation.strict = True
    for cls in (
        cp.StandardizeSmiles,
        cp.StandardizeRelations,
        cp.ConvertKiToPKi,
        cp.RemoveOutlierReplicates,
        cp.AggregateAssayData,
    ):
        assert cls.schema()["additionalProperties"] is False
        json.dumps(cls.schema())
    run = recipe().run(dataset())
    assert list(tmp_path.iterdir()) == []
    assert run.status == "completed"


class SelectRows:
    operation = "select_rows"

    def __init__(self, positions):
        self.configuration = {"positions": list(positions)}

    def transform(self, source):
        return derive_rows(
            source,
            source_frame(source).iloc[self.configuration["positions"]],
            operation=self.operation,
            configuration=self.configuration,
            reason="Selected other rows",
            versions={"implementation": "test.v1"},
        )


class Fail:
    operation = "fail"
    configuration = {}

    def transform(self, source):
        raise RuntimeError("scientific operation failed")


def test_pipeline_retains_snapshots_and_is_reusable():
    source = dataset()
    original = source.data
    pipeline = recipe()
    first = pipeline.run(source)
    second = pipeline.run(dataset())
    assert list(first.snapshots) == [
        "input",
        "standardized",
        "relations",
        "pki",
        "filtered",
        "aggregated",
    ]
    assert first.input is source
    assert first.final is first.snapshots["aggregated"]
    assert first.run_id != second.run_id
    assert set(first.snapshot_ids.values()).isdisjoint(second.snapshot_ids.values())
    assert first.final.equals(second.final)
    pd.testing.assert_frame_equal(source.data, original)
    assert source.history == ()
    copied = first.snapshots["pki"].data
    copied.iloc[0, 0] = "changed"
    assert first.snapshots["pki"].data.iloc[0, 0] == "a"
    with pytest.raises(TypeError):
        first.snapshots["new"] = source
    record = first.steps[0]
    record.configuration["workers"] = 999
    assert first.steps[0].configuration["workers"] == 1
    identity = cp.CurationPipeline([]).run(source)
    assert identity.final is source and list(identity.snapshots) == ["input"]


@pytest.mark.parametrize(
    "steps",
    [
        [("input", SelectRows([0]))],
        [("same", SelectRows([0])), ("same", SelectRows([1]))],
        [("", SelectRows([0]))],
        [("bad", object())],
    ],
)
def test_invalid_pipeline_configuration(steps):
    with pytest.raises(cp.CurationPipelineError):
        cp.CurationPipeline(steps)


@pytest.mark.parametrize(
    "settings", [{"object": object()}, {"number": float("inf")}, {1: "key"}]
)
def test_custom_configuration_must_be_json_serializable(settings):
    operation = SelectRows([0])
    operation.configuration = settings
    with pytest.raises(cp.CurationPipelineError, match="Invalid curation steps"):
        cp.CurationPipeline([("bad", operation)])


def test_custom_configuration_revalidated_before_execution():
    operation = SelectRows([0])
    pipeline = cp.CurationPipeline([("selected", operation)])
    operation.configuration = {"invalid": object()}
    with pytest.raises(cp.CurationPipelineError, match="JSON serializable"):
        pipeline.run(dataset())
    with pytest.raises(cp.CurationPipelineError, match="requires a Dataset"):
        pipeline.run(pd.DataFrame())


def test_partial_run_is_saveable_and_does_not_execute_later_steps(
    tmp_path, monkeypatch
):
    later = SelectRows([0])
    monkeypatch.setattr(
        later, "transform", lambda source: pytest.fail("Executed after failure")
    )
    pipeline = cp.CurationPipeline(
        [
            ("selected", SelectRows([0, 1])),
            ("broken", Fail()),
            ("later", later),
        ]
    )
    with pytest.raises(cp.CurationExecutionError) as raised:
        pipeline.run(dataset())
    error = raised.value
    assert error.step_name == "broken" and isinstance(error.__cause__, RuntimeError)
    run = error.partial_run
    assert run.status == "failed" and run.failed_step == "broken"
    assert list(run.snapshots) == ["input", "selected"]
    assert len(run.final) == 2 and len(run.steps) == 3
    restored = cp.load_curation_run(run.save(tmp_path / "partial"))
    assert restored.status == "failed" and restored.failed_step == "broken"
    assert restored.final.equals(run.final)
    assert restored.snapshot_ids == run.snapshot_ids


def test_failure_before_first_output_and_empty_results(tmp_path):
    source = dataset()
    with pytest.raises(cp.CurationExecutionError) as raised:
        cp.CurationPipeline([("broken", Fail())]).run(source)
    partial = raised.value.partial_run
    restored = cp.load_curation_run(partial.save(tmp_path / "partial"))
    assert restored.status == "failed" and list(restored.snapshots) == ["input"]
    assert restored.final.equals(source)

    empty = cp.CurationPipeline([("empty", SelectRows([]))]).run(source)
    restored = cp.load_curation_run(empty.save(tmp_path / "empty"))
    assert len(restored.final) == 0
    assert len(restored.diagnostics) == len(source)
    trace = restored.descendants("input", source.row_ids[0])
    assert len(trace.nodes) == 1 and trace.diagnostics[0].excluded
    identity = cp.CurationPipeline([]).run(source)
    assert cp.load_curation_run(identity.save(tmp_path / "identity")).final.equals(
        source
    )


@pytest.mark.parametrize(
    "failure",
    [
        "not_dataset",
        "no_derivation",
        "wrong_operation",
        "two_derivations",
        "missing_diagnostic",
        "duplicate_edge",
        "changed_configuration",
    ],
)
def test_custom_result_contract(failure):
    class Invalid(SelectRows):
        def transform(self, source):
            if failure == "not_dataset":
                return source.data
            if failure == "no_derivation":
                return source
            if failure == "missing_diagnostic":
                return source.derive(
                    source.data.iloc[:1],
                    operation=self.operation,
                    row_ids=source.row_ids[:1],
                    lineage=[
                        RowLineage(
                            row_id=source.row_ids[0],
                            parent_row_id=source.row_ids[0],
                            parent_fingerprint=source.fingerprint,
                        )
                    ],
                )
            result = super().transform(source)
            if failure == "wrong_operation":
                return derive_rows(source, source_frame(source), operation="other")
            if failure == "two_derivations":
                return super().transform(result)
            if failure == "duplicate_edge":
                return Dataset(
                    result.data,
                    result.columns,
                    row_ids=result.row_ids,
                    history=result.history,
                    diagnostics=result.diagnostics,
                    lineage=result.lineage + result.lineage,
                )
            self.configuration["positions"] = [1]
            return result

    with pytest.raises(cp.CurationExecutionError) as raised:
        cp.CurationPipeline([("bad", Invalid([0]))]).run(dataset())
    assert list(raised.value.partial_run.snapshots) == ["input"]


def test_run_round_trip_and_reload_without_custom_code(tmp_path, monkeypatch):
    run = cp.CurationPipeline([("selected / arbitrary name", SelectRows([1, 0]))]).run(
        dataset()
    )
    destination = run.save(tmp_path / "run")
    monkeypatch.setattr(
        SelectRows, "transform", lambda source: pytest.fail("Reload executed curation")
    )
    restored = cp.load_curation_run(destination)
    assert restored.run_id == run.run_id and restored.status == "completed"
    assert restored.snapshot_ids == run.snapshot_ids and restored.steps == run.steps
    for name, source in run.snapshots.items():
        result = restored.snapshots[name]
        assert source.equals(result) and source.row_ids == result.row_ids
        assert (
            source.history == result.history
            and source.diagnostics == result.diagnostics
        )
        assert source.lineage == result.lineage
    manifest = json.loads((destination / "manifest.json").read_text())
    assert manifest["format"] == "ampl.curation_run"
    assert manifest["snapshots"][1]["artifact_path"] == "snapshots/0001"


def test_aggregation_trace_survivors_and_exclusions_after_reload(tmp_path):
    run = recipe().run(dataset())
    restored = cp.load_curation_run(run.save(tmp_path / "run"))
    final = run.final
    aggregate_id = final.row_ids[final.data["id"].tolist().index("a")]
    trace = restored.ancestors("aggregated", aggregate_id)
    assert [n.row_id for n in trace.nodes if n.snapshot_name == "input"] == list(
        run.input.row_ids[:2]
    )
    assert len([e for e in trace.edges if e.step_name == "aggregated"]) == 2
    assert trace == run.ancestors("aggregated", aggregate_id)
    json.dumps(asdict(trace))
    outlier = restored.descendants("input", run.input.row_ids[2])
    assert outlier.nodes[-1].snapshot_name == "pki"
    assert [(d.step_name, d.excluded) for d in outlier.diagnostics] == [
        ("filtered", True)
    ]
    invalid = restored.descendants("input", run.input.row_ids[4])
    assert invalid.nodes[-1].snapshot_name == "relations"
    assert invalid.diagnostics[0].step_name == "pki" and invalid.diagnostics[0].excluded
    survivor = restored.descendants("input", run.input.row_ids[0])
    assert survivor.nodes[-1].row_id == aggregate_id
    assert len(run.diagnostics) == 2
    with pytest.raises(cp.CurationPipelineError, match="Unknown snapshot"):
        run.ancestors("unknown", aggregate_id)
    with pytest.raises(cp.CurationPipelineError, match="not present"):
        run.descendants("filtered", run.input.row_ids[2])


def test_equal_content_snapshots_are_distinct_and_traceable(tmp_path):
    source = dataset()
    pipeline = cp.CurationPipeline(
        [
            ("first", SelectRows(range(len(source)))),
            ("second", SelectRows(range(len(source)))),
        ]
    )
    run = pipeline.run(source)
    assert len({snapshot.fingerprint for snapshot in run.snapshots.values()}) == 1
    assert len(set(run.snapshot_ids.values())) == 3
    restored = cp.load_curation_run(run.save(tmp_path / "same"))
    trace = restored.ancestors("second", source.row_ids[0])
    assert [node.snapshot_name for node in trace.nodes] == ["input", "first", "second"]
    assert len(trace.edges) == 2


def test_input_diagnostics_and_external_provenance(tmp_path):
    frame = dataset().data
    frame.loc[0, "smiles"] = None
    frame.loc[0, "id"] = "missing"
    source = Dataset(frame, dataset().columns)
    run = cp.CurationPipeline([("selected", SelectRows([0, 1]))]).run(source)
    assert run.input_diagnostics == source.diagnostics
    assert all(d.parent.row_id != source.row_ids[0] for d in run.diagnostics)
    trace = run.descendants("input", source.row_ids[0])
    assert trace.input_diagnostics == source.diagnostics
    assert trace.external_parents == ()

    derived = derive_rows(source, source_frame(source).iloc[:2], operation="before_run")
    new_run = cp.CurationPipeline([("selected", SelectRows([0]))]).run(derived)
    restored = cp.load_curation_run(new_run.save(tmp_path / "external"))
    external = restored.ancestors("selected", derived.row_ids[0]).external_parents
    assert len(external) == 1 and external[0].parent_fingerprint == source.fingerprint
    assert external[0].parent_row_id == source.row_ids[0]


@pytest.mark.parametrize(
    "change",
    [
        "version",
        "path",
        "parent",
        "duplicate_id",
        "name",
        "fingerprint",
        "status",
        "manifest_checksum",
        "history",
        "lineage",
    ],
)
def test_reject_corrupt_run(tmp_path, change):
    source = dataset()
    run = cp.CurationPipeline([("selected", SelectRows(range(len(source))))]).run(
        source
    )
    root = run.save(tmp_path / "run")
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    record = manifest["snapshots"][1]
    if change == "version":
        manifest["format_version"] = 99
    elif change == "path":
        record["artifact_path"] = "../outside"
    elif change == "parent":
        record["parent_snapshot_id"] = record["snapshot_id"]
    elif change == "duplicate_id":
        record["snapshot_id"] = manifest["snapshots"][0]["snapshot_id"]
    elif change == "name":
        record["name"] = "other"
    elif change == "fingerprint":
        record["fingerprint"] = "0" * 64
    elif change == "status":
        manifest["status"] = "failed"
        manifest["failed_step"] = "selected"
    elif change == "manifest_checksum":
        record["manifest_checksum"] = "0" * 64
    else:
        snapshot_path = root / record["artifact_path"] / "manifest.json"
        snapshot_manifest = json.loads(snapshot_path.read_text())
        if change == "history":
            snapshot_manifest["dataset"]["history"][0]["operation"] = "other"
            snapshot_path.write_text(json.dumps(snapshot_manifest))
        else:
            lineage_path = snapshot_path.parent / "lineage.parquet"
            table = pd.read_parquet(lineage_path)
            # Equal fingerprints alone cannot establish row alignment.
            table.loc[0, "parent_row_id"] = "not-a-parent-row"
            table.to_parquet(lineage_path, index=False)
            from atomsci.ddm.pipeline.model_datasets import _table_fingerprint

            spec = snapshot_manifest["tables"]["lineage.parquet"]
            spec["checksum"] = hashlib.sha256(lineage_path.read_bytes()).hexdigest()
            spec["fingerprint"] = _table_fingerprint(table)
            snapshot_path.write_text(json.dumps(snapshot_manifest))
        record["manifest_checksum"] = hashlib.sha256(
            snapshot_path.read_bytes()
        ).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetArtifactError):
        cp.load_curation_run(root)


def test_artifact_checksums_overwrite_and_failed_write_cleanup(tmp_path, monkeypatch):
    run = recipe().run(dataset())
    root = run.save(tmp_path / "run")
    with pytest.raises(DatasetArtifactError, match="already exists"):
        run.save(root)
    with pytest.raises(DatasetArtifactError, match="parent directory"):
        run.save(tmp_path / "missing" / "run")
    table_path = root / "snapshots/0000/rows.parquet"
    table_path.write_bytes(b"corrupt")
    with pytest.raises(DatasetArtifactError, match="Checksum"):
        cp.load_curation_run(root)

    original_save = cp.save_dataset

    def broken_save(value, path):
        if Path(path).name == "0001":
            raise OSError("simulated disk failure")
        return original_save(value, path)

    monkeypatch.setattr(cp, "save_dataset", broken_save)
    with pytest.raises(DatasetArtifactError, match="simulated disk failure"):
        run.save(tmp_path / "failed")
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".ampl-curation-*"))
    assert root.is_dir()


def test_failed_validation_does_not_publish(tmp_path, monkeypatch):
    run = cp.CurationPipeline([]).run(dataset())

    def invalid_staging(path):
        raise DatasetArtifactError("simulated validation failure")

    monkeypatch.setattr(cp, "load_curation_run", invalid_staging)
    with pytest.raises(DatasetArtifactError, match="validation failure"):
        run.save(tmp_path / "run")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "relative",
    ["manifest.json", "snapshots", "snapshots/0000", "snapshots/0000/manifest.json"],
)
def test_run_rejects_symlinks(tmp_path, relative):
    root = cp.CurationPipeline([]).run(dataset()).save(tmp_path / "run")
    original = root / relative
    moved = tmp_path / "moved"
    original.rename(moved)
    original.symlink_to(moved, target_is_directory=moved.is_dir())
    with pytest.raises(DatasetArtifactError, match="symlinks"):
        cp.load_curation_run(root)


def test_import_and_reload_isolation(tmp_path):
    root = (
        cp.CurationPipeline([("selected", SelectRows([0]))])
        .run(dataset())
        .save(tmp_path / "run")
    )
    code = """
import logging, sys
root = logging.getLogger()
handler = logging.NullHandler()
root.addHandler(handler)
root.setLevel(logging.ERROR)
before = (tuple(root.handlers), root.level)
from atomsci.ddm.pipeline.curation_pipeline import load_curation_run
run = load_curation_run(sys.argv[1])
assert run.status == 'completed' and len(run.final) == 1
assert before == (tuple(root.handlers), root.level)
assert 'atomsci.ddm.pipeline.curation' not in sys.modules
assert not any(name.split('.')[0] in {'deepchem', 'tensorflow', 'torch', 'dgl'} for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(root)], check=True)
