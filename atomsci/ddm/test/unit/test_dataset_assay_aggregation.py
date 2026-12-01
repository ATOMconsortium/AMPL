"""Dataset curation contracts and scientific compatibility for assay aggregation."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetColumns,
    DatasetError,
    load_dataset,
    save_dataset,
)
from atomsci.ddm.utils.curate_data import aggregate_assay_data


ROOT = Path(__file__).resolve().parents[4]


def assay(frame: pd.DataFrame, *, prepared: bool = False) -> Dataset:
    return Dataset(
        frame,
        DatasetColumns(
            id_col="id",
            smiles_col="smiles",
            response_cols=("value",),
            molecular_identity_col="canonical" if prepared else None,
        ),
    )


def test_aliases_lineage_roles_and_source_isolation(tmp_path):
    source = assay(
        pd.DataFrame(
            {
                "id": ["b", "a", "b"],
                "smiles": ["OCC", "CCO", "OCC"],
                "value": [1.0, 3.0, 5.0],
                "relation": ["="] * 3,
                "units": ["nM"] * 3,
            }
        )
    )
    original = source.data
    result = aggregate_assay_data(
        source,
        value_col="value",
        output_value_col="mean",
        relation_col="relation",
        label_actives=False,
    )
    assert isinstance(result, Dataset)
    assert len(result) == 1 and result.data.loc[0, "mean"] == 3.0
    assert result.data.loc[0, "id"] == "a" and result.data.loc[0, "smiles"] == "CCO"
    assert result.columns.response_cols == ("mean",)
    assert result.columns.molecular_identity_col == "base_rdkit_smiles"
    assert set(result.row_ids).isdisjoint(source.row_ids)
    assert {edge.parent_row_id for edge in result.lineage} == set(source.row_ids)
    assert all(edge.parent_fingerprint == source.fingerprint for edge in result.lineage)
    assert result.history[-1].configuration["dropped_columns"] == ["value", "units"]
    pd.testing.assert_frame_equal(original, source.data)
    save_dataset(result, tmp_path / "aggregate")
    restored = load_dataset(tmp_path / "aggregate")
    assert restored.equals(result) and restored.lineage == result.lineage
    assert restored.history == result.history


def test_prepared_identity_is_not_restandardized():
    source = assay(
        pd.DataFrame(
            {
                "id": ["a", "b"],
                "smiles": ["CCO", "OCC"],
                "canonical": ["CCO", "CCO"],
                "value": [1.0, 3.0],
            }
        ),
        prepared=True,
    )
    with patch(
        "atomsci.ddm.utils.curate_data.base_smiles_from_smiles",
        side_effect=AssertionError,
    ):
        result = aggregate_assay_data(
            source, value_col="value", relation_col=None, label_actives=False
        )
    assert result.data.loc[0, "value"] == 2.0
    assert result.history[-1].configuration["standardization"] == "declared_identity"


@pytest.mark.parametrize("relation_col", ["relation", None])
def test_uncensored_means_and_dataframe_compatibility(relation_col):
    frame = pd.DataFrame(
        {
            "id": ["a", "a", "b"],
            "smiles": ["CCO", "CCO", "CCN"],
            "value": [2.0, 4.0, 8.0],
            "relation": ["="] * 3,
        }
    )
    result = aggregate_assay_data(
        assay(frame), value_col="value", relation_col=relation_col, label_actives=False
    )
    np.testing.assert_array_equal(
        result.data["value"], [8.0, 3.0]
    )  # sorted canonical identities
    legacy = aggregate_assay_data(
        frame,
        value_col="value",
        id_col="id",
        smiles_col="smiles",
        relation_col="relation",
        label_actives=False,
    )
    assert isinstance(legacy, pd.DataFrame)
    np.testing.assert_allclose(result.data["value"], legacy["value"])
    assert list(legacy.columns) == [
        "compound_id",
        "base_rdkit_smiles",
        "relation",
        "value",
    ]


def test_censored_parity_and_activity_threshold():
    frame = pd.DataFrame(
        {
            "id": ["a", "a", "a", "b", "b", "c", "c"],
            "smiles": ["CCO"] * 3 + ["CCN"] * 2 + ["CCC"] * 2,
            "value": [2.0, 4.0, 1.0, 4.0, 3.0, 5.0, 7.0],
            "relation": ["=", "=", "<", "<", "<", ">", ">"],
        }
    )
    new = aggregate_assay_data(assay(frame), value_col="value", relation_col="relation")
    legacy = aggregate_assay_data(
        frame,
        value_col="value",
        id_col="id",
        smiles_col="smiles",
        relation_col="relation",
    )
    np.testing.assert_allclose(new.data["value"], legacy["value"], rtol=1e-12)
    assert new.data["relation"].tolist() == legacy["relation"].tolist()
    assert new.data["active"].tolist() == legacy["active"].tolist()
    assert new.history[-1].configuration["resolved_active_thresh"] == 3.0
    assert new.columns.response_cols == ("value", "active")


def test_failed_rows_are_excluded_with_diagnostics_and_strict_mode():
    frame = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f"],
            "smiles": ["CCO", "bad", None, "CCN", "CCC", "CCCC"],
            "value": pd.Series(["2", "3", "4", "bad", "5", "6"], dtype="string"),
            "relation": ["=", "=", "=", "=", "~", "="],
        }
    )
    source = assay(frame)
    result = aggregate_assay_data(
        source, value_col="value", relation_col="relation", label_actives=False
    )
    assert len(result) == 2
    failures = [d for d in result.diagnostics if d.stage == "aggregate_assay_data"]
    assert {d.row_id for d in failures} == set(source.row_ids[1:5])
    assert len(result.lineage) == 2
    assert "" not in result.data[result.columns.molecular_identity_col].tolist()
    with pytest.raises(DatasetError, match="Strict"):
        aggregate_assay_data(
            source, value_col="value", relation_col="relation", strict=True
        )


def test_zero_error_mixed_censoring_requires_explicit_override():
    source = assay(
        pd.DataFrame(
            {
                "id": ["a", "a", "a", "b"],
                "smiles": ["CCO"] * 3 + ["CCN"],
                "value": [2.0, 2.0, 1.0, 3.0],
                "relation": ["=", "=", "<", "="],
            }
        )
    )
    result = aggregate_assay_data(
        source, value_col="value", relation_col="relation", label_actives=False
    )
    assert len(result) == 1 and len(result.diagnostics) == 3
    assert "measurement_error" in result.diagnostics[0].reason
    fixed = aggregate_assay_data(
        source,
        value_col="value",
        relation_col="relation",
        label_actives=False,
        measurement_error=1.0,
    )
    assert len(fixed) == 2 and not fixed.diagnostics
    with pytest.raises(DatasetError, match="positive measurement"):
        aggregate_assay_data(
            source, value_col="value", relation_col="relation", strict=True
        )


def test_metadata_policy_and_unselected_tasks_features():
    frame = pd.DataFrame(
        {
            "id": ["a", "a"],
            "smiles": ["CCO"] * 2,
            "value": [2.0, 4.0],
            "units": ["nM", "nM"],
            "other_target": [5.0, 7.0],
            "feature": [1.0, 1.0],
        }
    )
    source = Dataset(
        frame,
        DatasetColumns(
            id_col="id",
            smiles_col="smiles",
            response_cols=("value", "other_target"),
            feature_cols=("feature",),
        ),
    )
    result = aggregate_assay_data(
        source,
        value_col="value",
        relation_col=None,
        label_actives=False,
        metadata_policy="require_equal",
    )
    assert result.data.loc[0, "units"] == "nM"
    assert "other_target" not in result.data and "feature" not in result.data
    assert not result.columns.feature_cols
    frame.loc[1, "units"] = "uM"
    with pytest.raises(DatasetError, match="Conflicting metadata"):
        aggregate_assay_data(
            assay(frame),
            value_col="value",
            relation_col=None,
            metadata_policy="require_equal",
            label_actives=False,
        )


def test_dates_invalid_configuration_and_empty_output():
    frame = pd.DataFrame(
        {
            "id": ["a", "a"],
            "smiles": ["CCO"] * 2,
            "value": [1.0, 3.0],
            "date": ["2020-01-03", "2020-01-01"],
        }
    )
    result = aggregate_assay_data(
        assay(frame),
        value_col="value",
        relation_col=None,
        date_col="date",
        label_actives=False,
    )
    assert pd.Timestamp(result.data.loc[0, "date"]) == pd.Timestamp(
        "2020-01-01", tz="UTC"
    )
    with pytest.raises(DatasetError, match="missing"):
        aggregate_assay_data(assay(frame), value_col="value", relation_col="missing")
    with pytest.raises(DatasetError, match="positive"):
        aggregate_assay_data(assay(frame), measurement_error=0)
    with pytest.raises(DatasetError, match="distinct"):
        aggregate_assay_data(
            assay(frame), value_col="value", output_value_col="id", relation_col=None
        )
    empty = aggregate_assay_data(
        assay(frame.iloc[:0]), value_col="value", relation_col=None
    )
    assert len(empty) == 0 and empty.columns.response_cols == ("value", "active")


def test_notebook_executes_and_preserves_provenance(tmp_path, monkeypatch):
    """Execute every code cell without requiring optional Jupyter packages."""
    notebook = json.loads(
        (
            ROOT / "atomsci/ddm/examples/tutorials/01_data_curation_dataset.ipynb"
        ).read_text()
    )
    assert notebook["nbformat"] == 4
    monkeypatch.chdir(ROOT)
    import tempfile

    mkdtemp = tempfile.mkdtemp

    def notebook_directory(*args, **kwargs):
        if kwargs.get("prefix") == "ampl-dataset-curation-":
            kwargs["dir"] = tmp_path
        return mkdtemp(*args, **kwargs)

    monkeypatch.setattr(tempfile, "mkdtemp", notebook_directory)
    namespace = {"display": lambda *args: None}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            exec(
                compile("".join(cell["source"]), f"notebook-cell-{index}", "exec"),
                namespace,
            )
    assert len(namespace["raw"]) == 2236
    assert len(namespace["aggregated"].history) == 5
    assert namespace["relations"].history[-1].operation == "standardize_relations"
    assert namespace["relations"].history[-1].configuration["invert"] is True
    assert namespace["restored"].equals(namespace["aggregated"])
    assert (
        namespace["aggregated"].history[-1].configuration["standardization"]
        == "declared_identity"
    )
    run = namespace["run"]
    restored_run = namespace["restored_run"]
    assert run.status == "completed" and restored_run.snapshot_ids == run.snapshot_ids
    assert len(run.snapshots) == 6
    manifest = json.loads((namespace["output_root"] / "manifest.json").read_text())
    for record in manifest["snapshots"]:
        assert (
            namespace["output_root"] / record["artifact_path"] / "manifest.json"
        ).is_file()
    assert restored_run.ancestors("aggregated", namespace["example_row"]) == namespace["trace"]
    assert namespace["report_html"].is_file() and namespace["report_zip"].is_file()


@pytest.mark.parametrize(
    "options",
    [
        {"label_actives": "false"},
        {"strict": 1},
        {"active_thresh": float("inf")},
        {"measurement_error": True},
        {"metadata_policy": "first"},
    ],
)
def test_malformed_aggregation_options_are_fatal(options):
    source = assay(pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]}))
    with pytest.raises(DatasetError):
        aggregate_assay_data(source, value_col="value", relation_col=None, **options)


def test_existing_dataframe_fixture_preserves_legacy_row_counts():
    from atomsci.ddm.utils.curate_data import remove_outlier_replicates

    frame = pd.read_csv(
        ROOT / "atomsci/ddm/test/test_datasets/pGP_MDCK_efflux_ratio_chembl29.csv"
    )
    filtered = remove_outlier_replicates(
        frame,
        response_col="log_efflux_ratio",
        id_col="base_rdkit_smiles",
        max_diff_from_median=0.5,
    )
    result = aggregate_assay_data(
        filtered,
        value_col="log_efflux_ratio",
        label_actives=False,
        id_col="compound_id",
        smiles_col="base_rdkit_smiles",
        relation_col="relation",
    )
    assert len(filtered) == 1093
    assert len(result) == result["base_rdkit_smiles"].nunique() == 803


def test_original_row_id_column_does_not_conflict_with_internal_identity():
    source = Dataset(
        pd.DataFrame(
            {
                "id": ["a", "b"],
                "smiles": ["CCO", "OCC"],
                "row_id": ["CCO", "CCO"],
                "value": [1.0, 3.0],
            }
        ),
        DatasetColumns(
            id_col="id",
            smiles_col="smiles",
            molecular_identity_col="row_id",
            response_cols=("value",),
        ),
    )
    result = aggregate_assay_data(
        source, value_col="value", relation_col=None, label_actives=False
    )
    assert len(result) == 1 and result.data.loc[0, "value"] == 2.0
    assert result.columns.molecular_identity_col == "row_id"


def test_optimization_failures_produce_row_diagnostics(capsys):
    source = assay(pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]}))
    with patch(
        "atomsci.ddm.utils.curate_data.mle_censored_mean",
        side_effect=ValueError("cannot bracket"),
    ):
        result = aggregate_assay_data(
            source, value_col="value", relation_col=None, label_actives=False
        )
        assert len(result) == 0 and result.diagnostics[0].row_id == source.row_ids[0]
        assert "cannot bracket" in result.diagnostics[0].reason
        with pytest.raises(DatasetError, match="cannot bracket"):
            aggregate_assay_data(
                source,
                value_col="value",
                relation_col=None,
                label_actives=False,
                strict=True,
            )

    from scipy.optimize import OptimizeResult

    mixed = assay(
        pd.DataFrame(
            {
                "id": ["a", "a"],
                "smiles": ["CCO", "CCO"],
                "value": [2.0, 1.0],
                "relation": ["=", "<"],
            }
        )
    )
    with patch(
        "atomsci.ddm.utils.curate_data.minimize_scalar",
        return_value=OptimizeResult(success=False, message="fit failed"),
    ):
        result = aggregate_assay_data(
            mixed, value_col="value", relation_col="relation", label_actives=False
        )
        assert len(result) == 0 and len(result.diagnostics) == 2
    assert capsys.readouterr().out == ""


def test_curation_import_does_not_load_model_backends():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from atomsci.ddm.utils.curate_data import aggregate_assay_data
assert not any(name.split('.')[0] in {'tensorflow', 'torch', 'deepchem', 'dgl'} for name in sys.modules)
""",
        ],
        cwd=ROOT,
        check=True,
    )


@pytest.mark.parametrize("source_kind", ["dataframe", "csv"])
@pytest.mark.parametrize("responses", ["value", ["value"]])
def test_load_dataset_named_column_arguments(tmp_path, source_kind, responses):
    frame = pd.DataFrame(
        {
            "id": ["001", "002"],
            "smiles": ["CCO", "CCN"],
            "value": [1.0, 2.0],
            "f": [3.0, 4.0],
            "canonical": ["CCO", "CCN"],
        }
    )
    original = frame.copy(deep=True)
    source = frame
    if source_kind == "csv":
        source = tmp_path / "input.csv"
        frame.to_csv(source, index=False)
    dataset = load_dataset(
        source,
        id_col="id",
        smiles_col="smiles",
        response_cols=responses,
        feature_cols=["f"],
        molecular_identity_col="canonical",
    )
    assert dataset.columns == DatasetColumns(
        id_col="id",
        smiles_col="smiles",
        response_cols=("value",),
        feature_cols=("f",),
        molecular_identity_col="canonical",
    )
    assert dataset.data["id"].tolist() == ["001", "002"]
    pd.testing.assert_frame_equal(frame, original)


def test_loader_unlabeled_data_and_required_roles():
    frame = pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]})
    assert not load_dataset(
        frame, id_col="id", smiles_col="smiles"
    ).columns.response_cols
    with pytest.raises(DatasetError, match="id_col and smiles_col"):
        load_dataset(frame, id_col="id")
    with pytest.raises(DatasetError, match="sequence"):
        load_dataset(frame, id_col="id", smiles_col="smiles", feature_cols="value")


def test_artifact_loader_validates_only_supplied_roles(tmp_path):
    dataset = load_dataset(
        pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]}),
        id_col="id",
        smiles_col="smiles",
        response_cols=["value"],
    )
    path = save_dataset(dataset, tmp_path / "snapshot")
    assert load_dataset(path).equals(dataset)
    assert load_dataset(path, id_col="id").equals(dataset)
    assert load_dataset(path, response_cols="value").equals(dataset)
    with pytest.raises(DatasetError, match="conflict"):
        load_dataset(path, response_cols=[])
    with pytest.raises(DatasetError, match="conflict"):
        load_dataset(path, id_col="other_id")
