"""Reusable curation helpers and Dataset wrappers retain scientific row mappings."""

import json
import subprocess
import sys
from importlib import metadata

import numpy as np
import pandas as pd
import pytest

from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetColumns,
    DatasetError,
    RowLineage,
    derive_rows,
    load_dataset,
    save_dataset,
    source_frame,
)
from atomsci.ddm.pipeline.curation import (
    aggregate_assay_data,
    base_smiles_from_smiles,
    convert_Ki_to_pKi,
    remove_outlier_replicates,
    standardize_relations,
)


def dataset(frame):
    return Dataset(
        frame,
        DatasetColumns(id_col="id", smiles_col="smiles", response_cols=("value",)),
    )


VERSIONED_OPERATIONS = [
    (base_smiles_from_smiles, {}, "dataset_standardization", {"rdkit"}),
    (
        standardize_relations,
        {"rel_col": "relation"},
        "dataset_relation_standardization",
        set(),
    ),
    (convert_Ki_to_pKi, {}, "dataset_ki_to_pki", set()),
    (remove_outlier_replicates, {}, "dataset_outlier_filter", {"scipy"}),
    (
        aggregate_assay_data,
        {"value_col": "value", "relation_col": None, "label_actives": False},
        "aggregate_assay_data",
        {"rdkit", "scipy"},
    ),
]


@pytest.mark.parametrize("package_version", ["1.9.0", "9.8.7.dev1"])
@pytest.mark.parametrize("operation,kwargs,name,libraries", VERSIONED_OPERATIONS)
def test_implementation_package_version_and_roundtrip(
    monkeypatch, tmp_path, package_version, operation, kwargs, name, libraries
):
    installed_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda package: package_version
        if package == "atomsci-ampl" else installed_version(package),
    )
    parent = dataset(pd.DataFrame({
        "id": ["a", "a"], "smiles": ["CCO", "CCO"], "value": [1.0, 3.0],
        "standard_units": ["nM", "nM"], "relation": ["=", "="],
    }))
    result = operation(parent, **kwargs)
    versions = result.history[-1].versions
    assert versions["implementation"] == f"ampl:{name}:{package_version}"
    assert {"pandas", "numpy"} | libraries <= versions.keys()
    assert versions["pandas"] == pd.__version__
    assert versions["numpy"] == np.__version__
    assert parent.history == ()

    path = save_dataset(result, tmp_path / "versioned")
    restored = load_dataset(path)
    assert restored.equals(result)
    assert restored.history == result.history
    assert restored.lineage == result.lineage
    assert restored.diagnostics == result.diagnostics
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["format_version"] == manifest["fingerprint_version"] == 1
    assert set(manifest["versions"]) == {"pandas", "numpy", "pyarrow"}


@pytest.mark.parametrize("operation,kwargs,name,libraries", VERSIONED_OPERATIONS)
def test_implementation_requires_installed_package(monkeypatch, operation, kwargs, name, libraries):
    installed_version = metadata.version

    def unavailable(package):
        if package == "atomsci-ampl":
            raise metadata.PackageNotFoundError(package)
        return installed_version(package)

    monkeypatch.setattr(metadata, "version", unavailable)
    parent = dataset(pd.DataFrame({
        "id": ["a"], "smiles": ["CCO"], "value": [1.0],
        "standard_units": ["nM"], "relation": ["="],
    }))
    with pytest.raises(metadata.PackageNotFoundError, match="atomsci-ampl"):
        operation(parent, **kwargs)
    assert parent.history == ()


def test_source_frame_and_derive_rows_preserve_repeats_order_and_exclusions(tmp_path):
    parent = dataset(
        pd.DataFrame(
            {
                "id": ["a", "a", "b"],
                "smiles": ["CCO", "CCO", "CCN"],
                "value": [1.0, 3.0, 2.0],
            }
        )
    )
    frame = source_frame(parent)
    frame.loc[parent.row_ids[0], "value"] = 9.0
    assert parent.data.loc[0, "value"] == 1.0
    chosen = frame.iloc[[2, 0]]
    result = derive_rows(
        parent, chosen, operation="select_rows", reason="Explicit selection"
    )
    assert result.row_ids == (parent.row_ids[2], parent.row_ids[0])
    assert result.data["value"].tolist() == [2.0, 9.0]
    assert result.diagnostics[0].row_id == parent.row_ids[1]
    assert len(result.lineage) == 2
    assert result.history[-1].configuration["excluded_rows"] == 1
    save_dataset(result, tmp_path / "selected")
    restored = load_dataset(tmp_path / "selected")
    assert restored.equals(result) and restored.lineage == result.lineage
    assert restored.diagnostics == result.diagnostics
    with pytest.raises(DatasetError, match="Strict"):
        derive_rows(parent, chosen, operation="select_rows", strict=True)


def test_derive_rows_rejects_unknown_duplicate_or_incomplete_mappings():
    parent = dataset(pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]}))
    frame = source_frame(parent)
    with pytest.raises(DatasetError, match="unique parent"):
        derive_rows(parent, pd.concat([frame, frame]), operation="bad")
    with pytest.raises(DatasetError, match="unique parent"):
        derive_rows(parent, frame.set_axis(["unknown"]), operation="bad")
    with pytest.raises(DatasetError, match="both"):
        derive_rows(parent, frame, operation="bad", row_ids=["new"])
    with pytest.raises(DatasetError, match="exclusion reason"):
        derive_rows(parent, frame.iloc[:0], operation="bad", reason={})


def test_derive_rows_explicit_aggregate_lineage():
    parent = dataset(
        pd.DataFrame({"id": ["a", "a"], "smiles": ["CCO", "CCO"], "value": [1.0, 3.0]})
    )
    result = derive_rows(
        parent,
        pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [2.0]}),
        operation="mean",
        row_ids=["aggregate"],
        lineage=[
            RowLineage(
                row_id="aggregate",
                parent_row_id=r,
                parent_fingerprint=parent.fingerprint,
            )
            for r in parent.row_ids
        ],
    )
    assert len(result.lineage) == 2 and not result.diagnostics
    assert result.history[-1].configuration["excluded_rows"] == 0


def test_standardization_wrapper_matches_native_and_records_options():
    from atomsci.ddm.utils.struct_utils import base_smiles_from_smiles as native

    parent = dataset(
        pd.DataFrame(
            {
                "id": ["a", "b", "c"],
                "smiles": ["CCO.[Na+]", "OCC", "invalid"],
                "value": [1.0, 2.0, 3.0],
            }
        )
    )
    result = base_smiles_from_smiles(parent, removeCharges=True)
    expected = native(parent.data["smiles"].tolist(), removeCharges=True)
    assert result.data["base_rdkit_smiles"].tolist() == [v for v in expected if v]
    assert result.row_ids == parent.row_ids[:2]
    assert result.data["smiles"].tolist() == parent.data["smiles"].tolist()[:2]
    assert result.columns.molecular_identity_col == "base_rdkit_smiles"
    assert result.history[-1].configuration["removeCharges"] is True
    assert "rdkit" in result.history[-1].versions
    assert result.diagnostics[-1].row_id == parent.row_ids[2]
    with pytest.raises(DatasetError, match="Strict"):
        base_smiles_from_smiles(parent, strict=True)


def test_standardization_invalidates_features_and_rejects_overwrites():
    parent = Dataset(
        pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "f": [1.0], "value": [2.0]}),
        DatasetColumns(
            id_col="id",
            smiles_col="smiles",
            feature_cols=("f",),
            response_cols=("value",),
        ),
    )
    result = base_smiles_from_smiles(parent)
    assert "f" not in result.data and not result.columns.feature_cols
    assert result.history[-1].configuration["dropped_feature_cols"] == ["f"]
    with pytest.raises(DatasetError, match="output_col"):
        base_smiles_from_smiles(parent, output_col="smiles")
    with pytest.raises(DatasetError, match="positive integer"):
        base_smiles_from_smiles(parent, workers=0)


def test_outlier_wrapper_preserves_order_metadata_dtype_and_exclusion_reasons():
    parent = dataset(
        pd.DataFrame(
            {
                "id": ["b", "a", "a", "a", "c"],
                "smiles": ["CCN", "CCO", "CCO", "CCO", "CCC"],
                "value": pd.Series([5.0, 1.0, 1.2, 9.0, np.nan], dtype="Float64"),
                "metadata": ["b", "first", "second", "outlier", "missing"],
            }
        )
    )
    result = remove_outlier_replicates(parent, max_diff_from_median=1.0)
    assert result.row_ids == parent.row_ids[:3]
    pd.testing.assert_frame_equal(
        result.data, parent.data.iloc[:3].reset_index(drop=True)
    )
    assert len(result.diagnostics) == 2
    reasons = {d.row_id: d.reason for d in result.diagnostics}
    assert "deviation" in reasons[parent.row_ids[3]]
    assert "nonfinite" in reasons[parent.row_ids[4]]
    assert (
        len(result.history) == 1
        and result.history[0].operation == "remove_outlier_replicates"
    )
    with pytest.raises(DatasetError, match="Strict"):
        remove_outlier_replicates(parent, strict=True)


def test_outlier_wrapper_matches_legacy_selection_without_printing(capsys):
    from atomsci.ddm.utils.curate_data import remove_outlier_replicates as native

    frame = pd.DataFrame(
        {
            "id": ["a"] * 3 + ["b"],
            "smiles": ["CCO"] * 3 + ["CCN"],
            "value": [1.0, 1.2, 8.0, 4.0],
        }
    )
    legacy = native(frame, response_col="value", id_col="id", emit_messages=False)
    result = remove_outlier_replicates(dataset(frame))
    assert sorted(result.data["value"]) == sorted(legacy["value"])
    assert capsys.readouterr().out == ""


def test_aggregation_wrapper_uses_one_derivation_and_all_contributors():
    parent = base_smiles_from_smiles(
        dataset(
            pd.DataFrame(
                {"id": ["b", "a"], "smiles": ["OCC", "CCO"], "value": [1.0, 3.0]}
            )
        )
    )
    result = aggregate_assay_data(
        parent, value_col="value", relation_col=None, label_actives=False
    )
    assert len(result.history) == len(parent.history) + 1
    assert result.data.loc[0, "value"] == 2.0
    assert {edge.parent_row_id for edge in result.lineage} == set(parent.row_ids)
    assert all(edge.parent_fingerprint == parent.fingerprint for edge in result.lineage)
    assert not result.diagnostics


def test_empty_and_ambiguous_outlier_inputs():
    parent = dataset(
        pd.DataFrame(
            {
                "id": pd.Series(dtype=str),
                "smiles": pd.Series(dtype=str),
                "value": pd.Series(dtype=float),
            }
        )
    )
    assert len(remove_outlier_replicates(parent)) == 0
    assert len(base_smiles_from_smiles(parent)) == 0
    ambiguous = Dataset(
        pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0], "other": [2.0]}),
        DatasetColumns(
            id_col="id", smiles_col="smiles", response_cols=("value", "other")
        ),
    )
    with pytest.raises(DatasetError, match="exactly one task"):
        remove_outlier_replicates(ambiguous)


def test_importing_wrappers_keeps_model_and_chemistry_dependencies_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from atomsci.ddm.pipeline.curation import base_smiles_from_smiles
assert not any(name.split('.')[0] in {'deepchem','tensorflow','torch','dgl','rdkit'} for name in sys.modules)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("invert", [False, True])
def test_relation_wrapper_normalizes_and_preserves_source_operators(invert, tmp_path):
    from atomsci.ddm.pipeline.curation import standardize_relations

    operators = ["'='", "'>='", "'<='", "~", None, ">R", "<R", "unknown", 42, ""]
    frame = pd.DataFrame(
        {
            "id": [str(i) for i in range(len(operators))],
            "smiles": ["CCO"] * len(operators),
            "value": [1.0] * len(operators),
            "standard_relation": operators,
        }
    )
    parent = dataset(frame)
    result = standardize_relations(
        parent, db="ChEMBL", output_rel_col="fixed", invert=invert
    )
    expected = ["=", ">", "<", "=", "=", ">", "<"]
    if invert:
        expected = [dict(zip(["<", ">", "="], [">", "<", "="]))[op] for op in expected]
    assert result.data["fixed"].tolist() == expected
    assert result.row_ids == parent.row_ids[:7]
    assert len(result.diagnostics) == 3
    assert result.data["standard_relation"].iloc[:4].tolist() == operators[:4]
    assert pd.isna(result.data.loc[4, "standard_relation"])
    pd.testing.assert_frame_equal(parent.data, frame)
    assert result.history[-1].configuration["invert"] is invert
    assert len(result.lineage) == 7
    save_dataset(result, tmp_path / "relations")
    restored = load_dataset(tmp_path / "relations")
    assert restored.equals(result) and restored.diagnostics == result.diagnostics
    assert restored.history == result.history


def test_relation_wrapper_matches_native_and_validates_configuration():
    from atomsci.ddm.pipeline.curation import standardize_relations
    from atomsci.ddm.utils.curate_data import standardize_relations as native

    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "smiles": ["CCO", "CCN"],
            "value": [1.0, 2.0],
            "operator": ["<=", ">"],
        }
    )
    parent = dataset(frame)
    result = standardize_relations(parent, rel_col="operator", invert=True)
    reference = native(frame.copy(), rel_col="operator", invert=True)
    pd.testing.assert_frame_equal(result.data, reference)
    assert parent.data["operator"].tolist() == ["<=", ">"]
    with pytest.raises(DatasetError, match="Provide rel_col"):
        standardize_relations(parent)
    with pytest.raises(DatasetError, match="db must"):
        standardize_relations(parent, db="unknown")
    with pytest.raises(DatasetError, match="overwrite"):
        standardize_relations(parent, rel_col="operator", output_rel_col="value")
    invalid = dataset(frame.assign(operator=["bad", ">"]))
    with pytest.raises(DatasetError, match="Strict"):
        standardize_relations(invalid, rel_col="operator", strict=True)
    empty = standardize_relations(dataset(frame.iloc[:0]), rel_col="operator")
    assert len(empty) == 0

    categorical = dataset(frame.assign(operator=pd.Categorical(["<=", None])))
    normalized = standardize_relations(
        categorical, rel_col="operator", output_rel_col="fixed"
    )
    assert normalized.data["fixed"].tolist() == ["<", "="]
    assert isinstance(normalized.data["operator"].dtype, pd.CategoricalDtype)
    assert pd.isna(normalized.data.loc[1, "operator"])


def test_column_role_names_match_parameter_parser():
    roles = DatasetColumns(id_col="id", smiles_col="smiles", response_cols=("value",))
    expected = {
        "id_col",
        "smiles_col",
        "response_cols",
        "feature_cols",
        "molecular_identity_col",
    }
    assert set(roles.dict()) == expected
    assert set(DatasetColumns.schema()["properties"]) == expected
    assert not hasattr(roles, "compound_id")
    assert not hasattr(roles, "task_columns")


def test_ki_conversion_records_lineage_roles_diagnostics_and_roundtrip(tmp_path):
    frame = pd.DataFrame({
        "id": ["a"] * 8,
        "smiles": ["CCO"] * 8,
        "value": [100.0, 1.0, 0.0, -1.0, np.nan, np.inf, "bad", 1.0],
        "standard_units": ["nM", "µM", "nM", "nM", "nM", "nM", "nM", "M"],
        "relation": [">", "<"] * 4,
        "other": [2.0] * 8,
        "feature": [3.0] * 8,
    })
    parent = Dataset(frame, DatasetColumns(
        id_col="id", smiles_col="smiles", response_cols=("value", "other"),
        feature_cols=("feature",),
    ))
    result = convert_Ki_to_pKi(parent, value_col="value")
    np.testing.assert_allclose(result.data["pKi"], [7.0, 6.0])
    assert result.row_ids == parent.row_ids[:2]
    assert result.columns.response_cols == ("pKi", "other")
    assert result.columns.feature_cols == ("feature",)
    assert result.data["relation"].tolist() == [">", "<"]
    pd.testing.assert_frame_equal(result.data.drop(columns="pKi"), frame.iloc[:2])
    pd.testing.assert_frame_equal(parent.data, frame)
    assert len(result.lineage) == 2 and len(result.diagnostics) == 6
    assert {d.row_id for d in result.diagnostics} == set(parent.row_ids[2:])
    assert len(result.history) == 1
    assert result.history[0].operation == "convert_Ki_to_pKi"
    assert result.history[0].configuration["unit_factors_to_molar"] == {"nM": 1e-9, "µM": 1e-6}
    save_dataset(result, tmp_path / "pki")
    restored = load_dataset(tmp_path / "pki")
    assert restored.equals(result) and restored.history == result.history
    assert restored.lineage == result.lineage and restored.diagnostics == result.diagnostics
    with pytest.raises(DatasetError, match="Strict"):
        convert_Ki_to_pKi(parent, value_col="value", strict=True)
    with pytest.raises(DatasetError, match="exactly one task"):
        convert_Ki_to_pKi(parent)


def test_ki_conversion_custom_units_empty_inputs_and_validation():
    parent = dataset(pd.DataFrame({
        "id": ["a"], "smiles": ["CCO"], "value": [1e-8], "standard_units": ["M"],
    }))
    result = convert_Ki_to_pKi(
        parent, output_value_col="value", unit_factors_to_molar={"M": 1.0},
    )
    assert result.data.loc[0, "value"] == 8.0
    assert result.columns == parent.columns
    assert len(convert_Ki_to_pKi(dataset(parent.data.iloc[:0]))) == 0
    for mapping in ({}, {"M": 0.0}, {"M": np.inf}, {"M": True}, {"M": "bad"}):
        with pytest.raises(DatasetError, match="[Uu]nit"):
            convert_Ki_to_pKi(parent, unit_factors_to_molar=mapping)
    with pytest.raises(DatasetError, match="missing"):
        convert_Ki_to_pKi(parent, unit_col="missing")
    with pytest.raises(DatasetError, match="identity"):
        convert_Ki_to_pKi(parent, output_value_col="smiles")
    with pytest.raises(DatasetError, match="distinct"):
        convert_Ki_to_pKi(parent, output_value_col="standard_units")
    with pytest.raises(DatasetError, match="boolean"):
        convert_Ki_to_pKi(parent, strict="yes")
    numerical = dataset(parent.data.assign(value=1e-320, standard_units="nM"))
    failed = convert_Ki_to_pKi(numerical)
    assert len(failed) == 0 and "Numerical" in failed.diagnostics[0].reason


def test_version1_artifact_roles_and_fingerprint_survive_public_renaming(tmp_path):
    frame = pd.DataFrame(
        {"id": ["a", "b"], "smiles": ["CCO", "CCN"], "value": [1.0, 2.0]}
    )
    parent = dataset(frame)
    # Fixed reference for the version-1 table/role encoding before the public rename.
    assert (
        parent.fingerprint
        == "97e2f2da8ce5e082f7695cdb188f05a689becf2a9f9ca0bbd45a79acdb124e6d"
    )
    path = save_dataset(parent, tmp_path / "version1")
    import json

    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["format_version"] == 1
    assert manifest["dataset"]["columns"] == {
        "compound_id": "id",
        "smiles": "smiles",
        "feature_columns": [],
        "task_columns": ["value"],
        "molecular_identity": None,
    }
    restored = load_dataset(path)
    assert restored.columns == parent.columns
    assert restored.equals(parent) and restored.row_ids == parent.row_ids


def test_version1_artifact_rejects_ambiguous_role_names(tmp_path):
    from atomsci.ddm.pipeline.model_datasets import DatasetArtifactError
    import json

    parent = dataset(pd.DataFrame({"id": ["a"], "smiles": ["CCO"], "value": [1.0]}))
    path = save_dataset(parent, tmp_path / "ambiguous")
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["dataset"]["columns"]["id_col"] = "id"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(DatasetArtifactError, match="Ambiguous artifact column roles"):
        load_dataset(path)
