"""Dataset snapshots, row-aligned results, and versioned AMPL data artifacts.

The snapshot API is independently usable without DeepChem or pipeline objects.
Legacy dataset classes, factories, datastore recovery, and embedding orchestration
have been removed. Their callers must migrate to these explicit contracts.
Curation algorithms and split strategies remain separate operations: this module
carries their inputs, results, diagnostics, and provenance.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import shutil
import tempfile
import uuid
from datetime import datetime, timedelta
from importlib import metadata
from os import PathLike
from pathlib import Path
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeAlias,
    TypeVar,
    Union,
)

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, root_validator

PathInput: TypeAlias = Union[str, PathLike[str]]
log = logging.getLogger(__name__)


class DatasetError(ValueError):
    """Invalid dataset content, configuration, or row alignment."""


class UnsupportedDatasetError(DatasetError):
    """A retired data source or unsupported representation was requested."""


class DatasetArtifactError(DatasetError):
    """An artifact is incomplete, corrupt, incompatible, or cannot be saved."""


class _Contract(BaseModel):
    class Config:
        extra = "forbid"
        allow_mutation = False


class DatasetColumns(_Contract):
    """Column roles named consistently with parameter_parser configuration.

    These are column names, not identifier or SMILES values. Serialization uses
    an explicit version-1 translation so existing artifacts and hashes stay valid.
    """

    id_col: str
    smiles_col: str
    feature_cols: Tuple[str, ...] = ()
    response_cols: Tuple[str, ...] = ()
    molecular_identity_col: Optional[str] = None

    @root_validator
    def distinct_roles(
        cls: Type[DatasetColumns], values: Dict[str, Any]
    ) -> Dict[str, Any]:
        columns = [values.get("id_col"), values.get("smiles_col")]
        columns += list(values.get("feature_cols", ()))
        columns += list(values.get("response_cols", ()))
        if values.get("molecular_identity_col") is not None:
            columns.append(values["molecular_identity_col"])
        if any(not column for column in columns) or len(set(columns)) != len(columns):
            raise ValueError("Column roles must have distinct, nonempty names")
        return values


def _version1_columns(columns: DatasetColumns) -> Dict[str, Any]:
    """Keep the historical role keys at the version-1 artifact/hash boundary."""
    return {
        "compound_id": columns.id_col,
        "smiles": columns.smiles_col,
        "feature_columns": columns.feature_cols,
        "task_columns": columns.response_cols,
        "molecular_identity": columns.molecular_identity_col,
    }


class RowDiagnostic(_Contract):
    """A failure/exclusion containing identifier values, not column-role names."""

    row_id: str = Field(..., min_length=1)
    stage: str = Field(..., min_length=1)
    reason: str = Field(..., min_length=1)
    compound_id: Optional[str] = None
    smiles: Optional[str] = None


class RowLineage(_Contract):
    """One edge from a derived row to a contributing row in a parent snapshot."""

    row_id: str = Field(..., min_length=1)
    parent_fingerprint: str = Field(..., min_length=1)
    parent_row_id: str = Field(..., min_length=1)


class Derivation(_Contract):
    """Curation provenance; intentionally excluded from content equality."""

    parent_fingerprint: str = Field(..., min_length=1)
    operation: str = Field(..., min_length=1)
    configuration: Dict[str, Any] = Field(default_factory=dict)
    versions: Dict[str, str] = Field(default_factory=dict)


def _implementation_identifier(name: str) -> str:
    """Identify a built-in operation by the installed AMPL package release.

    Resolve metadata when the operation runs, without importing legacy model
    utilities or configuring logging. Missing installation metadata is fatal;
    a guessed version would misrepresent the operation's provenance.
    """
    return f"ampl:{name}:{metadata.version('atomsci-ampl')}"


ColumnsInput: TypeAlias = Union[DatasetColumns, Mapping[str, Any]]
DiagnosticInput: TypeAlias = Union[RowDiagnostic, Mapping[str, Any]]
LineageInput: TypeAlias = Union[RowLineage, Mapping[str, Any]]
DerivationInput: TypeAlias = Union[Derivation, Mapping[str, Any]]
RecordT = TypeVar("RecordT", bound=_Contract)


def _json_copy(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Require portable JSON metadata, including finite numbers."""
    try:
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise DatasetError(
            "Metadata must contain JSON-compatible, finite values"
        ) from exc


def _scalar(value: Any) -> List[Any]:
    """Version-1 canonical scalar encoding, independent of file serialization."""
    if value is None or value is pd.NA or value is pd.NaT:
        return ["missing"]
    if isinstance(value, (bool, np.bool_)):
        return ["bool", bool(value)]
    if isinstance(value, (int, np.integer)):
        return ["int", str(value)]
    if isinstance(value, (float, np.floating)):
        if isinstance(value, np.floating) and value.dtype.itemsize > 8:
            raise UnsupportedDatasetError(
                "Floating-point values wider than 64 bits are unsupported"
            )
        return ["missing"] if math.isnan(value) else ["float", float(value).hex()]
    if isinstance(value, str):
        return ["str", value]
    if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
        stamp = pd.Timestamp(value)
        return (
            ["missing"]
            if pd.isna(stamp)
            else [
                "datetime",
                str(stamp.value),
                str(stamp.tz) if stamp.tz is not None else None,
            ]
        )
    if isinstance(value, (pd.Timedelta, timedelta, np.timedelta64)):
        delta = pd.Timedelta(value)
        return ["missing"] if pd.isna(delta) else ["timedelta", str(delta.value)]
    raise UnsupportedDatasetError(
        f"Unsupported table value type: {type(value).__name__}"
    )


def _decode_scalar(value: Sequence[Any]) -> Any:
    kind, *payload = value
    if kind == "missing":
        return None
    if kind == "int":
        return int(payload[0])
    if kind == "float":
        return float.fromhex(payload[0])
    if kind == "datetime":
        stamp = pd.Timestamp(int(payload[0]))
        return stamp.tz_localize("UTC").tz_convert(payload[1]) if payload[1] else stamp
    if kind == "timedelta":
        return pd.Timedelta(int(payload[0]))
    if kind in ("str", "bool"):
        return payload[0]
    raise DatasetArtifactError(f"Unknown scalar encoding: {kind}")


def _table_schema(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    if not frame.columns.is_unique or any(
        not isinstance(c, str) for c in frame.columns
    ):
        raise DatasetError("Tables require unique string column names")
    schema = []
    for name, dtype in frame.dtypes.items():
        spec = {"name": name, "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype):
            spec.update(
                categories=[_scalar(v) for v in dtype.categories],
                ordered=dtype.ordered,
                category_dtype=str(dtype.categories.dtype),
            )
        elif isinstance(dtype, pd.StringDtype):
            spec["storage"] = dtype.storage
        elif getattr(dtype, "kind", None) not in tuple("biufOMm"):
            raise UnsupportedDatasetError(f"Unsupported dtype for {name!r}: {dtype}")
        elif dtype == "object":
            kinds = {_scalar(v)[0] for v in frame[name]}
            if kinds - {"str", "missing"}:
                spec["object_encoding"] = "scalar-v1"
        schema.append(spec)
    return schema


def _table_fingerprint(
    frame: pd.DataFrame,
    roles: Optional[Mapping[str, Any]] = None,
) -> str:
    digest = hashlib.sha256()

    def update(value: Any) -> None:
        digest.update(
            json.dumps(
                value, ensure_ascii=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        )
        digest.update(b"\n")

    update(
        {
            "fingerprint_version": 1,
            "schema": _table_schema(frame),
            "roles": roles,
            "row_count": len(frame),
        }
    )
    for row in frame.itertuples(index=False, name=None):
        update([_scalar(value) for value in row])
    return digest.hexdigest()


class Dataset:
    """Source snapshot with explicit roles and independent internal row identity.

    Constructors copy data and never write files or perform chemistry. DataFrame
    indexes are not row identity and are excluded from equality. Missing values
    have one logical representation within each dtype. Accessors return copies.
    Standardization and aggregation are future operations producing new snapshots.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        columns: ColumnsInput,
        *,
        row_ids: Optional[Sequence[str]] = None,
        provenance: Optional[Mapping[str, Any]] = None,
        history: Sequence[DerivationInput] = (),
        lineage: Sequence[LineageInput] = (),
        diagnostics: Sequence[DiagnosticInput] = (),
        strict: bool = False,
    ) -> None:
        # Validate and copy the source snapshot before inspecting column roles.
        if not isinstance(data, pd.DataFrame):
            raise DatasetError("Dataset data must be a pandas DataFrame")
        self._data = data.copy(deep=True).reset_index(drop=True)
        self._columns = DatasetColumns.parse_obj(columns)
        _table_schema(self._data)

        # Require every declared column while preserving unassigned metadata.
        required = [self._columns.id_col, self._columns.smiles_col]
        required += list(self._columns.feature_cols) + list(self._columns.response_cols)
        if self._columns.molecular_identity_col:
            required.append(self._columns.molecular_identity_col)
        missing = [c for c in required if c not in self._data]
        if missing:
            raise DatasetError(f"Declared columns are missing: {missing}")

        # Internal row identity distinguishes repeated measurements from compound IDs.
        self._row_ids = (
            tuple(row_ids)
            if row_ids is not None
            else tuple(str(uuid.uuid4()) for _ in range(len(self._data)))
        )
        if (
            len(self._row_ids) != len(self._data)
            or any(not isinstance(r, str) or not r for r in self._row_ids)
            or len(set(self._row_ids)) != len(self._row_ids)
        ):
            raise DatasetError(
                "Internal row IDs must be unique nonempty strings, one per source row"
            )

        # Validate supplied provenance, operation history, and contributor records.
        self._provenance = _json_copy(provenance or {})
        self._history = tuple(Derivation.parse_obj(h) for h in history)
        for entry in self._history:
            _json_copy(entry.dict())
        self._lineage = tuple(RowLineage.parse_obj(edge) for edge in lineage)
        source_rows = set(self._row_ids)
        if any(edge.row_id not in source_rows for edge in self._lineage):
            raise DatasetError("Lineage output rows must belong to the dataset")
        self._diagnostics = tuple(RowDiagnostic.parse_obj(d) for d in diagnostics)

        # Record row-level input problems without dropping source rows.
        found = []
        associations = {}
        ids = self._data[self._columns.id_col]
        smiles_values = self._data[self._columns.smiles_col]
        for row_id, compound_id, smiles in zip(self._row_ids, ids, smiles_values):
            identity = _scalar(compound_id)
            invalid_id = identity == ["missing"] or (
                isinstance(compound_id, str) and not compound_id.strip()
            )
            invalid_smiles = not isinstance(smiles, str) or not smiles.strip()
            if invalid_id or invalid_smiles:
                found.append(
                    RowDiagnostic(
                        row_id=row_id,
                        stage="load",
                        reason=(
                            "Missing compound ID"
                            if invalid_id
                            else "Missing or non-string SMILES"
                        ),
                        compound_id=None if invalid_id else str(compound_id),
                        smiles=smiles if isinstance(smiles, str) else None,
                    )
                )
            if not invalid_id and not invalid_smiles:
                associations.setdefault(tuple(identity), {}).setdefault(
                    smiles, []
                ).append(row_id)

        # Conflicting compound mappings remain fatal, even in continuation mode.
        conflicts = {
            str(key): value for key, value in associations.items() if len(value) > 1
        }
        if conflicts:
            raise DatasetError(
                f"Compound IDs map to conflicting supplied SMILES (row IDs): {conflicts}"
            )

        # Accumulate diagnostics and enforce the explicitly requested strict policy.
        existing = {d.json() for d in self._diagnostics}
        self._diagnostics += tuple(d for d in found if d.json() not in existing)
        if strict and self._diagnostics:
            raise DatasetError(
                f"Strict dataset validation failed: {[d.dict() for d in self._diagnostics]}"
            )
        if found:
            log.warning("Dataset load produced %d row diagnostics", len(found))

        # Preserve the version-1 content hash independently of public field names.
        self._fingerprint = _table_fingerprint(
            self._data, _version1_columns(self._columns)
        )

    @property
    def data(self) -> pd.DataFrame:
        return self._data.copy(deep=True)

    @property
    def columns(self) -> DatasetColumns:
        return self._columns

    @property
    def row_ids(self) -> Tuple[str, ...]:
        return self._row_ids

    @property
    def fingerprint(self) -> str:
        return self._fingerprint

    @property
    def provenance(self) -> Dict[str, Any]:
        return copy.deepcopy(self._provenance)

    @property
    def history(self) -> Tuple[Derivation, ...]:
        return copy.deepcopy(self._history)

    @property
    def lineage(self) -> Tuple[RowLineage, ...]:
        return self._lineage

    @property
    def diagnostics(self) -> Tuple[RowDiagnostic, ...]:
        return self._diagnostics

    def __len__(self) -> int:
        return len(self._data)

    def equals(self, other: object) -> bool:
        """Compare logical content, dtype/schema and roles, excluding provenance/IDs."""
        if not isinstance(other, Dataset) or self.fingerprint != other.fingerprint:
            return False
        return (
            self.columns == other.columns
            and _table_schema(self._data) == _table_schema(other._data)
            and all(
                [_scalar(v) for v in a] == [_scalar(v) for v in b]
                for a, b in zip(
                    self._data.itertuples(index=False, name=None),
                    other._data.itertuples(index=False, name=None),
                )
            )
        )

    def derive(
        self,
        data: pd.DataFrame,
        *,
        operation: str,
        columns: Optional[ColumnsInput] = None,
        row_ids: Sequence[str],
        lineage: Sequence[LineageInput],
        configuration: Optional[Mapping[str, Any]] = None,
        versions: Optional[Mapping[str, str]] = None,
        diagnostics: Sequence[DiagnosticInput] = (),
        strict: bool = False,
    ) -> Dataset:
        """Construct a curated snapshot without implementing a curation algorithm.

        Callers supply row mapping explicitly: surviving rows retain IDs; merged
        rows receive new IDs linked to every contributor. Metadata/task conflict
        resolution remains the responsibility of the explicit curation operation.
        """
        # Validate contributors against this parent and require coverage of output rows.
        edges = tuple(RowLineage.parse_obj(edge) for edge in lineage)
        for edge in edges:
            if (
                edge.parent_fingerprint != self.fingerprint
                or edge.parent_row_id not in self.row_ids
            ):
                raise DatasetError(
                    "Derivation lineage must reference rows in this parent snapshot"
                )
        if set(row_ids) != {edge.row_id for edge in edges}:
            raise DatasetError("Every derived row must have explicit parent lineage")
        for row_id in row_ids:
            parents = {e.parent_row_id for e in edges if e.row_id == row_id}
            if row_id in self.row_ids and parents != {row_id}:
                raise DatasetError(
                    "Merged rows require new row IDs; surviving IDs reference themselves"
                )

        # Build a fresh snapshot and retain the parent operation history/diagnostics.
        entry = Derivation(
            parent_fingerprint=self.fingerprint,
            operation=operation,
            configuration=configuration or {},
            versions=versions or {},
        )
        return Dataset(
            data,
            columns or self.columns,
            row_ids=row_ids,
            provenance=self.provenance,
            history=self.history + (entry,),
            lineage=edges,
            diagnostics=self.diagnostics + tuple(diagnostics),
            strict=strict,
        )


def source_frame(dataset: Dataset) -> pd.DataFrame:
    """Return a source copy indexed by internal row IDs for explicit curation.

    The index is unnamed to avoid collisions with original columns. Selecting or
    reordering this frame retains measurement identity, including repeated IDs.
    """
    if not isinstance(dataset, Dataset):
        raise DatasetError("source_frame requires a Dataset")
    frame = dataset.data
    frame.index = pd.Index(dataset.row_ids)
    return frame


def derive_rows(
    parent: Dataset,
    frame: pd.DataFrame,
    *,
    operation: str,
    configuration: Optional[Mapping[str, Any]] = None,
    reason: Union[str, Mapping[str, str]] = "Row excluded by operation",
    columns: Optional[ColumnsInput] = None,
    versions: Optional[Mapping[str, str]] = None,
    diagnostics: Sequence[DiagnosticInput] = (),
    strict: bool = False,
    row_ids: Optional[Sequence[str]] = None,
    lineage: Optional[Sequence[LineageInput]] = None,
) -> Dataset:
    """Derive a snapshot with explicit row mappings and exclusion diagnostics.

    Normally frame comes from source_frame: its unique index must contain only
    parent row IDs. Surviving rows receive identity lineage; missing rows receive
    diagnostics, using a common reason or a complete per-row reason mapping.
    Reordered rows retain their IDs. This helper does not infer pandas provenance.

    For aggregation, supply both new row_ids and explicit contributor lineage.
    Frame's index is then ignored. The version-1 Dataset.derive contract validates
    those mappings. Source rows unused by any output receive diagnostics unless
    already diagnosed by this operation. Earlier diagnostics/history are inherited.
    """
    # Validate helper inputs and distinguish surviving rows from explicit aggregates.
    if not isinstance(parent, Dataset) or not isinstance(frame, pd.DataFrame):
        raise DatasetError("derive_rows requires a parent Dataset and result DataFrame")
    if (row_ids is None) != (lineage is None):
        raise DatasetError(
            "Supply both row_ids and lineage for explicit contributor mappings"
        )

    # Build or validate the caller-supplied row mapping before diagnosing exclusions.
    parent_rows = set(parent.row_ids)
    if row_ids is None:
        row_ids = tuple(frame.index)
        if not frame.index.is_unique or not set(row_ids).issubset(parent_rows):
            raise DatasetError(
                "Result index must contain unique parent row IDs; use source_frame"
            )
        edges = tuple(
            RowLineage(row_id=r, parent_row_id=r, parent_fingerprint=parent.fingerprint)
            for r in row_ids
        )
    else:
        row_ids = tuple(row_ids)
        edges = tuple(RowLineage.parse_obj(edge) for edge in lineage)

    # Unused source rows need diagnostics; successful rows need only lineage.
    contributing = {edge.parent_row_id for edge in edges}
    excluded = parent_rows - contributing
    records = tuple(RowDiagnostic.parse_obj(d) for d in diagnostics)
    if any(d.row_id not in parent_rows for d in records):
        raise DatasetError("New diagnostics must reference parent rows")
    diagnosed = {d.row_id for d in records}
    parent_frame = source_frame(parent)
    for row_id in parent.row_ids:
        if row_id not in excluded or row_id in diagnosed:
            continue
        if isinstance(reason, str):
            row_reason = reason
        else:
            if row_id not in reason:
                raise DatasetError(f"Missing exclusion reason for row {row_id}")
            row_reason = reason[row_id]
        row = parent_frame.loc[row_id]
        compound_id, smiles = row[parent.columns.id_col], row[parent.columns.smiles_col]
        records += (
            RowDiagnostic(
                row_id=row_id,
                stage=operation,
                reason=row_reason,
                compound_id=None if pd.isna(compound_id) else str(compound_id),
                smiles=smiles if isinstance(smiles, str) else None,
            ),
        )

    # Record coverage and versions, then delegate final snapshot validation to derive.
    settings = dict(configuration or {})
    settings.update(
        source_rows=len(parent), output_rows=len(frame), excluded_rows=len(excluded)
    )
    dependency_versions = {"pandas": pd.__version__, "numpy": np.__version__}
    dependency_versions.update(versions or {})
    return parent.derive(
        frame.reset_index(drop=True),
        operation=operation,
        columns=columns or parent.columns,
        row_ids=row_ids,
        lineage=edges,
        configuration=settings,
        versions=dependency_versions,
        diagnostics=records,
        strict=strict,
    )


class _DatasetResult:
    """A result owns a source snapshot; it never joins rows by compound ID."""

    def __init__(
        self,
        dataset: Dataset,
        configuration: Optional[Mapping[str, Any]] = None,
        diagnostics: Sequence[DiagnosticInput] = (),
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise DatasetError("Results require an explicit source Dataset")
        self._dataset = dataset
        self._configuration = _json_copy(configuration or {})
        self._diagnostics = tuple(RowDiagnostic.parse_obj(d) for d in diagnostics)
        source_rows = set(dataset.row_ids)
        if any(d.row_id not in source_rows for d in self._diagnostics):
            raise DatasetError("Result diagnostics must reference source rows")

    @property
    def dataset(self) -> Dataset:
        return self._dataset

    @property
    def configuration(self) -> Dict[str, Any]:
        return copy.deepcopy(self._configuration)

    @property
    def diagnostics(self) -> Tuple[RowDiagnostic, ...]:
        return self._diagnostics


class SplitResult(_DatasetResult):
    """Explicit row assignments, optionally repeated across cross-validation folds.

    Required columns are row_id and partition; optional fold distinguishes complete
    assignments per fold. Each row appears exactly once per fold. Partition names
    are supplied by the splitter. Compound/molecular grouping is not imposed here.
    """

    def __init__(
        self,
        dataset: Dataset,
        assignments: pd.DataFrame,
        *,
        configuration: Optional[Mapping[str, Any]] = None,
        diagnostics: Sequence[DiagnosticInput] = (),
    ) -> None:
        super().__init__(dataset, configuration, diagnostics)
        if not isinstance(assignments, pd.DataFrame):
            raise DatasetError("Split assignments must be a DataFrame")
        self._assignments = assignments.copy(deep=True).reset_index(drop=True)
        _table_schema(self._assignments)
        if set(self._assignments.columns) not in (
            {"row_id", "partition"},
            {"row_id", "partition", "fold"},
        ):
            raise DatasetError(
                "Assignments require row_id, partition, and optional fold columns"
            )
        if self._assignments.isna().any().any():
            raise DatasetError("Split assignments cannot contain missing values")
        if any(not isinstance(v, str) or not v for v in self._assignments["partition"]):
            raise DatasetError("Split partitions must be nonempty strings")
        if "fold" in self._assignments and len(self._assignments):
            groups = [
                g
                for _, g in self._assignments.groupby("fold", sort=False, observed=True)
            ]
        else:
            groups = [self._assignments]
        for group in groups:
            ids = group["row_id"].tolist()
            if len(ids) != len(set(ids)) or set(ids) != set(dataset.row_ids):
                raise DatasetError(
                    "Each split/fold must cover every source row exactly once"
                )

    @property
    def assignments(self) -> pd.DataFrame:
        return self._assignments.copy(deep=True)


class FeaturizedResult(_DatasetResult):
    """Numeric raw feature table indexed by internal source row IDs.

    Failed rows may be absent only when accompanied by row diagnostics. Features
    carry no labels or fitted transforms. Source metadata remains in the Dataset.
    The ordered schema and configuration identify how features were produced.
    """

    def __init__(
        self,
        dataset: Dataset,
        features: pd.DataFrame,
        *,
        configuration: Optional[Mapping[str, Any]] = None,
        diagnostics: Sequence[DiagnosticInput] = (),
    ) -> None:
        super().__init__(dataset, configuration, diagnostics)
        if not isinstance(features, pd.DataFrame):
            raise DatasetError("Features must be a DataFrame indexed by row_id")
        self._features = features.copy(deep=True)
        ids = self._features.index.tolist()
        if len(ids) != len(set(ids)) or not set(ids).issubset(dataset.row_ids):
            raise DatasetError(
                "Feature row IDs must be unique and belong to the source dataset"
            )
        if self._features.shape[1] == 0:
            raise DatasetError("An ordered, nonempty feature schema is required")
        _table_schema(self._features)
        reserved = {dataset.columns.id_col, dataset.columns.smiles_col}
        reserved.update(dataset.columns.response_cols)
        if dataset.columns.molecular_identity_col:
            reserved.add(dataset.columns.molecular_identity_col)
        if reserved.intersection(self._features.columns):
            raise DatasetError(
                "Feature columns cannot use source ID, SMILES, identity, or task column names"
            )
        if any(
            not pd.api.types.is_numeric_dtype(dtype) for dtype in self._features.dtypes
        ):
            raise DatasetError("Feature columns must be numeric")
        if not np.isfinite(self._features.to_numpy(dtype=float, na_value=np.nan)).all():
            raise DatasetError(
                "Feature rows must contain finite values; diagnose failed rows separately"
            )
        failed = {d.row_id for d in self._diagnostics}
        if not (set(dataset.row_ids) - set(ids)).issubset(failed):
            raise DatasetError(
                "Every source row missing features requires a result diagnostic"
            )
        if not failed.issubset(dataset.row_ids):
            raise DatasetError("Feature diagnostics must reference source rows")
        # Normalize ordering by source identity; never rely on compound-ID joins.
        available = set(ids)
        ordered = [r for r in dataset.row_ids if r in available]
        self._features = self._features.loc[ordered]
        self._features.index.name = "row_id"

    @property
    def features(self) -> pd.DataFrame:
        return self._features.copy(deep=True)

    @property
    def feature_schema(self) -> Tuple[str, ...]:
        return tuple(self._features.columns)


Artifact: TypeAlias = Union[Dataset, SplitResult, FeaturizedResult]


class _SnapshotMetadata(_Contract):
    columns: DatasetColumns
    fingerprint: str
    provenance: Dict[str, Any] = Field(default_factory=dict)
    history: Tuple[Derivation, ...] = ()

    @root_validator(pre=True)
    def translate_version1_columns(
        cls: Type[_SnapshotMetadata],
        values: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Translate archived names only when entering the artifact boundary."""
        columns = values.get("columns")
        if not isinstance(columns, Mapping):
            return values

        translated = dict(columns)
        renames = {
            "compound_id": "id_col",
            "smiles": "smiles_col",
            "task_columns": "response_cols",
            "feature_columns": "feature_cols",
            "molecular_identity": "molecular_identity_col",
        }
        for old_name, new_name in renames.items():
            if old_name not in translated:
                continue
            if new_name in translated:
                raise ValueError(
                    f"Ambiguous artifact column roles: {old_name} and {new_name}"
                )
            translated[new_name] = translated.pop(old_name)

        return {**values, "columns": translated}


class _TableMetadata(_Contract):
    checksum: str
    fingerprint: str
    schema_: Tuple[Dict[str, Any], ...] = Field(alias="schema")
    row_count: int


class _ArtifactManifest(_Contract):
    format: Literal["ampl.dataset"] = "ampl.dataset"
    format_version: Literal[1] = 1
    fingerprint_version: Literal[1] = 1
    artifact_kind: Literal["dataset", "split", "featurized"]
    dataset: _SnapshotMetadata
    tables: Dict[str, _TableMetadata]
    configuration: Dict[str, Any] = Field(default_factory=dict)
    versions: Dict[str, str]


def _checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _records_table(records: Sequence[RecordT], contract: Type[RecordT]) -> pd.DataFrame:
    names = list(contract.__fields__)
    return pd.DataFrame([r.dict() for r in records], columns=names).astype("string")


def _restore_table(path: Path, schema: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    frame = pd.read_parquet(path, engine="pyarrow")
    if list(frame.columns) != [s["name"] for s in schema]:
        raise DatasetArtifactError(f"Column schema mismatch in {path.name}")
    for spec in schema:
        dtype = spec["dtype"]
        if "categories" in spec:
            dtype = pd.CategoricalDtype(
                pd.Index(
                    [_decode_scalar(v) for v in spec["categories"]],
                    dtype=spec["category_dtype"],
                ),
                ordered=spec["ordered"],
            )
        elif "storage" in spec:
            dtype = pd.StringDtype(storage=spec["storage"])
        if spec.get("object_encoding") == "scalar-v1":
            # Encode object scalars explicitly to preserve mixed primitive values
            # and missing numeric objects that Parquet otherwise coerces to floats.
            frame[spec["name"]] = pd.Series(
                [_decode_scalar(json.loads(v)) for v in frame[spec["name"]]],
                dtype=object,
            )
        frame[spec["name"]] = frame[spec["name"]].astype(dtype)
    if _table_schema(frame) != list(schema):
        raise DatasetArtifactError(f"Dtype schema mismatch in {path.name}")
    return frame


def save_artifact(value: Artifact, path: PathInput) -> Path:
    """Explicitly save a self-contained version-1 JSON/Parquet AMPL directory.

    Existing paths are never overwritten. A staging directory on the destination
    filesystem is validated before publication; errors remove only that staging
    directory. CSV exports and feature caches are not this artifact format.
    """
    # Identify the payload kind and its authoritative source snapshot.
    if isinstance(value, Dataset):
        kind, dataset = "dataset", value
    elif isinstance(value, SplitResult):
        kind, dataset = "split", value.dataset
    elif isinstance(value, FeaturizedResult):
        kind, dataset = "featurized", value.dataset
    else:
        raise UnsupportedDatasetError(
            f"Unsupported artifact object: {type(value).__name__}"
        )

    # Persistence is explicit and never overwrites an existing artifact.
    path = Path(path)
    if path.exists():
        raise DatasetArtifactError(f"Artifact destination already exists: {path}")
    if not path.parent.is_dir():
        raise DatasetArtifactError(
            f"Artifact parent directory does not exist: {path.parent}"
        )

    # Keep source data, row IDs, diagnostics, and computed payloads in separate tables.
    tables = {
        "data.parquet": dataset.data,
        "rows.parquet": pd.DataFrame({"row_id": dataset.row_ids}).astype("string"),
    }
    if dataset.lineage:
        tables["lineage.parquet"] = _records_table(dataset.lineage, RowLineage)
    if dataset.diagnostics:
        tables["diagnostics.parquet"] = _records_table(
            dataset.diagnostics, RowDiagnostic
        )
    if kind == "split":
        tables["assignments.parquet"] = value.assignments
    elif kind == "featurized":
        tables["features.parquet"] = value.features.reset_index(drop=True)
        tables["feature_rows.parquet"] = pd.DataFrame(
            {"row_id": value.features.index}
        ).astype("string")
    if kind != "dataset" and value.diagnostics:
        tables["result_diagnostics.parquet"] = _records_table(
            value.diagnostics, RowDiagnostic
        )

    # Stage all files and record schema/content checks before publication.
    staging = Path(tempfile.mkdtemp(prefix=f".{path.name}-", dir=path.parent))
    try:
        import pyarrow

        specifications = {}
        for name, frame in tables.items():
            stored = frame.copy(deep=True)
            for column_spec in _table_schema(frame):
                column = column_spec["name"]
                if column_spec.get("object_encoding") == "scalar-v1":
                    stored[column] = frame[column].map(
                        lambda v: json.dumps(_scalar(v), allow_nan=False)
                    )
            stored.to_parquet(staging / name, index=False, engine="pyarrow")
            specifications[name] = _TableMetadata(
                checksum=_checksum(staging / name),
                fingerprint=_table_fingerprint(frame),
                schema=_table_schema(frame),
                row_count=len(frame),
            )
        manifest = _ArtifactManifest(
            artifact_kind=kind,
            dataset=_SnapshotMetadata(
                columns=dataset.columns,
                fingerprint=dataset.fingerprint,
                provenance=dataset.provenance,
                history=dataset.history,
            ),
            tables=specifications,
            configuration={} if kind == "dataset" else value.configuration,
            versions={
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "pyarrow": pyarrow.__version__,
            },
        )

        # Serialize historical role names only at the version-1 artifact boundary.
        manifest_data = manifest.dict(by_alias=True)
        manifest_data["dataset"]["columns"] = _version1_columns(dataset.columns)
        (staging / "manifest.json").write_text(
            json.dumps(manifest_data, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # A full reload detects lossy serialization before publishing the directory.
        load_artifact(
            staging
        )  # Refuse lossy dtype/value serialization before publishing.
        if path.exists():
            raise DatasetArtifactError(f"Artifact destination already exists: {path}")
        staging.rename(path)
    except Exception as exc:
        shutil.rmtree(staging)
        if isinstance(exc, DatasetError):
            raise
        raise DatasetArtifactError(
            f"Could not save AMPL artifact at {path}: {exc}"
        ) from exc
    log.info(
        "Saved %s artifact at %s (source fingerprint %s)",
        kind,
        path,
        dataset.fingerprint,
    )
    return path


def _load_records(
    frame: Optional[pd.DataFrame],
    contract: Type[RecordT],
) -> Tuple[RecordT, ...]:
    return (
        tuple(
            contract.parse_obj({k: None if pd.isna(v) else v for k, v in row.items()})
            for row in frame.to_dict("records")
        )
        if frame is not None
        else ()
    )


def load_artifact(path: PathInput) -> Artifact:
    """Validate and restore an AMPL artifact without chemistry or legacy imports."""
    # Validate the manifest and allowed table names before reading payloads.
    path = Path(path)
    try:
        manifest = _ArtifactManifest.parse_obj(
            json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        )
        required = {"data.parquet", "rows.parquet"}
        optional = {"lineage.parquet", "diagnostics.parquet"}
        if manifest.artifact_kind == "split":
            required.add("assignments.parquet")
            optional.add("result_diagnostics.parquet")
        elif manifest.artifact_kind == "featurized":
            required.update({"features.parquet", "feature_rows.parquet"})
            optional.add("result_diagnostics.parquet")
        if (
            not required.issubset(manifest.tables)
            or set(manifest.tables) - required - optional
        ):
            raise DatasetArtifactError("Artifact table list does not match its kind")

        # Check bytes, logical schemas, row counts, and content fingerprints.
        tables = {}
        for name, spec in manifest.tables.items():
            file = path / name
            if file.is_symlink() or _checksum(file) != spec.checksum:
                raise DatasetArtifactError(
                    f"Checksum mismatch or unsupported symlink: {name}"
                )
            table = _restore_table(file, spec.schema_)
            if (
                len(table) != spec.row_count
                or _table_fingerprint(table) != spec.fingerprint
            ):
                raise DatasetArtifactError(
                    f"Content fingerprint/row count mismatch: {name}"
                )
            tables[name] = table
        for name, contract in [
            ("lineage.parquet", RowLineage),
            ("diagnostics.parquet", RowDiagnostic),
            ("result_diagnostics.parquet", RowDiagnostic),
        ]:
            if name in tables and list(tables[name].columns) != list(
                contract.__fields__
            ):
                raise DatasetArtifactError(f"Invalid record schema: {name}")
        if list(tables["rows.parquet"].columns) != ["row_id"]:
            raise DatasetArtifactError("Invalid source row-ID table")

        # Reconstruct the source with saved row IDs and historical metadata.
        dataset = Dataset(
            tables["data.parquet"],
            manifest.dataset.columns,
            row_ids=tables["rows.parquet"]["row_id"].tolist(),
            provenance=manifest.dataset.provenance,
            history=manifest.dataset.history,
            lineage=_load_records(tables.get("lineage.parquet"), RowLineage),
            diagnostics=_load_records(tables.get("diagnostics.parquet"), RowDiagnostic),
        )
        if dataset.fingerprint != manifest.dataset.fingerprint:
            raise DatasetArtifactError("Source dataset fingerprint mismatch")
        diagnostics = _load_records(
            tables.get("result_diagnostics.parquet"), RowDiagnostic
        )

        # Rebuild the typed result, which enforces source/payload row alignment.
        if manifest.artifact_kind == "split":
            result = SplitResult(
                dataset,
                tables["assignments.parquet"],
                configuration=manifest.configuration,
                diagnostics=diagnostics,
            )
        elif manifest.artifact_kind == "featurized":
            if list(tables["feature_rows.parquet"].columns) != ["row_id"]:
                raise DatasetArtifactError("Invalid feature row-ID table")
            features = tables["features.parquet"]
            features.index = tables["feature_rows.parquet"]["row_id"].tolist()
            result = FeaturizedResult(
                dataset,
                features,
                configuration=manifest.configuration,
                diagnostics=diagnostics,
            )
        else:
            result = dataset
    except Exception as exc:
        if isinstance(exc, DatasetArtifactError):
            raise
        raise DatasetArtifactError(
            f"Could not load AMPL artifact at {path}: {exc}"
        ) from exc
    log.info("Loaded %s artifact at %s", manifest.artifact_kind, path)
    return result


def load_dataset(
    source: Union[pd.DataFrame, PathInput],
    id_col: Optional[str] = None,
    smiles_col: Optional[str] = None,
    response_cols: Optional[Union[str, Sequence[str]]] = None,
    *,
    feature_cols: Optional[Sequence[str]] = None,
    molecular_identity_col: Optional[str] = None,
    strict: bool = False,
    csv_options: Optional[Mapping[str, Any]] = None,
) -> Dataset:
    """Load a DataFrame, CSV, or AMPL dataset directory as a source snapshot.

    DataFrame/CSV input requires id_col and smiles_col. response_cols names zero
    or more task columns (a string names one task); omitted responses mean an
    unlabeled source. feature_cols and molecular_identity_col declare optional
    prepared features and standardized identity. These names map to DatasetColumns
    directly to the named column roles used by DatasetColumns.

    CSV IDs/SMILES default to string parsing; caller dtype options may override
    this. AMPL artifacts restore all saved roles. Explicitly supplied roles must
    match them; omitted roles retain saved values. Bare Parquet lacks a manifest.
    """
    # Collect only explicitly supplied roles; omitted artifact roles stay intact.
    requested = {}
    if id_col is not None:
        requested["id_col"] = id_col
    if smiles_col is not None:
        requested["smiles_col"] = smiles_col
    if response_cols is not None:
        requested["response_cols"] = (
            (response_cols,) if isinstance(response_cols, str) else tuple(response_cols)
        )
    if feature_cols is not None:
        if isinstance(feature_cols, str):
            raise DatasetError(
                "feature_cols must be a sequence of column names, not a string"
            )
        requested["feature_cols"] = tuple(feature_cols)
    if molecular_identity_col is not None:
        requested["molecular_identity_col"] = molecular_identity_col

    # In-memory sources need declared ID and SMILES names and are copied on construction.
    if isinstance(source, pd.DataFrame):
        if id_col is None or smiles_col is None:
            raise DatasetError("DataFrame input requires id_col and smiles_col")
        return Dataset(source, DatasetColumns(**requested), strict=strict)

    # Artifacts restore and validate saved roles rather than changing them.
    path = Path(source)
    if path.is_dir():
        result = load_artifact(path)
        if not isinstance(result, Dataset):
            raise DatasetArtifactError(
                "Expected a dataset artifact; use load_split_result or load_featurized_result"
            )
        if DatasetColumns(**{**result.columns.dict(), **requested}) != result.columns:
            raise DatasetError("Requested roles conflict with the saved dataset roles")
        if csv_options:
            raise DatasetError("CSV options cannot be applied to an AMPL artifact")
        if strict and result.diagnostics:
            raise DatasetError("Strict validation rejects saved row diagnostics")
        return result

    # CSV parsing preserves textual identities, including leading zeros.
    if path.suffix.lower() != ".csv":
        raise UnsupportedDatasetError(
            "Supply a CSV or an AMPL directory containing manifest.json"
        )
    if id_col is None or smiles_col is None:
        raise DatasetError("CSV input requires id_col and smiles_col")
    roles = DatasetColumns(**requested)
    options = dict(csv_options or {})
    options.setdefault("dtype", {roles.id_col: "string", roles.smiles_col: "string"})
    return Dataset(
        pd.read_csv(path, **options),
        roles,
        provenance={"source_path": str(path.resolve())},
        strict=strict,
    )


def save_dataset(dataset: Dataset, path: PathInput) -> Path:
    if not isinstance(dataset, Dataset):
        raise DatasetError("save_dataset requires a Dataset")
    return save_artifact(dataset, path)


def save_split_result(result: SplitResult, path: PathInput) -> Path:
    if not isinstance(result, SplitResult):
        raise DatasetError("save_split_result requires a SplitResult")
    return save_artifact(result, path)


def load_split_result(path: PathInput) -> SplitResult:
    result = load_artifact(path)
    if not isinstance(result, SplitResult):
        raise DatasetArtifactError("Expected a split artifact")
    return result


def save_featurized_result(result: FeaturizedResult, path: PathInput) -> Path:
    if not isinstance(result, FeaturizedResult):
        raise DatasetError("save_featurized_result requires a FeaturizedResult")
    return save_artifact(result, path)


def load_featurized_result(path: PathInput) -> FeaturizedResult:
    result = load_artifact(path)
    if not isinstance(result, FeaturizedResult):
        raise DatasetArtifactError("Expected a featurized artifact")
    return result


def export_dataset_csv(dataset: Dataset, path: PathInput) -> Path:
    """Export source columns only; CSV does not preserve the artifact contract."""
    if not isinstance(dataset, Dataset):
        raise DatasetError("CSV export requires a Dataset")
    dataset.data.to_csv(path, index=False, mode="x")
    return Path(path)
