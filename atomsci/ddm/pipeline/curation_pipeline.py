"""Configured curation steps, portable snapshot runs, and explicit row tracing.

Operations delegate scientific work to :mod:`curation`. Execution is in memory;
only ``CurationRun.save`` writes files. Reloading restores recorded results and
never executes operations, including custom Python operations.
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
from collections import defaultdict
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from types import MappingProxyType
from typing import (
    Any,
    ClassVar,
    Dict,
    Literal,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Type,
)

from pydantic import BaseModel, Field, StrictBool, conint, constr, validator

from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetArtifactError,
    DatasetError,
    PathInput,
    RowDiagnostic,
    load_dataset,
    save_dataset,
)

__all__ = [
    "CurationOperation",
    "StandardizeSmiles",
    "StandardizeRelations",
    "ConvertKiToPKi",
    "RemoveOutlierReplicates",
    "AggregateAssayData",
    "CurationPipeline",
    "CurationRun",
    "CurationPipelineError",
    "CurationExecutionError",
    "StepRecord",
    "RowNode",
    "RowEdge",
    "StepDiagnostic",
    "ExternalParent",
    "RowTrace",
    "load_curation_run",
]

log = logging.getLogger(__name__)
Name = constr(strict=True, min_length=1)
Checksum = constr(strict=True, regex=r"^[0-9a-f]{64}$")


def _json_configuration(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Detach configuration and reject lossy keys, nonfinite values, and objects."""

    def check_keys(item: Any) -> None:
        if isinstance(item, Mapping):
            if any(not isinstance(key, str) for key in item):
                raise ValueError("Configuration keys must be strings")
            for child in item.values():
                check_keys(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                check_keys(child)

    if not isinstance(value, Mapping):
        raise ValueError("Configuration must be a mapping")
    try:
        check_keys(value)
        return json.loads(json.dumps(dict(value), allow_nan=False))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"Configuration must be JSON serializable: {exc}") from exc


class _Contract(BaseModel):
    class Config:
        extra = "forbid"
        allow_mutation = False


class CurationOperation(Protocol):
    """One step with explicit identity, configuration, and a single derivation.

    Custom implementations should use ``derive_rows`` or ``Dataset.derive``.
    They must preserve inherited history/diagnostics, record every excluded
    parent row, and return lineage referencing their immediate input only.
    """

    @property
    def operation(self) -> str: ...

    @property
    def configuration(self) -> Mapping[str, Any]: ...

    def transform(self, dataset: Dataset) -> Dataset: ...


class _ConfiguredOperation(_Contract):
    """Pydantic configuration with a standalone, unfitted transform interface."""

    _wrapper: ClassVar[str]
    strict: StrictBool = False

    @validator(
        "active_thresh",
        "measurement_error",
        "max_diff_from_median",
        pre=True,
        check_fields=False,
    )
    def finite_number(
        cls: Type[_ConfiguredOperation],
        value: Any,
        field: Any,
    ) -> Optional[float]:
        if value is None:
            return value
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{field.name} must be a finite number")
        if field.name == "measurement_error" and value <= 0:
            raise ValueError("measurement_error must be positive")
        if field.name == "max_diff_from_median" and value < 0:
            raise ValueError("max_diff_from_median must be nonnegative")
        return float(value)

    @property
    def operation(self) -> str:
        return self._wrapper

    @property
    def configuration(self) -> Dict[str, Any]:
        return _json_configuration(self.dict())

    def transform(self, dataset: Dataset) -> Dataset:
        """Return a new Dataset using the existing scientific wrapper."""
        from atomsci.ddm.pipeline import curation

        return getattr(curation, self._wrapper)(dataset, **self.configuration)


class StandardizeSmiles(_ConfiguredOperation):
    """Configure fragment/isotope-parent SMILES standardization."""

    _wrapper = "base_smiles_from_smiles"
    output_col: Name = "base_rdkit_smiles"
    useIsomericSmiles: StrictBool = True
    removeCharges: StrictBool = False
    useCanonicalTautomers: StrictBool = False
    workers: conint(strict=True, ge=1) = 1


class StandardizeRelations(_ConfiguredOperation):
    """Configure qualifier normalization and optional inequality inversion."""

    _wrapper = "standardize_relations"
    db: Optional[Name] = None
    rel_col: Optional[Name] = None
    output_rel_col: Optional[Name] = None
    invert: StrictBool = False


class ConvertKiToPKi(_ConfiguredOperation):
    """Configure concentration conversion; censoring is a separate step."""

    _wrapper = "convert_Ki_to_pKi"
    value_col: Optional[Name] = None
    unit_col: Name = "standard_units"
    output_value_col: Name = "pKi"
    unit_factors_to_molar: Optional[Dict[Name, float]] = None

    @validator("unit_factors_to_molar", pre=True)
    def positive_unit_factors(
        cls: Type[ConvertKiToPKi],
        value: Any,
    ) -> Optional[Dict[str, float]]:
        if value is None:
            return None
        settings = _json_configuration(value)
        if not settings or any(
            not key
            or isinstance(factor, bool)
            or not isinstance(factor, Real)
            or not math.isfinite(factor)
            or factor <= 0
            for key, factor in settings.items()
        ):
            raise ValueError(
                "Unit factors must be a nonempty mapping of positive finite numbers"
            )
        return settings


class RemoveOutlierReplicates(_ConfiguredOperation):
    """Configure the existing group-median replicate filter."""

    _wrapper = "remove_outlier_replicates"
    response_col: Optional[Name] = None
    id_col: Optional[Name] = None
    max_diff_from_median: float = 1.0


class AggregateAssayData(_ConfiguredOperation):
    """Configure Gaussian censored-mean aggregation and metadata policy."""

    _wrapper = "aggregate_assay_data"
    value_col: Name = "VALUE_NUM"
    output_value_col: Optional[Name] = None
    label_actives: StrictBool = True
    active_thresh: Optional[float] = None
    id_col: Optional[Name] = None
    smiles_col: Optional[Name] = None
    relation_col: Optional[Name] = "VALUE_FLAG"
    date_col: Optional[Name] = None
    verbose: StrictBool = False
    metadata_policy: Literal["drop", "require_equal"] = "drop"
    measurement_error: Optional[float] = None


class CurationPipelineError(DatasetError):
    """Malformed pipeline configuration or an invalid step result."""


class CurationExecutionError(CurationPipelineError):
    """A failed step; ``partial_run`` retains all successfully completed steps."""

    def __init__(
        self, step_name: str, partial_run: CurationRun, cause: Exception
    ) -> None:
        self.step_name = step_name
        self.partial_run = partial_run
        super().__init__(f"Curation step {step_name!r} failed: {cause}")


class StepRecord(_Contract):
    """Recorded settings, independent of executable Python operation code."""

    name: Name
    operation: Name
    configuration: Dict[str, Any] = Field(default_factory=dict)
    _validate_configuration = validator("configuration", pre=True, allow_reuse=True)(
        _json_configuration
    )


class _SnapshotRecord(_Contract):
    snapshot_id: Name
    name: Name
    parent_snapshot_id: Optional[Name] = None
    artifact_path: Name
    fingerprint: Checksum
    manifest_checksum: Checksum


class _RunManifest(_Contract):
    format: Literal["ampl.curation_run"] = "ampl.curation_run"
    format_version: Literal[1] = 1
    run_id: Name
    status: Literal["completed", "failed"]
    failed_step: Optional[Name] = None
    steps: Tuple[StepRecord, ...]
    snapshots: Tuple[_SnapshotRecord, ...]


@dataclass(frozen=True)
class RowNode:
    """A row occurrence; the same row ID can appear in multiple snapshots."""

    snapshot_id: str
    snapshot_name: str
    row_id: str


@dataclass(frozen=True)
class RowEdge:
    parent: RowNode
    child: RowNode
    step_name: str


@dataclass(frozen=True)
class StepDiagnostic:
    """A new diagnostic associated with the parent row and responsible step."""

    step_name: str
    parent: RowNode
    output_snapshot_id: str
    diagnostic: RowDiagnostic
    excluded: bool


@dataclass(frozen=True)
class ExternalParent:
    """An input row's recorded ancestor outside this run's snapshot bundle."""

    child: RowNode
    parent_fingerprint: str
    parent_row_id: str


@dataclass(frozen=True)
class RowTrace:
    """Reachable subgraph, including the queried row and exclusion evidence."""

    nodes: Tuple[RowNode, ...]
    edges: Tuple[RowEdge, ...]
    diagnostics: Tuple[StepDiagnostic, ...]
    input_diagnostics: Tuple[RowDiagnostic, ...]
    external_parents: Tuple[ExternalParent, ...]


def _validate_steps(steps: Sequence[StepRecord]) -> None:
    names = [step.name for step in steps]
    if len(set(names)) != len(names) or "input" in names:
        raise CurationPipelineError("Step names must be unique; 'input' is reserved")


def _validate_result(parent: Dataset, result: Dataset, step: StepRecord) -> None:
    """Validate immediate lineage rather than reconstructing it from table values."""
    if not isinstance(result, Dataset):
        raise CurationPipelineError("Each step must return a Dataset")
    if (
        len(result.history) != len(parent.history) + 1
        or result.history[:-1] != parent.history
    ):
        raise CurationPipelineError("Each step must append exactly one derivation")
    entry = result.history[-1]
    if (
        entry.parent_fingerprint != parent.fingerprint
        or entry.operation != step.operation
    ):
        raise CurationPipelineError(
            "Derivation must identify this operation and its immediate parent"
        )
    if result.diagnostics[: len(parent.diagnostics)] != parent.diagnostics:
        raise CurationPipelineError("Steps must preserve inherited diagnostics")

    # Check coverage, contributor references, and identity versus merged row IDs.
    parents = set(parent.row_ids)
    contributors = defaultdict(set)
    seen = set()
    for edge in result.lineage:
        key = (edge.row_id, edge.parent_row_id)
        if (
            edge.parent_fingerprint != parent.fingerprint
            or edge.parent_row_id not in parents
        ):
            raise CurationPipelineError(
                "Lineage must reference rows in the immediate parent"
            )
        if key in seen:
            raise CurationPipelineError("Duplicate lineage edges are unsupported")
        seen.add(key)
        contributors[edge.row_id].add(edge.parent_row_id)
    if set(contributors) != set(result.row_ids):
        raise CurationPipelineError("Every output row must have contributor lineage")
    if any(
        row in parents and sources != {row} for row, sources in contributors.items()
    ):
        raise CurationPipelineError("Merged rows require new row IDs")

    new_diagnostics = result.diagnostics[len(parent.diagnostics) :]
    if any(d.row_id not in parents for d in new_diagnostics):
        raise CurationPipelineError("New diagnostics must reference parent rows")
    used = {row for sources in contributors.values() for row in sources}
    if parents - used - {d.row_id for d in new_diagnostics}:
        raise CurationPipelineError(
            "Every excluded parent row must have a new diagnostic"
        )


class CurationPipeline:
    """Reusable sequential recipe; no fit state, snapshots, or filesystem effects.

    Empty recipes are valid and return an input-only run. Custom operations must
    not mutate their input Dataset or configuration during execution.
    """

    def __init__(self, steps: Sequence[Tuple[str, CurationOperation]]) -> None:
        try:
            self._steps = tuple(steps)
        except TypeError as exc:
            raise CurationPipelineError(f"Invalid curation steps: {exc}") from exc
        self._records()

    def _records(self) -> Tuple[StepRecord, ...]:
        """Capture current parameters before execution, including custom settings."""
        try:
            records = tuple(
                StepRecord(
                    name=name, operation=op.operation, configuration=op.configuration
                )
                for name, op in self._steps
            )
            if any(not callable(op.transform) for _, op in self._steps):
                raise ValueError("Operations must expose transform(dataset)")
            _validate_steps(records)
            return records
        except (TypeError, ValueError, AttributeError) as exc:
            raise CurationPipelineError(f"Invalid curation steps: {exc}") from exc

    @property
    def steps(self) -> Tuple[Tuple[str, CurationOperation], ...]:
        return self._steps

    def run(self, dataset: Dataset) -> CurationRun:
        """Execute once, retaining the input and every validated step output."""
        if not isinstance(dataset, Dataset):
            raise CurationPipelineError("CurationPipeline.run requires a Dataset")
        records = self._records()
        outputs = []
        run_id = str(uuid.uuid4())
        parent = dataset
        for step, (_, operation) in zip(records, self._steps):
            log.info(
                "Curation run %s: starting %s (%d rows)", run_id, step.name, len(parent)
            )
            try:
                result = operation.transform(parent)
                _validate_result(parent, result, step)
                if _json_configuration(operation.configuration) != step.configuration:
                    raise CurationPipelineError(
                        "Operation configuration changed during execution"
                    )
            except Exception as exc:
                partial = CurationRun(
                    dataset,
                    records,
                    outputs,
                    run_id=run_id,
                    status="failed",
                    failed_step=step.name,
                )
                log.warning(
                    "Curation run %s: step %s failed: %s", run_id, step.name, exc
                )
                raise CurationExecutionError(step.name, partial, exc) from exc
            outputs.append((step.name, result))
            parent = result
            log.info(
                "Curation run %s: finished %s (%d rows)", run_id, step.name, len(result)
            )
        return CurationRun(dataset, records, outputs, run_id=run_id)


class CurationRun:
    """Recorded snapshots from one execution, with explicit persistence.

    ``final`` is the last completed snapshot, including for failed runs. Snapshot
    names are ``input`` followed by completed step names. Input diagnostics can
    refer to provenance preceding this run; they are not attributed to its steps.
    """

    def __init__(
        self,
        dataset: Dataset,
        steps: Sequence[StepRecord],
        outputs: Sequence[Tuple[str, Dataset]],
        *,
        run_id: Optional[str] = None,
        status: Literal["completed", "failed"] = "completed",
        failed_step: Optional[str] = None,
        snapshot_ids: Optional[Sequence[str]] = None,
    ) -> None:
        if not isinstance(dataset, Dataset):
            raise CurationPipelineError("Run input must be a Dataset")
        self._steps = tuple(StepRecord.parse_obj(step) for step in steps)
        _validate_steps(self._steps)
        outputs = tuple(outputs)
        if [name for name, _ in outputs] != [
            s.name for s in self._steps[: len(outputs)]
        ]:
            raise CurationPipelineError(
                "Snapshots must follow the configured step order"
            )
        if status == "completed":
            valid_status = len(outputs) == len(self._steps) and failed_step is None
        else:
            valid_status = (
                status == "failed"
                and len(outputs) < len(self._steps)
                and failed_step == self._steps[len(outputs)].name
            )
        if not valid_status:
            raise CurationPipelineError("Run status does not match completed steps")

        parent = dataset
        for step, (_, result) in zip(self._steps, outputs):
            _validate_result(parent, result, step)
            parent = result
        self._snapshots = dict((("input", dataset), *outputs))
        ids = (
            tuple(snapshot_ids)
            if snapshot_ids is not None
            else tuple(str(uuid.uuid4()) for _ in self._snapshots)
        )
        if (
            len(ids) != len(self._snapshots)
            or len(set(ids)) != len(ids)
            or any(not isinstance(value, str) or not value for value in ids)
        ):
            raise CurationPipelineError("Snapshot IDs must be unique nonempty strings")
        self._snapshot_ids = dict(zip(self._snapshots, ids))
        self._run_id = run_id or str(uuid.uuid4())
        self._status = status
        self._failed_step = failed_step

    @property
    def input(self) -> Dataset:
        return self._snapshots["input"]

    @property
    def final(self) -> Dataset:
        return next(reversed(self._snapshots.values()))

    @property
    def snapshots(self) -> Mapping[str, Dataset]:
        return MappingProxyType(self._snapshots)

    @property
    def snapshot_ids(self) -> Mapping[str, str]:
        return MappingProxyType(self._snapshot_ids)

    @property
    def steps(self) -> Tuple[StepRecord, ...]:
        return copy.deepcopy(self._steps)

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def status(self) -> Literal["completed", "failed"]:
        return self._status

    @property
    def failed_step(self) -> Optional[str]:
        return self._failed_step

    @property
    def input_diagnostics(self) -> Tuple[RowDiagnostic, ...]:
        return self.input.diagnostics

    def _graph(self) -> Tuple[Tuple[RowEdge, ...], Tuple[StepDiagnostic, ...]]:
        edges, diagnostics = [], []
        names = tuple(self._snapshots)
        for parent_name, name in zip(names, names[1:]):
            parent, result = self._snapshots[parent_name], self._snapshots[name]
            used = {edge.parent_row_id for edge in result.lineage}
            for edge in result.lineage:
                edges.append(
                    RowEdge(
                        self._node(parent_name, edge.parent_row_id),
                        self._node(name, edge.row_id),
                        name,
                    )
                )
            for diagnostic in result.diagnostics[len(parent.diagnostics) :]:
                diagnostics.append(
                    StepDiagnostic(
                        name,
                        self._node(parent_name, diagnostic.row_id),
                        self._snapshot_ids[name],
                        diagnostic,
                        diagnostic.row_id not in used,
                    )
                )
        return tuple(edges), tuple(diagnostics)

    @property
    def diagnostics(self) -> Tuple[StepDiagnostic, ...]:
        """Step-local diagnostics, excluding those inherited from the run input."""
        return self._graph()[1]

    def _node(self, name: str, row_id: str) -> RowNode:
        return RowNode(self._snapshot_ids[name], name, row_id)

    def _trace(self, snapshot_name: str, row_id: str, backwards: bool) -> RowTrace:
        if snapshot_name not in self._snapshots:
            raise CurationPipelineError(f"Unknown snapshot: {snapshot_name!r}")
        if row_id not in self._snapshots[snapshot_name].row_ids:
            raise CurationPipelineError(
                f"Row {row_id!r} is not present in {snapshot_name!r}"
            )
        root = self._node(snapshot_name, row_id)
        edges, diagnostics = self._graph()
        adjacency = defaultdict(list)
        for edge in edges:
            adjacency[edge.child if backwards else edge.parent].append(edge)

        reachable, selected, pending = {root}, set(), [root]
        while pending:
            node = pending.pop()
            for edge in adjacency[node]:
                selected.add(edge)
                other = edge.parent if backwards else edge.child
                if other not in reachable:
                    reachable.add(other)
                    pending.append(other)

        # Preserve source/step order in results, independent of traversal order.
        nodes = tuple(
            self._node(name, row)
            for name, dataset in self._snapshots.items()
            for row in dataset.row_ids
            if self._node(name, row) in reachable
        )
        input_rows = {node.row_id for node in nodes if node.snapshot_name == "input"}
        external = tuple(
            ExternalParent(
                self._node("input", edge.row_id),
                edge.parent_fingerprint,
                edge.parent_row_id,
            )
            for edge in self.input.lineage
            if edge.row_id in input_rows
        )
        return RowTrace(
            nodes,
            tuple(edge for edge in edges if edge in selected),
            tuple(d for d in diagnostics if d.parent in reachable),
            tuple(d for d in self.input_diagnostics if d.row_id in input_rows),
            external,
        )

    def ancestors(self, snapshot_name: str, row_id: str) -> RowTrace:
        """Trace contributors back to input rows, reporting external provenance."""
        return self._trace(snapshot_name, row_id, backwards=True)

    def descendants(self, snapshot_name: str, row_id: str) -> RowTrace:
        """Trace downstream contributions, including diagnosed exclusion points."""
        return self._trace(snapshot_name, row_id, backwards=False)

    def save(self, output_dir: PathInput) -> Path:
        """Atomically publish all completed snapshots; never overwrite a path."""
        destination = Path(output_dir)
        if destination.exists() or destination.is_symlink():
            raise DatasetArtifactError(
                f"Artifact destination already exists: {destination}"
            )
        if not destination.parent.is_dir():
            raise DatasetArtifactError(
                f"Artifact parent directory does not exist: {destination.parent}"
            )
        staging = Path(
            tempfile.mkdtemp(prefix=".ampl-curation-", dir=destination.parent)
        )
        try:
            (staging / "snapshots").mkdir()
            records = []
            parent_id = None
            for index, (name, dataset) in enumerate(self._snapshots.items()):
                # Paths depend on positions, never on caller-controlled step names.
                relative = f"snapshots/{index:04d}"
                artifact = save_dataset(dataset, staging / relative)
                records.append(
                    _SnapshotRecord(
                        snapshot_id=self._snapshot_ids[name],
                        name=name,
                        parent_snapshot_id=parent_id,
                        artifact_path=relative,
                        fingerprint=dataset.fingerprint,
                        manifest_checksum=_checksum(artifact / "manifest.json"),
                    )
                )
                parent_id = self._snapshot_ids[name]
            manifest = _RunManifest(
                run_id=self.run_id,
                status=self.status,
                failed_step=self.failed_step,
                steps=self._steps,
                snapshots=tuple(records),
            )
            (staging / "manifest.json").write_text(
                manifest.json(indent=2), encoding="utf-8"
            )
            load_curation_run(staging)
            if destination.exists() or destination.is_symlink():
                raise DatasetArtifactError(
                    f"Artifact destination already exists: {destination}"
                )
            staging.rename(destination)
        except Exception as exc:
            shutil.rmtree(staging)
            if isinstance(exc, DatasetArtifactError):
                raise
            raise DatasetArtifactError(
                f"Could not save curation run at {destination}: {exc}"
            ) from exc
        log.info("Saved curation run %s at %s", self.run_id, destination)
        return destination


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_curation_run(output_dir: PathInput) -> CurationRun:
    """Restore and validate a bundle without resolving or executing operations."""
    root = Path(output_dir)
    try:
        manifest_path = root / "manifest.json"
        if root.is_symlink() or manifest_path.is_symlink():
            raise DatasetArtifactError("Curation run symlinks are unsupported")
        manifest = _RunManifest.parse_obj(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
        if not manifest.snapshots:
            raise DatasetArtifactError("A curation run must contain its input snapshot")
        datasets = []
        parent_id = None
        for index, record in enumerate(manifest.snapshots):
            if record.artifact_path != f"snapshots/{index:04d}":
                raise DatasetArtifactError("Invalid curation snapshot artifact path")
            artifact = root / record.artifact_path
            if any(
                path.is_symlink()
                for path in (root / "snapshots", artifact, artifact / "manifest.json")
            ):
                raise DatasetArtifactError("Snapshot symlinks are unsupported")
            if _checksum(artifact / "manifest.json") != record.manifest_checksum:
                raise DatasetArtifactError("Snapshot manifest checksum mismatch")
            if record.parent_snapshot_id != parent_id:
                raise DatasetArtifactError(
                    "Snapshot parent connections do not follow step order"
                )
            dataset = load_dataset(artifact)
            if dataset.fingerprint != record.fingerprint:
                raise DatasetArtifactError("Run snapshot fingerprint mismatch")
            datasets.append(dataset)
            parent_id = record.snapshot_id
        if manifest.snapshots[0].name != "input":
            raise DatasetArtifactError("First snapshot must be named 'input'")
        result = CurationRun(
            datasets[0],
            manifest.steps,
            [
                (record.name, dataset)
                for record, dataset in zip(manifest.snapshots[1:], datasets[1:])
            ],
            run_id=manifest.run_id,
            status=manifest.status,
            failed_step=manifest.failed_step,
            snapshot_ids=[record.snapshot_id for record in manifest.snapshots],
        )
    except Exception as exc:
        if isinstance(exc, DatasetArtifactError):
            raise
        raise DatasetArtifactError(
            f"Could not load curation run at {root}: {exc}"
        ) from exc
    log.info("Loaded curation run %s at %s", result.run_id, root)
    return result
