"""Export an offline, searchable snapshot and sample-lineage report.

The report is a read-only view, not a replacement for AMPL artifacts. All data,
styles, and scripts are embedded; opening it needs neither Python nor a server.
Only explicit export writes files, and scientific operations are never executed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import tempfile
import zipfile
from datetime import datetime, timedelta
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, TypeAlias, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel, conint, constr

from atomsci.ddm.pipeline.curation_pipeline import CurationRun, load_curation_run
from atomsci.ddm.pipeline.model_datasets import DatasetArtifactError, PathInput

__all__ = ["CurationReportConfig", "CurationReportError", "export_curation_report"]
log = logging.getLogger(__name__)
ReportSource: TypeAlias = Union[CurationRun, PathInput]
ReportConfigInput: TypeAlias = Union["CurationReportConfig", Mapping[str, Any]]


class CurationReportError(DatasetArtifactError):
    """An invalid report input, configuration, or export destination."""


class CurationReportConfig(BaseModel):
    """Presentation options; graph limits affect rendering, never exported data."""

    title: Optional[constr(strict=True, min_length=1)] = None
    page_size: conint(strict=True, ge=1, le=500) = 50
    graph_node_limit: conint(strict=True, ge=1, le=2000) = 200

    class Config:
        extra = "forbid"
        allow_mutation = False


def _cell(value: Any) -> List[Any]:
    """Encode kind, display, and comparison value without JavaScript int loss.

    Missing values are distinct from literal strings. Temporal values preserve
    nanosecond resolution in their textual representation; categorical columns
    encode their scalar values and retain their dtype in column metadata.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return ["missing", "—", None]
    if isinstance(value, (bool, np.bool_)):
        return ["bool", "true" if value else "false", bool(value)]
    if isinstance(value, (int, np.integer)):
        return ["int", str(value), str(value)]
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number):
            return ["missing", "—", None]
        if not math.isfinite(number):
            return ["nonfinite", "Infinity" if number > 0 else "-Infinity", str(number)]
        return ["float", repr(number), number]
    if isinstance(value, str):
        return ["str", value, value]
    if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            return ["missing", "—", None]
        return ["datetime", stamp.isoformat(), str(stamp.value)]
    if isinstance(value, (pd.Timedelta, timedelta, np.timedelta64)):
        delta = pd.Timedelta(value)
        if pd.isna(delta):
            return ["missing", "—", None]
        return ["timedelta", str(delta), str(delta.value)]
    raise CurationReportError(f"Unsupported report scalar: {type(value).__name__}")


def _payload(run: CurationRun, config: CurationReportConfig) -> Dict[str, Any]:
    """Build one indexed graph using public snapshot/diagnostic contracts."""
    snapshots = []
    row_indexes = []
    id_indexes = {}
    for index, (name, dataset) in enumerate(run.snapshots.items()):
        frame = dataset.data
        roles = dataset.columns
        role_names = {roles.id_col: "Compound ID", roles.smiles_col: "Supplied SMILES"}
        role_names.update({column: "Response" for column in roles.response_cols})
        role_names.update({column: "Feature" for column in roles.feature_cols})
        if roles.molecular_identity_col:
            role_names[roles.molecular_identity_col] = "Molecular identity"
        columns = []
        for column, dtype in frame.dtypes.items():
            spec = {
                "name": column,
                "dtype": str(dtype),
                "role": role_names.get(column, "Metadata"),
                "numeric": bool(
                    pd.api.types.is_numeric_dtype(dtype)
                    and not pd.api.types.is_bool_dtype(dtype)
                ),
            }
            if isinstance(dtype, pd.CategoricalDtype):
                spec.update(
                    categories=[_cell(value) for value in dtype.categories],
                    ordered=dtype.ordered,
                )
            columns.append(spec)
        rows = [
            {"id": row_id, "cells": [_cell(value) for value in values]}
            for row_id, values in zip(
                dataset.row_ids, frame.itertuples(index=False, name=None)
            )
        ]
        snapshot_id = run.snapshot_ids[name]
        snapshots.append(
            {
                "id": snapshot_id,
                "name": name,
                "parent_id": snapshots[-1]["id"] if snapshots else None,
                "fingerprint": dataset.fingerprint,
                "columns": columns,
                "rows": rows,
                "roles": roles.dict(),
                "history": [entry.dict() for entry in dataset.history],
                "provenance": dataset.provenance,
            }
        )
        row_indexes.append(
            {row_id: position for position, row_id in enumerate(dataset.row_ids)}
        )
        id_indexes[snapshot_id] = index

    # Direct edges are linear in contributor count, not precomputed per-row traces.
    edges = []
    for index, dataset in enumerate(list(run.snapshots.values())[1:], start=1):
        for edge in dataset.lineage:
            edges.append(
                [
                    index - 1,
                    row_indexes[index - 1][edge.parent_row_id],
                    index,
                    row_indexes[index][edge.row_id],
                ]
            )
    diagnostics = []
    for diagnostic in run.input_diagnostics:
        diagnostics.append(
            {
                **diagnostic.dict(),
                "origin": "input",
                "step": "input",
                "snapshot": 0,
                "row": row_indexes[0].get(diagnostic.row_id),
                "output_snapshot": None,
                "excluded": None,
            }
        )
    for record in run.diagnostics:
        index = id_indexes[record.parent.snapshot_id]
        diagnostics.append(
            {
                **record.diagnostic.dict(),
                "origin": "step",
                "step": record.step_name,
                "snapshot": index,
                "row": row_indexes[index][record.parent.row_id],
                "output_snapshot": id_indexes[record.output_snapshot_id],
                "excluded": record.excluded,
            }
        )
    external = [
        {
            "row": row_indexes[0][edge.row_id],
            "parent_fingerprint": edge.parent_fingerprint,
            "parent_row_id": edge.parent_row_id,
        }
        for edge in run.input.lineage
    ]
    return {
        "format": "ampl.curation_report",
        "format_version": 1,
        "config": config.dict(),
        "run_id": run.run_id,
        "status": run.status,
        "failed_step": run.failed_step,
        "steps": [step.dict() for step in run.steps],
        "snapshots": snapshots,
        "edges": edges,
        "diagnostics": diagnostics,
        "external_parents": external,
    }


def _html(payload: Mapping[str, Any]) -> str:
    """Replace template slots once; user strings cannot become template code."""
    assets = resources.files("atomsci.ddm.utils").joinpath("curation_report_assets")
    data = json.dumps(
        payload, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    slots = {
        "STYLE": assets.joinpath("report.css").read_text(encoding="utf-8"),
        "SCRIPT": assets.joinpath("report.js").read_text(encoding="utf-8"),
        "DATA": data,
    }
    template = assets.joinpath("report.html").read_text(encoding="utf-8")
    return re.sub(
        r"@@(STYLE|SCRIPT|DATA)@@", lambda match: slots[match.group(1)], template
    )


def export_curation_report(
    source: ReportSource,
    path: PathInput,
    *,
    config: Optional[ReportConfigInput] = None,
) -> Path:
    """Explicitly publish a complete HTML or ZIP report, refusing overwrite.

    Saved input is validated by the run loader. A ZIP contains index.html and
    README.txt; all snapshot data is in the HTML. Original artifacts are untouched.
    """
    destination = Path(path)
    if destination.suffix.lower() not in {".html", ".zip"}:
        raise CurationReportError("Report destination must end in .html or .zip")
    if destination.exists() or destination.is_symlink():
        raise CurationReportError(f"Report destination already exists: {destination}")
    if not destination.parent.is_dir():
        raise CurationReportError(
            f"Report parent directory does not exist: {destination.parent}"
        )
    settings = CurationReportConfig.parse_obj(config if config is not None else {})
    run = source if isinstance(source, CurationRun) else load_curation_run(source)
    content = _html(_payload(run, settings)).encode("utf-8")

    # Exclusive linking publishes a finished file without a concurrent overwrite.
    descriptor, temporary = tempfile.mkstemp(
        prefix=".ampl-report-", dir=destination.parent
    )
    staged = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            if destination.suffix.lower() == ".zip":
                with zipfile.ZipFile(
                    stream, "w", compression=zipfile.ZIP_DEFLATED
                ) as archive:
                    archive.writestr("index.html", content)
                    archive.writestr(
                        "README.txt",
                        (
                            "AMPL Curation Atlas\n\nExtract this ZIP, then open index.html in "
                            "Chrome, Edge, or Firefox. No Python, server, or internet is needed.\n"
                            "The report contains all saved snapshots and diagnostics and is read-only.\n"
                            "Original AMPL artifacts remain the authoritative saved datasets.\n"
                        ),
                    )
            else:
                stream.write(content)
        if destination.suffix.lower() == ".zip":
            with zipfile.ZipFile(staged) as archive:
                if (
                    archive.testzip() is not None
                    or archive.read("index.html") != content
                ):
                    raise CurationReportError("Staged report ZIP failed validation")
        os.link(staged, destination)
    except Exception as exc:
        if isinstance(exc, CurationReportError):
            raise
        raise CurationReportError(
            f"Could not export report at {destination}: {exc}"
        ) from exc
    finally:
        staged.unlink(missing_ok=True)
    log.info("Exported curation report for run %s at %s", run.run_id, destination)
    return destination


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entrypoint; computation/import does not configure logging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title")
    parser.add_argument("--page-size", type=int, default=50)
    parser.add_argument("--graph-node-limit", type=int, default=200)
    options = parser.parse_args(argv)
    try:
        config = CurationReportConfig(
            title=options.title,
            page_size=options.page_size,
            graph_node_limit=options.graph_node_limit,
        )
        output = export_curation_report(options.run_dir, options.output, config=config)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
