"""Offline exports retain complete snapshots, identity, and diagnostic evidence."""

import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from atomsci.ddm.pipeline.curation_pipeline import (
    CurationPipeline,
    CurationExecutionError,
)
from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetArtifactError,
    DatasetColumns,
)
from atomsci.ddm.test.unit.test_curation_pipeline import (
    dataset,
    recipe,
    SelectRows,
    Fail,
)
from atomsci.ddm.utils import curation_report as report


def read_payload(path):
    content = Path(path).read_text()
    return json.loads(
        re.search(
            r'<script id="report-data" type="application/json">(.*?)</script>',
            content,
            re.S,
        ).group(1)
    )


def test_html_and_zip_are_equivalent_and_complete(tmp_path):
    run = recipe().run(dataset())
    html = report.export_curation_report(
        run, tmp_path / "report.html", config={"title": "My assay", "page_size": 2}
    )
    zipped = report.export_curation_report(
        run, tmp_path / "report.zip", config={"title": "My assay", "page_size": 2}
    )
    with zipfile.ZipFile(zipped) as archive:
        assert set(archive.namelist()) == {"index.html", "README.txt"}
        assert archive.read("index.html") == html.read_bytes()
        assert "extract" in archive.read("README.txt").decode().lower()
    payload = read_payload(html)
    assert (
        payload["format"] == "ampl.curation_report" and payload["format_version"] == 1
    )
    assert payload["config"]["page_size"] == 2
    assert len(payload["snapshots"]) == len(run.snapshots)
    for spec, (name, source) in zip(payload["snapshots"], run.snapshots.items()):
        assert spec["name"] == name and spec["id"] == run.snapshot_ids[name]
        assert spec["fingerprint"] == source.fingerprint
        assert spec["roles"] == json.loads(source.columns.json())
        assert [row["id"] for row in spec["rows"]] == list(source.row_ids)
        assert [col["name"] for col in spec["columns"]] == source.data.columns.tolist()
        assert len(spec["rows"]) == len(source)
        assert spec["history"] == [entry.dict() for entry in source.history]
    assert len(payload["edges"]) == sum(
        len(source.lineage) for source in list(run.snapshots.values())[1:]
    )
    assert len(payload["diagnostics"]) == len(run.diagnostics) + len(
        run.input_diagnostics
    )
    assert sum(d["excluded"] is True for d in payload["diagnostics"]) == 2


def test_saved_input_and_cli_do_not_rerun_operations(tmp_path, monkeypatch):
    run = CurationPipeline([("selected", SelectRows([0, 1]))]).run(dataset())
    saved = run.save(tmp_path / "run")
    monkeypatch.setattr(
        SelectRows, "transform", lambda source: pytest.fail("Export ran curation")
    )
    html = report.export_curation_report(saved, tmp_path / "saved.html")
    assert read_payload(html)["run_id"] == run.run_id
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "atomsci.ddm.utils.curation_report",
            str(saved),
            str(tmp_path / "cli.zip"),
            "--title",
            "Shared report",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert str(tmp_path / "cli.zip") in result.stdout
    assert (tmp_path / "cli.zip").is_file()


def test_special_scalars_and_safe_template_embedding(tmp_path):
    text = '</script><img src="https://example.invalid" onerror="window.injected=true">@@SCRIPT@@'
    source = Dataset(
        pd.DataFrame(
            {
                "id": pd.Series([2**64 - 1, 2**64 - 2], dtype="uint64"),
                "smiles": ["CCO", "CCN"],
                "message": [text, "null"],
                "missing": pd.Series([pd.NA, "—"], dtype="string"),
                "float": [float("inf"), float("nan")],
                "boolean": [True, False],
                "date": pd.to_datetime(["2026-01-01T00:00:00.123456789Z", None]),
                "duration": pd.to_timedelta([1, None], unit="ns"),
                "category": pd.Categorical(["A", "B"], ordered=True),
            }
        ),
        DatasetColumns(id_col="id", smiles_col="smiles"),
    )
    run = CurationPipeline([]).run(source)
    output = report.export_curation_report(
        run, tmp_path / "special.html", config={"title": text}
    )
    html = output.read_text()
    payload = read_payload(output)
    first, second = payload["snapshots"][0]["rows"]
    assert first["cells"][0] == ["int", str(2**64 - 1), str(2**64 - 1)]
    assert first["cells"][2][1] == text
    assert first["cells"][3] == ["missing", "—", None]
    assert second["cells"][3] == ["str", "—", "—"]
    assert first["cells"][4][0] == "nonfinite" and second["cells"][4][0] == "missing"
    assert first["cells"][5][2] is True
    assert ".123456789" in first["cells"][6][1]
    assert first["cells"][7][2] == "1"
    assert payload["snapshots"][0]["columns"][-1]["ordered"] is True
    assert text not in html and "\\u003c/script\\u003e" in html
    assert html.count('<script id="report-data"') == 1
    assert "connect-src 'none'" in html and "<script src=" not in html


def test_partial_empty_and_external_provenance(tmp_path):
    source = dataset()
    with pytest.raises(CurationExecutionError) as raised:
        CurationPipeline([("selected", SelectRows([0])), ("failed", Fail())]).run(
            source
        )
    failed = read_payload(
        report.export_curation_report(
            raised.value.partial_run, tmp_path / "failed.html"
        )
    )
    assert failed["status"] == "failed" and failed["failed_step"] == "failed"
    assert len(failed["snapshots"]) == 2
    empty = CurationPipeline([("empty", SelectRows([]))]).run(source)
    payload = read_payload(
        report.export_curation_report(empty, tmp_path / "empty.html")
    )
    assert not payload["snapshots"][-1]["rows"]
    assert len(payload["diagnostics"]) == len(source)
    derived = CurationPipeline([("before", SelectRows([0, 1]))]).run(source).final
    external = read_payload(
        report.export_curation_report(
            CurationPipeline([]).run(derived), tmp_path / "external.html"
        )
    )
    assert len(external["external_parents"]) == 2
    assert external["external_parents"][0]["parent_fingerprint"] == source.fingerprint


@pytest.mark.parametrize(
    "config",
    [
        {"page_size": 0},
        {"page_size": True},
        {"graph_node_limit": 0},
        {"title": 42},
        {"unknown": 1},
    ],
)
def test_config_validation(config):
    with pytest.raises(ValidationError):
        report.CurationReportConfig(**config)


def test_refuse_invalid_outputs_and_cleanup_failed_publication(tmp_path, monkeypatch):
    run = CurationPipeline([]).run(dataset())
    with pytest.raises(report.CurationReportError, match=".html or .zip"):
        report.export_curation_report(run, tmp_path / "data.csv")
    with pytest.raises(report.CurationReportError, match="parent directory"):
        report.export_curation_report(run, tmp_path / "missing" / "report.html")
    existing = report.export_curation_report(run, tmp_path / "exists.html")
    before = existing.read_bytes()
    with pytest.raises(report.CurationReportError, match="already exists"):
        report.export_curation_report(run, existing)
    assert existing.read_bytes() == before

    def broken_link(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(report.os, "link", broken_link)
    with pytest.raises(report.CurationReportError, match="publication failure"):
        report.export_curation_report(run, tmp_path / "failed.zip")
    assert not (tmp_path / "failed.zip").exists()
    assert not list(tmp_path.glob(".ampl-report-*"))


def test_corrupt_saved_run_and_import_isolation(tmp_path):
    root = CurationPipeline([]).run(dataset()).save(tmp_path / "run")
    (root / "snapshots/0000/rows.parquet").write_bytes(b"corrupt")
    with pytest.raises(DatasetArtifactError):
        report.export_curation_report(root, tmp_path / "report.html")
    assert not (tmp_path / "report.html").exists()
    code = """
import logging, sys
root = logging.getLogger()
before = (tuple(root.handlers), root.level)
from atomsci.ddm.utils.curation_report import CurationReportConfig
assert before == (tuple(root.handlers), root.level)
assert not any(name.split('.')[0] in {'deepchem', 'tensorflow', 'torch', 'dgl'} for name in sys.modules)
assert 'atomsci.ddm.pipeline.curation' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
