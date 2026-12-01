"""Optional Chromium tests for offline interaction, visual layout, and parity.

Install Playwright and its browser in an isolated test environment. Set
AMPL_REPORT_BROWSER_REQUIRED=1 to fail rather than skip missing browser tooling.
AMPL_REPORT_SCREENSHOTS optionally retains visual review artifacts.
"""

import os
from pathlib import Path

import pandas as pd
import pytest

from atomsci.ddm.pipeline.curation_pipeline import (
    CurationPipeline,
    CurationRun,
    CurationExecutionError,
)
from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetColumns,
    Derivation,
    RowLineage,
)
from atomsci.ddm.test.unit.test_curation_pipeline import (
    dataset,
    recipe,
    SelectRows,
    Fail,
)
from atomsci.ddm.utils.curation_report import export_curation_report


@pytest.fixture(scope="module")
def browser():
    required = os.environ.get("AMPL_REPORT_BROWSER_REQUIRED") == "1"
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        if required:
            pytest.fail(f"Browser tests require isolated Playwright tooling: {exc}")
        pytest.skip(
            "Playwright is not installed; browser coverage requires isolated tooling"
        )
    with sync_playwright() as driver:
        try:
            instance = driver.chromium.launch(timeout=15000)
        except Exception as exc:
            if required:
                pytest.fail(f"Chromium could not start: {exc}")
            pytest.skip(f"Chromium is unavailable: {exc}")
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(
        viewport={"width": 1600, "height": 1000}, offline=True
    )
    page = context.new_page()
    errors, requests = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.append(request.url))
    page.set_default_timeout(10000)
    yield page
    assert not errors, errors
    assert not any(url.startswith(("http:", "https:")) for url in requests), requests
    context.close()


@pytest.fixture
def opened(page, tmp_path):
    run = recipe().run(dataset())
    output = export_curation_report(
        run, tmp_path / "report.html", config={"page_size": 2}
    )
    page.goto(output.as_uri())
    assert page.locator("#fatal-error").is_hidden()
    return run


def python_trace(run, name, row_id, direction):
    result = getattr(run, direction)(name, row_id)
    return {
        "nodes": [(node.snapshot_id, node.row_id) for node in result.nodes],
        "edges": [
            (
                edge.parent.snapshot_id,
                edge.parent.row_id,
                edge.child.snapshot_id,
                edge.child.row_id,
            )
            for edge in result.edges
        ],
        "reasons": [record.diagnostic.reason for record in result.diagnostics],
        "input_reasons": [record.reason for record in result.input_diagnostics],
        "external": [
            (record.parent_fingerprint, record.parent_row_id)
            for record in result.external_parents
        ],
    }


def browser_trace(page, snapshot, row, direction):
    return page.evaluate(
        """([snapshot, row, direction]) => {
      const app = window.AmplCurationReport, data = app.data;
      const trace = app.trace(snapshot, row, direction);
      return {
        nodes: trace.nodes.map(key => {const [s,r] = key.split(':').map(Number); return [data.snapshots[s].id, data.snapshots[s].rows[r].id];}),
        edges: trace.edges.map(index => {const e=data.edges[index];return [data.snapshots[e[0]].id,data.snapshots[e[0]].rows[e[1]].id,data.snapshots[e[2]].id,data.snapshots[e[2]].rows[e[3]].id];}),
        reasons: trace.diagnostics.map(index=>data.diagnostics[index].reason),
        input_reasons: trace.input_diagnostics.map(index=>data.diagnostics[index].reason),
        external: trace.external_parents.map(record=>[record.parent_fingerprint,record.parent_row_id]),
      };
    }""",
        [snapshot, row, direction],
    )


@pytest.mark.parametrize(
    "snapshot,row,direction",
    [(5, 0, "ancestors"), (0, 2, "descendants"), (0, 4, "descendants")],
)
def test_browser_trace_matches_python(page, opened, snapshot, row, direction):
    names = list(opened.snapshots)
    expected = python_trace(
        opened,
        names[snapshot],
        opened.snapshots[names[snapshot]].row_ids[row],
        direction,
    )
    actual = browser_trace(page, snapshot, row, direction)
    assert actual == {
        name: [list(item) if isinstance(item, tuple) else item for item in items]
        for name, items in expected.items()
    }


def test_filters_sorting_pagination_and_snapshot_state(page, opened):
    from playwright.sync_api import expect

    page.locator('[data-snapshot="0"]').click()
    expect(page.locator("#row-page")).to_have_text("1–2 of 5")
    page.locator("#row-next").click()
    expect(page.locator("#row-page")).to_have_text("3–4 of 5")
    page.locator("#row-search").fill("a")
    expect(page.locator("#row-count")).to_have_text("3 of 5 rows")
    page.locator("#add-filter").click()
    page.get_by_label("Filter 1 comparison", exact=True).select_option("gt")
    page.get_by_label("Filter 1 value", exact=True).fill("11")
    expect(page.locator("#row-count")).to_have_text("2 of 5 rows")
    page.locator("#add-filter").click()
    page.get_by_label("Filter 2 comparison", exact=True).select_option("range")
    page.get_by_label("Filter 2 value", exact=True).fill("11")
    page.get_by_label("Filter 2 upper bound", exact=True).fill("100")
    expect(page.locator("#row-count")).to_have_text("1 of 5 rows")
    page.locator('[data-snapshot="1"]').click()
    page.locator('[data-snapshot="0"]').click()
    expect(page.locator("#row-search")).to_have_value("a")
    expect(page.locator("#row-count")).to_have_text("1 of 5 rows")
    page.locator("#clear-filters").click()
    page.get_by_role("button", name="Sort by value", exact=True).click()
    assert "-1.0" in page.locator("#rows-table tbody tr").first.inner_text()
    page.get_by_role("button", name="Sort by value", exact=True).click()
    assert "100000.0" in page.locator("#rows-table tbody tr").first.inner_text()


def test_message_navigation_and_parent_comparison(page, opened):
    from playwright.sync_api import expect

    page.locator("#messages-tab").click()
    page.locator("#message-step").select_option("filtered")
    page.locator("#message-outcome").select_option("excluded")
    expect(page.locator("#diagnostic-count")).to_have_text("1 of 2 messages")
    reason = page.evaluate(
        "window.AmplCurationReport.data.diagnostics.find(d => d.step === 'filtered').reason"
    )
    page.locator("#message-search").fill(reason[:12])
    page.locator("#messages-table").get_by_role(
        "button", name="Trace", exact=True
    ).click()
    expect(page.locator("#focus-title")).to_have_text("Lineage · a")
    assert page.evaluate("window.AmplCurationReport.getState().selected") == "3:2"
    expect(page.locator(".graph-card.excluded")).to_have_count(1)
    expect(page.locator('#inspector [data-highlighted="true"]')).to_have_count(1)
    page.locator("#message-origin").select_option("input")
    expect(page.locator("#messages-table")).to_contain_text("No messages match")
    aggregate_row = opened.final.data["id"].tolist().index("a")
    page.evaluate("row => window.AmplCurationReport.selectRow(5, row)", aggregate_row)
    selector = page.get_by_label("Compare with contributor", exact=True)
    assert selector.locator("option").count() == 2
    expect(page.locator("#inspector")).to_contain_text("2 direct contributors")
    expect(page.locator("#inspector .comparison")).not_to_have_count(0)
    selector.select_option(index=1)
    expect(page.locator("#inspector .before").first).to_contain_text("Before:")


def test_keyboard_selection_filtered_sample_and_layout(page, opened):
    from playwright.sync_api import expect

    page.locator("#row-search").fill("no-such-sample")
    expect(page.locator("#rows-table")).to_contain_text("No rows match")
    expect(page.locator("#selected-caption")).to_have_text(
        "Selected sample is outside active filters"
    )
    page.locator("#fit-graph").click()
    card = page.locator(".graph-card").first
    card.focus()
    card.press("Enter")
    expect(page.locator("#focus-title")).to_have_text("Lineage · a")
    assert page.locator(".graph-card.selected").count() == 1
    page.locator("#rows-tab").focus()
    page.locator("#rows-tab").press("ArrowRight")
    expect(page.locator("#messages-tab")).to_be_focused()
    page.locator("#fit-graph").click()
    boxes = page.locator(".graph-card rect").evaluate_all(
        "nodes => nodes.map(node => {const b=node.getBoundingClientRect(); return {x:b.x,y:b.y,width:b.width,height:b.height};})"
    )
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            assert (
                left["x"] + left["width"] <= right["x"] + 1
                or right["x"] + right["width"] <= left["x"] + 1
                or left["y"] + left["height"] <= right["y"] + 1
                or right["y"] + right["height"] <= left["y"] + 1
            )
    screenshot_dir = os.environ.get("AMPL_REPORT_SCREENSHOTS")
    if screenshot_dir:
        aggregate_row = opened.final.data["id"].tolist().index("a")
        page.evaluate(
            "row => window.AmplCurationReport.selectRow(5, row)", aggregate_row
        )
        page.locator("#fit-graph").click()
        path = Path(screenshot_dir)
        path.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path / "desktop.png"), full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#fit-graph").click()
    assert page.locator(".graph-card rect").first.bounding_box()["width"] >= 120
    assert page.evaluate(
        "document.documentElement.scrollWidth <= window.innerWidth + 1"
    )
    if screenshot_dir:
        page.screenshot(path=str(Path(screenshot_dir) / "narrow.png"), full_page=True)


def test_large_integer_missing_values_and_injection(page, tmp_path):
    source = Dataset(
        pd.DataFrame(
            {
                "id": pd.Series([2**64 - 1, 2**64 - 2], dtype="uint64"),
                "smiles": ["CCO", "CCN"],
                "text": [
                    '</script><img src="https://example.invalid" onerror="window.injected=true">',
                    "null",
                ],
                "nullable": pd.Series([pd.NA, "null"], dtype="string"),
            }
        ),
        DatasetColumns(id_col="id", smiles_col="smiles"),
    )
    path = export_curation_report(
        CurationPipeline([]).run(source), tmp_path / "special.html"
    )
    page.goto(path.as_uri())
    page.locator("#add-filter").click()
    page.get_by_label("Filter 1 column", exact=True).select_option("0")
    page.get_by_label("Filter 1 comparison", exact=True).select_option("gt")
    page.get_by_label("Filter 1 value", exact=True).fill(str(2**64 - 2))
    assert page.locator("#row-count").inner_text() == "1 of 2 rows"
    assert str(2**64 - 1) in page.locator("#rows-table").inner_text()
    page.locator("#clear-filters").click()
    page.locator("#add-filter").click()
    page.get_by_label("Filter 1 column", exact=True).select_option("3")
    page.get_by_label("Filter 1 comparison", exact=True).select_option("missing")
    assert page.locator("#row-count").inner_text() == "1 of 2 rows"
    assert page.evaluate("window.injected") is None
    assert page.locator("img").count() == 0
    assert (
        page.evaluate(
            "window.AmplCurationReport.compareCell(['datetime','later text','100'], ['datetime','earlier text','200'])"
        )
        == -1
    )


def test_equal_content_and_external_parent_boundaries(page, tmp_path):
    source = dataset()
    derived = CurationPipeline([("before", SelectRows([0, 1]))]).run(source).final
    run = CurationPipeline(
        [("first", SelectRows([0, 1])), ("second", SelectRows([0, 1]))]
    ).run(derived)
    path = export_curation_report(run, tmp_path / "equal.html")
    page.goto(path.as_uri())
    result = browser_trace(page, 2, 0, "ancestors")
    assert len(result["nodes"]) == 3 and len({node[0] for node in result["nodes"]}) == 3
    assert result["external"] == [[source.fingerprint, source.row_ids[0]]]
    assert "earlier parent references" in page.locator("#graph-note").inner_text()


@pytest.mark.parametrize("kind", ["empty_input", "empty_output", "failed"])
def test_empty_and_failed_run_views(page, tmp_path, kind):
    source = dataset()
    if kind == "empty_input":
        source = Dataset(source.data.iloc[:0], source.columns)
        run = CurationPipeline([]).run(source)
    elif kind == "empty_output":
        run = CurationPipeline([("empty", SelectRows([]))]).run(source)
    else:
        with pytest.raises(CurationExecutionError) as raised:
            CurationPipeline([("broken", Fail())]).run(source)
        run = raised.value.partial_run
    page.goto(export_curation_report(run, tmp_path / "run.html").as_uri())
    assert page.locator("#fatal-error").is_hidden()
    if kind == "failed":
        assert page.locator("#run-status").inner_text() == "PARTIAL RUN"
        assert "broken" in page.locator("#failed-step").inner_text()
    else:
        page.locator(f'[data-snapshot="{len(run.snapshots) - 1}"]').click()
        assert "no active rows" in page.locator("#rows-table").inner_text()


def test_diagnostic_outside_saved_input(page, tmp_path):
    frame = dataset().data
    frame.loc[0, "id"] = None
    source = Dataset(frame, dataset().columns)
    derived = CurationPipeline([("before", SelectRows([1]))]).run(source).final
    run = CurationPipeline([]).run(derived)
    page.goto(export_curation_report(run, tmp_path / "external.html").as_uri())
    page.locator("#messages-tab").click()
    page.locator("#messages-table").get_by_role(
        "button", name="Details", exact=True
    ).first.click()
    assert "outside the saved input" in page.locator("#inspector").inner_text()


def test_hundred_thousand_rows_and_bounded_large_merge(page, tmp_path):
    # Prepared synthetic results avoid executing an unrelated scientific algorithm.
    source = Dataset(
        pd.DataFrame(
            {
                "id": [f"sample-{index}" for index in range(99999)],
                "smiles": ["CCO"] * 99999,
                "value": list(range(99999)),
            }
        ),
        DatasetColumns(id_col="id", smiles_col="smiles", response_cols=("value",)),
    )
    aggregate = Dataset(
        pd.DataFrame({"id": ["aggregate"], "smiles": ["CCO"], "value": [49999.0]}),
        source.columns,
        row_ids=("aggregate-row",),
        history=(
            Derivation(
                parent_fingerprint=source.fingerprint, operation="synthetic_merge"
            ),
        ),
        lineage=[
            RowLineage(
                row_id="aggregate-row",
                parent_fingerprint=source.fingerprint,
                parent_row_id=row,
            )
            for row in source.row_ids
        ],
    )
    run = CurationRun(
        source,
        [{"name": "merged", "operation": "synthetic_merge", "configuration": {}}],
        [("merged", aggregate)],
    )
    path = export_curation_report(run, tmp_path / "large.html")
    page.goto(path.as_uri(), timeout=60000)
    assert page.locator("#fatal-error").is_hidden()
    assert page.locator(".graph-card").count() == 200
    assert page.locator("#inspector select option").count() == 50
    assert page.locator("#trace-table tbody tr").count() == 50
    assert page.locator("#show-more").is_visible()
    page.locator("#show-more").click()
    assert page.locator(".graph-card").count() == 400
    page.locator('[data-snapshot="0"]').click()
    page.locator("#row-search").fill("sample-99998")
    from playwright.sync_api import expect

    expect(page.locator("#row-count")).to_have_text("1 of 99,999 rows")
    assert page.locator("#rows-table tbody tr").count() == 1
    assert (
        len(page.evaluate("window.AmplCurationReport.trace(1,0,'ancestors').nodes"))
        == 100000
    )
