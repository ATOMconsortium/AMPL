/* Offline report controller. Graph identity is snapshot occurrence + row index;
   original UUIDs remain in the payload and inspector. No network APIs are used. */
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const element = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const clear = node => node.replaceChildren();
  const number = value => value.toLocaleString("en-US");
  const short = (text, length = 23) => text.length > length ? text.slice(0, length - 1) + "…" : text;
  const key = (snapshot, row) => `${snapshot}:${row}`;
  const address = value => value.split(":").map(Number);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const svgElement = (tag, attributes = {}, text) => {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
    if (text !== undefined) node.textContent = text;
    return node;
  };

  try {
    const data = JSON.parse($("report-data").textContent);
    if (data.format !== "ampl.curation_report" || data.format_version !== 1 || !data.snapshots.length) {
      throw new Error("Unsupported or incomplete curation report.");
    }
    const snapshots = data.snapshots;
    const pageSize = data.config.page_size;
    const up = new Map(), down = new Map(), diagnosticIndex = new Map();
    const append = (map, id, value) => {
      if (!map.has(id)) map.set(id, []);
      map.get(id).push(value);
    };
    data.edges.forEach((edge, index) => {
      append(down, key(edge[0], edge[1]), index);
      append(up, key(edge[2], edge[3]), index);
    });
    data.diagnostics.forEach((diagnostic, index) => {
      if (diagnostic.row !== null) append(diagnosticIndex, key(diagnostic.snapshot, diagnostic.row), index);
    });
    const viewStates = snapshots.map(() => ({search: "", filters: [], sort: null, direction: 1, page: 0, results: null}));
    const state = {
      active: snapshots.length - 1, selected: null, highlightedDiagnostic: null,
      view: "rows", trace: null, tracePage: 0, graphLimit: data.config.graph_node_limit,
      zoom: 1, messagePage: 0, messageResults: [],
    };

    // Decimal comparisons keep uint64/int64 identifiers exact, including bounds
    // expressed with decimals or exponents. Missing and nonfinite cells are tagged.
    function decimal(text) {
      const match = /^([+-]?)(\d*)(?:\.(\d*))?(?:e([+-]?\d+))?$/i.exec(String(text).trim());
      if (!match || !(match[2] || match[3]) || String(text).length > 1000) return null;
      const exponent = Number(match[4] || 0);
      if (!Number.isSafeInteger(exponent) || Math.abs(exponent) > 400) return null;
      const digits = (match[2] || "") + (match[3] || "");
      return [BigInt((match[1] === "-" ? "-" : "") + digits), (match[3] || "").length - exponent];
    }
    function compareDecimal(a, b) {
      const scale = Math.max(a[1], b[1]);
      const left = a[0] * 10n ** BigInt(scale - a[1]);
      const right = b[0] * 10n ** BigInt(scale - b[1]);
      return left < right ? -1 : left > right ? 1 : 0;
    }
    function compareCell(a, b) {
      if (a[0] === "missing" || b[0] === "missing") {
        return a[0] === b[0] ? 0 : a[0] === "missing" ? 1 : -1;
      }
      const numeric = cell => ["int", "float", "nonfinite"].includes(cell[0]);
      if (numeric(a) && numeric(b)) {
        if (a[0] === "nonfinite" || b[0] === "nonfinite") {
          const rank = cell => cell[0] === "nonfinite" ? (cell[2][0] === "-" ? -1 : 1) : 0;
          return Math.sign(rank(a) - rank(b));
        }
        return compareDecimal(decimal(a[2]), decimal(b[2]));
      }
      if (["datetime", "timedelta"].includes(a[0]) && a[0] === b[0]) {
        return compareDecimal(decimal(a[2]), decimal(b[2]));
      }
      return a[1].localeCompare(b[1], "en", {sensitivity: "variant"});
    }
    function matchFilter(cell, filter) {
      if (filter.op === "missing") return cell[0] === "missing";
      if (filter.op === "notmissing") return cell[0] !== "missing";
      if (cell[0] === "missing") return false;
      if (filter.op === "contains") return cell[1].toLowerCase().includes(filter.value.toLowerCase());
      if (filter.op === "exact") return cell[1] === filter.value;
      if (!["int", "float", "nonfinite"].includes(cell[0])) return false;
      const compareBound = bound => cell[0] === "nonfinite"
        ? (cell[2][0] === "-" ? -1 : 1) : compareDecimal(decimal(cell[2]), decimal(bound));
      const comparison = compareBound(filter.value);
      return ({gt: () => comparison > 0, gte: () => comparison >= 0,
        lt: () => comparison < 0, lte: () => comparison <= 0,
        range: () => comparison >= 0 && compareBound(filter.upper) <= 0})[filter.op]();
    }
    function filterError(filters) {
      for (const filter of filters) {
        if (!["contains", "exact", "missing", "notmissing"].includes(filter.op)) {
          if (!decimal(filter.value) || (filter.op === "range" && !decimal(filter.upper))) {
            return "Enter a finite number for every numeric filter. Decimal and exponent notation are supported.";
          }
          if (filter.op === "range" && compareDecimal(decimal(filter.value), decimal(filter.upper)) > 0) {
            return "The lower range bound must not exceed the upper bound.";
          }
        }
      }
      return "";
    }
    function filteredRows(snapshotIndex, options = viewStates[snapshotIndex]) {
      if (filterError(options.filters)) return [];
      const query = options.search.toLowerCase();
      const rows = snapshots[snapshotIndex].rows;
      const result = [];
      rows.forEach((row, index) => {
        if (query && !row.cells.some(cell => cell[0] !== "missing" && cell[1].toLowerCase().includes(query))) return;
        if (options.filters.every(filter => matchFilter(row.cells[filter.column], filter))) result.push(index);
      });
      const column = options.sort !== null ? snapshots[snapshotIndex].columns[options.sort] : null;
      const categoryRanks = column && column.ordered ? new Map(column.categories.map((cell, index) => [JSON.stringify(cell), index])) : null;
      if (options.sort !== null) result.sort((left, right) => {
        const a = rows[left].cells[options.sort], b = rows[right].cells[options.sort];
        const missing = a[0] === "missing" || b[0] === "missing";
        const comparison = categoryRanks && !missing
          ? categoryRanks.get(JSON.stringify(a)) - categoryRanks.get(JSON.stringify(b)) : compareCell(a, b);
        return comparison * (missing ? 1 : options.direction) || left - right;
      });
      return result;
    }
    function currentResults() {
      const options = viewStates[state.active];
      if (options.results === null) options.results = filteredRows(state.active);
      return options.results;
    }
    function invalidateRows() {
      const options = viewStates[state.active];
      options.results = null;
      options.page = 0;
      renderRows();
    }

    function trace(snapshotIndex, rowIndex, direction = "both") {
      const root = key(snapshotIndex, rowIndex), nodes = new Set([root]), edges = new Set();
      const walk = backwards => {
        const visited = new Set([root]), pending = [root], adjacency = backwards ? up : down;
        while (pending.length) {
          const current = pending.pop();
          for (const edgeIndex of adjacency.get(current) || []) {
            edges.add(edgeIndex);
            const edge = data.edges[edgeIndex];
            const other = backwards ? key(edge[0], edge[1]) : key(edge[2], edge[3]);
            nodes.add(other);
            if (!visited.has(other)) {visited.add(other); pending.push(other);}
          }
        }
      };
      if (direction !== "descendants") walk(true);
      if (direction !== "ancestors") walk(false);
      const diagnostics = [], inputDiagnostics = [];
      nodes.forEach(node => (diagnosticIndex.get(node) || []).forEach(index => {
        (data.diagnostics[index].origin === "input" ? inputDiagnostics : diagnostics).push(index);
      }));
      return {
        nodes: [...nodes].sort((a, b) => {const x = address(a), y = address(b); return x[0] - y[0] || x[1] - y[1];}),
        edges: [...edges].sort((a, b) => a - b), diagnostics: diagnostics.sort((a, b) => a - b),
        input_diagnostics: inputDiagnostics.sort((a, b) => a - b),
        external_parents: data.external_parents.filter(parent => nodes.has(key(0, parent.row))).map(parent => ({...parent})),
      };
    }
    function sampleLabel(snapshotIndex, rowIndex) {
      const snapshot = snapshots[snapshotIndex];
      const idColumn = snapshot.columns.findIndex(column => column.role === "Compound ID");
      const cell = snapshot.rows[rowIndex].cells[idColumn];
      return cell[0] === "missing" ? "Missing compound ID" : cell[1];
    }
    function responseLabel(snapshotIndex, rowIndex) {
      const snapshot = snapshots[snapshotIndex];
      const index = snapshot.columns.findIndex(column => column.role === "Response");
      if (index < 0) return "Unlabeled sample";
      const value = snapshot.rows[rowIndex].cells[index];
      const label = value[0] === "float" ? String(Number(value[2].toPrecision(6))) : value[1];
      return `${snapshot.columns[index].name}: ${label}`;
    }
    function empty(node, heading, explanation) {
      clear(node);
      const message = element("div", undefined, "empty-state");
      message.append(element("strong", heading), element("span", explanation));
      node.append(message);
    }
    function selectRow(snapshotIndex, rowIndex, diagnostic = null) {
      if (!snapshots[snapshotIndex] || !snapshots[snapshotIndex].rows[rowIndex]) return;
      state.active = snapshotIndex;
      state.selected = key(snapshotIndex, rowIndex);
      state.highlightedDiagnostic = diagnostic;
      state.trace = trace(snapshotIndex, rowIndex);
      state.traceEdgeSet = new Set(state.trace.edges);
      state.tracePage = 0;
      state.graphLimit = data.config.graph_node_limit;
      state.zoom = 1;
      const position = currentResults().indexOf(rowIndex);
      if (position >= 0) viewStates[state.active].page = Math.floor(position / pageSize);
      renderNavigation(); renderFilterControls(); renderRows(); renderFocus();
    }
    function selectDiagnostic(index) {
      const diagnostic = data.diagnostics[index];
      if (diagnostic.row !== null) {
        selectRow(diagnostic.snapshot, diagnostic.row, index);
      } else {
        empty($("inspector"), "Row outside the saved input", "This diagnostic refers to earlier provenance. Its row is not available in this run.");
        appendDiagnostic($("inspector"), index);
      }
      document.querySelector(".focus-section").scrollIntoView({block: "start"});
    }
    function setSnapshot(index) {
      state.active = index;
      renderNavigation(); renderFilterControls(); renderRows();
      // Changing a snapshot does not discard the sample under investigation.
    }
    function renderNavigation() {
      clear($("snapshot-nav"));
      snapshots.forEach((snapshot, index) => {
        const button = element("button", undefined, "snapshot-button" + (state.active === index ? " active" : ""));
        button.setAttribute("aria-current", state.active === index ? "step" : "false");
        button.dataset.snapshot = index;
        button.append(element("span", String(index + 1).padStart(2, "0"), "step-number"));
        const label = element("span", snapshot.name, "snapshot-label");
        label.append(element("small", `${number(snapshot.rows.length)} rows`));
        const excluded = data.diagnostics.filter(d => d.output_snapshot === index && d.excluded).length;
        if (excluded) label.append(element("small", `${number(excluded)} exclusions`, "exclusion-count"));
        button.append(label);
        button.onclick = () => setSnapshot(index);
        $("snapshot-nav").append(button);
      });
    }

    const textOps = [["contains", "Contains text"], ["exact", "Equals exactly"]];
    const numericOps = [["gt", "Greater than"], ["gte", "At least"], ["lt", "Less than"], ["lte", "At most"], ["range", "Between (inclusive)"]];
    function addOption(select, value, label) {
      const option = element("option", label); option.value = value; select.append(option);
    }
    function renderFilterControls() {
      const options = viewStates[state.active], snapshot = snapshots[state.active];
      $("row-search").value = options.search;
      clear($("column-filters"));
      options.filters.forEach((filter, index) => {
        const row = element("div", undefined, "filter-row");
        const column = element("select"); column.setAttribute("aria-label", `Filter ${index + 1} column`);
        snapshot.columns.forEach((spec, position) => addOption(column, position, spec.name));
        column.value = filter.column;
        const operator = element("select"); operator.setAttribute("aria-label", `Filter ${index + 1} comparison`);
        const operators = [...textOps, ...(snapshot.columns[filter.column].numeric ? numericOps : []), ["missing", "Is missing"], ["notmissing", "Is not missing"]];
        operators.forEach(([value, label]) => addOption(operator, value, label));
        if (!operators.some(([value]) => value === filter.op)) filter.op = "contains";
        operator.value = filter.op;
        row.append(column, operator);
        if (!["missing", "notmissing"].includes(filter.op)) {
          const input = element("input"); input.value = filter.value;
          input.placeholder = filter.op === "range" ? "Lower bound" : "Value";
          input.setAttribute("aria-label", `Filter ${index + 1} value`);
          input.oninput = () => {filter.value = input.value; invalidateRows();};
          row.append(input);
          if (filter.op === "range") {
            const upper = element("input"); upper.value = filter.upper;
            upper.placeholder = "Upper bound"; upper.setAttribute("aria-label", `Filter ${index + 1} upper bound`);
            upper.oninput = () => {filter.upper = upper.value; invalidateRows();};
            row.append(upper);
          }
        }
        const remove = element("button", "Remove"); remove.setAttribute("aria-label", `Remove filter ${index + 1}`);
        remove.onclick = () => {options.filters.splice(index, 1); renderFilterControls(); invalidateRows();};
        column.onchange = () => {filter.column = Number(column.value); renderFilterControls(); invalidateRows();};
        operator.onchange = () => {filter.op = operator.value; renderFilterControls(); invalidateRows();};
        row.append(remove); $("column-filters").append(row);
      });
    }
    function pageRange(length, page) {
      const last = Math.max(0, Math.ceil(length / pageSize) - 1);
      const current = Math.min(page, last), start = current * pageSize;
      return {page: current, start, end: Math.min(start + pageSize, length), last};
    }
    function pageText(range, length) {
      return length ? `${number(range.start + 1)}–${number(range.end)} of ${number(length)}` : "0 results";
    }
    function renderRows() {
      const snapshot = snapshots[state.active], options = viewStates[state.active];
      const error = filterError(options.filters);
      $("filter-error").hidden = !error; $("filter-error").textContent = error;
      const results = currentResults(), range = pageRange(results.length, options.page);
      options.page = range.page;
      $("active-snapshot-name").textContent = snapshot.name;
      $("row-count").textContent = `${number(results.length)} of ${number(snapshot.rows.length)} rows`;
      $("row-page").textContent = pageText(range, results.length);
      $("row-prev").disabled = !range.page; $("row-next").disabled = range.page === range.last;
      if (state.selected) {
        const [selectedSnapshot, selectedRow] = address(state.selected);
        $("selected-caption").textContent = selectedSnapshot !== state.active
          ? `Inspecting ${sampleLabel(selectedSnapshot, selectedRow)} in ${snapshots[selectedSnapshot].name}`
          : results.includes(selectedRow) ? "Selected sample stays in focus" : "Selected sample is outside active filters";
      } else $("selected-caption").textContent = "Select Trace to follow a sample";
      if (!results.length) {
        empty($("rows-table"), snapshot.rows.length ? "No rows match these filters" : "This snapshot has no active rows",
          snapshot.rows.length ? "Adjust or reset the filters. The selected sample remains available above." : "Earlier snapshots and exclusion messages are still available.");
        return;
      }
      clear($("rows-table"));
      const table = element("table"), head = element("thead"), header = element("tr");
      header.append(element("th", "Sample"));
      snapshot.columns.forEach((column, index) => {
        const cell = element("th"), sort = element("button", column.name + (options.sort === index ? options.direction === 1 ? " ↑" : " ↓" : ""));
        cell.setAttribute("aria-sort", options.sort === index ? options.direction === 1 ? "ascending" : "descending" : "none");
        sort.setAttribute("aria-label", `Sort by ${column.name}`);
        sort.dataset.column = index;
        sort.onclick = () => {
          options.direction = options.sort === index ? -options.direction : 1;
          options.sort = index; invalidateRows();
          $("rows-table").querySelector(`button[data-column="${index}"]`).focus();
        };
        cell.append(sort, element("small", `${column.role} · ${column.dtype}`)); header.append(cell);
      });
      head.append(header); table.append(head);
      const body = element("tbody");
      results.slice(range.start, range.end).forEach(rowIndex => {
        const row = snapshot.rows[rowIndex], tr = element("tr");
        tr.dataset.rowId = row.id;
        if (state.selected === key(state.active, rowIndex)) tr.className = "selected";
        const action = element("td"), button = element("button", "Trace", "row-link");
        button.setAttribute("aria-label", `Trace ${sampleLabel(state.active, rowIndex)}, snapshot row ${rowIndex + 1}`);
        const snapshotIndex = state.active;
        button.onclick = () => {selectRow(snapshotIndex, rowIndex); document.querySelector(".focus-section").scrollIntoView({block: "start"});};
        action.append(button, element("span", `  ${rowIndex + 1}`, "row-index")); tr.append(action);
        row.cells.forEach(value => {
          const td = element("td", value[1], value[0] === "missing" ? "missing" : undefined);
          td.title = value[0] === "missing" ? "Missing value" : value[1]; tr.append(td);
        });
        body.append(tr);
      });
      table.append(body); $("rows-table").append(table);
    }

    function appendDiagnostic(parent, index) {
      const diagnostic = data.diagnostics[index];
      const card = element("div", undefined, "diagnostic-card" + (diagnostic.excluded ? " excluded" : ""));
      if (state.highlightedDiagnostic === index) card.setAttribute("data-highlighted", "true");
      card.append(element("strong", `${diagnostic.step} · ${diagnostic.excluded ? "Excluded" : diagnostic.origin === "input" ? "Input diagnostic" : "Retained diagnostic"}`), element("div", diagnostic.reason));
      const stage = element("small", `Stage: ${diagnostic.stage}`); card.append(stage);
      if (diagnostic.row === null) card.append(element("div", "Referenced row is outside the saved input."));
      else {
        const button = element("button", "Inspect message origin"); button.onclick = () => selectDiagnostic(index); card.append(button);
      }
      parent.append(card);
    }
    function valueList(snapshotIndex, rowIndex, primaryOnly) {
      const snapshot = snapshots[snapshotIndex], list = element("dl", undefined, "value-list");
      snapshot.columns.forEach((column, index) => {
        if (primaryOnly && !["Compound ID", "Supplied SMILES", "Response"].includes(column.role)) return;
        const value = snapshot.rows[rowIndex].cells[index];
        const term = element("dt", `${column.name} · ${column.role}`), detail = element("dd", value[1]);
        if (column.role === "Supplied SMILES") detail.className = "smiles-value";
        if (value[0] === "missing") detail.title = "Missing value";
        list.append(term, detail);
      });
      return list;
    }
    function renderComparison(parent, snapshotIndex, rowIndex, edgeIndex) {
      clear(parent);
      const edge = data.edges[edgeIndex], before = snapshots[edge[0]], after = snapshots[snapshotIndex];
      const oldValues = new Map(before.columns.map((column, index) => [column.name, before.rows[edge[1]].cells[index]]));
      const newValues = new Map(after.columns.map((column, index) => [column.name, after.rows[rowIndex].cells[index]]));
      const names = [...new Set([...oldValues.keys(), ...newValues.keys()])];
      const oldColumns = new Map(before.columns.map(column => [column.name, column]));
      const newColumns = new Map(after.columns.map(column => [column.name, column]));
      const priority = name => {
        const roles = [oldColumns.get(name)?.role, newColumns.get(name)?.role];
        return roles.includes("Response") ? 0 : roles.some(role => ["Compound ID", "Supplied SMILES", "Molecular identity"].includes(role)) ? 1 : roles.includes("Feature") ? 2 : 3;
      };
      names.sort((a, b) => priority(a) - priority(b));
      let count = 0;
      names.forEach(name => {
        const oldValue = oldValues.get(name), newValue = newValues.get(name);
        const oldColumn = oldColumns.get(name), newColumn = newColumns.get(name);
        const metadataChanged = oldColumn && newColumn && (oldColumn.role !== newColumn.role || oldColumn.dtype !== newColumn.dtype);
        if (JSON.stringify(oldValue) === JSON.stringify(newValue) && !metadataChanged) return;
        count++;
        const item = element("div", undefined, "comparison"), label = element("strong", name);
        label.append(element("span", !oldValue ? "Added" : !newValue ? "Dropped" : "Changed", "change-tag"));
        item.append(label, element("div", `Before: ${oldValue ? oldValue[1] : "Column absent"}`, "before"), element("div", `After: ${newValue ? newValue[1] : "Column absent"}`, "after"));
        if (metadataChanged) item.append(element("div", `${oldColumn.role} / ${oldColumn.dtype} → ${newColumn.role} / ${newColumn.dtype}`, "muted"));
        parent.append(item);
      });
      if (!count) parent.append(element("p", "Values, roles, and dtypes are unchanged from this contributor.", "muted"));
    }
    function renderInspector() {
      const panel = $("inspector"); clear(panel);
      if (!state.selected) {empty(panel, "Select a sample", "Choose a row in any snapshot to inspect its history."); return;}
      const [snapshotIndex, rowIndex] = address(state.selected), snapshot = snapshots[snapshotIndex], row = snapshot.rows[rowIndex];
      panel.append(element("div", "SAMPLE INSPECTOR", "eyebrow"), element("h2", sampleLabel(snapshotIndex, rowIndex)),
        element("p", `${snapshot.name} · Snapshot row ${rowIndex + 1}`, "sample-context"), element("div", row.id, "row-identity"), valueList(snapshotIndex, rowIndex, true));
      const values = element("details"), valuesSummary = element("summary", `All ${snapshot.columns.length} column values`);
      values.append(valuesSummary, valueList(snapshotIndex, rowIndex, false)); panel.append(values);
      const incoming = up.get(state.selected) || [];
      panel.append(element("div", "PARENT COMPARISON", "section-label"));
      if (incoming.length) {
        const explanation = element("p", incoming.length > 1 ? `${number(incoming.length)} direct contributors. Compare against one contributor at a time.` : "Compare against the immediately preceding snapshot.", "muted");
        panel.append(explanation);
        const selector = element("select"); selector.setAttribute("aria-label", "Compare with contributor");
        panel.append(selector);
        const comparison = element("div");
        selector.onchange = () => renderComparison(comparison, snapshotIndex, rowIndex, Number(selector.value));
        const contributorPager = element("div", undefined, "pager");
        const previous = element("button", "Previous"), next = element("button", "Next"), caption = element("span");
        let contributorPage = 0;
        function renderContributors() {
          const range = pageRange(incoming.length, contributorPage);
          clear(selector);
          incoming.slice(range.start, range.end).forEach(edgeIndex => {
            const edge = data.edges[edgeIndex];
            addOption(selector, edgeIndex, `${sampleLabel(edge[0], edge[1])} · Row ${edge[1] + 1} · ${snapshots[edge[0]].name}`);
          });
          caption.textContent = pageText(range, incoming.length);
          previous.disabled = !range.page; next.disabled = range.page === range.last;
          renderComparison(comparison, snapshotIndex, rowIndex, incoming[range.start]);
        }
        previous.onclick = () => {contributorPage--; renderContributors();};
        next.onclick = () => {contributorPage++; renderContributors();};
        contributorPager.append(previous, caption, next);
        if (incoming.length > pageSize) panel.append(contributorPager);
        panel.append(comparison); renderContributors();
      } else panel.append(element("p", snapshotIndex === 0 ? "Run input. Any earlier contributor references are external to this report." : "No direct contributors are available.", "muted"));
      const relevant = [...new Set([...(diagnosticIndex.get(state.selected) || []), ...state.trace.diagnostics, ...state.trace.input_diagnostics])];
      panel.append(element("div", `RECORDED MESSAGES · ${number(relevant.length)}`, "section-label"));
      const messageList = element("div"); panel.append(messageList);
      let inspectorMessagePage = 0;
      const messagePager = element("div", undefined, "pager"), previousMessage = element("button", "Previous"), nextMessage = element("button", "Next"), messageCaption = element("span");
      function renderInspectorMessages() {
        const range = pageRange(relevant.length, inspectorMessagePage); clear(messageList);
        relevant.slice(range.start, range.end).forEach(index => appendDiagnostic(messageList, index));
        previousMessage.disabled = !range.page; nextMessage.disabled = range.page === range.last;
        messageCaption.textContent = pageText(range, relevant.length);
      }
      previousMessage.onclick = () => {inspectorMessagePage--; renderInspectorMessages();};
      nextMessage.onclick = () => {inspectorMessagePage++; renderInspectorMessages();};
      messagePager.append(previousMessage, messageCaption, nextMessage);
      if (relevant.length > pageSize) panel.append(messagePager);
      renderInspectorMessages();
      if (!relevant.length) panel.append(element("p", "No recorded diagnostics on this sample's path.", "muted"));
      if (state.trace.external_parents.length) {
        const external = element("details"); external.append(element("summary", `${state.trace.external_parents.length} external parent references`));
        const references = element("div"), controls = element("div", undefined, "pager");
        const previous = element("button", "Previous"), next = element("button", "Next"), caption = element("span");
        let externalPage = 0;
        function renderExternalParents() {
          const range = pageRange(state.trace.external_parents.length, externalPage); clear(references);
          state.trace.external_parents.slice(range.start, range.end).forEach(reference => references.append(element("pre", JSON.stringify(reference, null, 2), "metadata-pre")));
          previous.disabled = !range.page; next.disabled = range.page === range.last;
          caption.textContent = pageText(range, state.trace.external_parents.length);
        }
        previous.onclick = () => {externalPage--; renderExternalParents();}; next.onclick = () => {externalPage++; renderExternalParents();};
        controls.append(previous, caption, next); renderExternalParents();
        external.append(references, controls);
        panel.append(external);
      }
      const metadata = element("details"); metadata.append(element("summary", "Operation and snapshot metadata"));
      metadata.append(element("pre", JSON.stringify({snapshot_id: snapshot.id, fingerprint: snapshot.fingerprint,
        operation: snapshot.history[snapshot.history.length - 1] || null, roles: snapshot.roles, provenance: snapshot.provenance}, null, 2), "metadata-pre"));
      panel.append(metadata);
    }

    let graphDimensions = {width: 600, height: 366};
    function activateSvg(group, handler) {
      group.setAttribute("tabindex", "0"); group.setAttribute("role", "button");
      group.onclick = handler;
      group.onkeydown = event => {if (["Enter", " "].includes(event.key)) {event.preventDefault(); handler();}};
    }
    function graphCard(svg, item, x, y) {
      const isDiagnostic = item.type === "diagnostic";
      const group = svgElement("g", {transform: `translate(${x},${y})`, class: `graph-card${isDiagnostic ? " excluded" : item.key === state.selected ? " selected" : ""}`});
      const label = isDiagnostic ? "Excluded" : sampleLabel(item.snapshot, item.row);
      const subtitle = isDiagnostic ? data.diagnostics[item.index].reason : responseLabel(item.snapshot, item.row);
      group.setAttribute("aria-label", isDiagnostic ? `Excluded in ${snapshots[item.snapshot].name}: ${subtitle}` : `${label}, ${snapshots[item.snapshot].name}, ${subtitle}`);
      group.append(svgElement("title", {}, isDiagnostic ? subtitle : `${label}\n${snapshots[item.snapshot].name}\n${subtitle}\n${snapshots[item.snapshot].rows[item.row].id}`));
      group.append(svgElement("rect", {width: 160, height: 70, rx: 8}));
      group.append(svgElement("text", {x: 12, y: 20, class: "card-label"}, short(label, 22)));
      group.append(svgElement("text", {x: 12, y: 38, class: "card-value"}, short(subtitle, 26)));
      let footer = isDiagnostic ? "Inspect exclusion reason →" : `Row ${item.row + 1} · ${snapshots[item.snapshot].rows[item.row].id.slice(0, 10)}`;
      if (!isDiagnostic && (up.get(item.key) || []).length > 1) {
        const incoming = up.get(item.key), traced = state.traceEdgeSet;
        const shown = incoming.filter(index => traced.has(index)).length;
        footer = shown < incoming.length ? `${number(shown)} of ${number(incoming.length)} contributor paths` : `${number(incoming.length)} contributors · select to explore`;
      }
      group.append(svgElement("text", {x: 12, y: 55, class: "card-id"}, short(footer, 32)));
      activateSvg(group, () => isDiagnostic ? selectDiagnostic(item.index) : selectRow(item.snapshot, item.row));
      svg.append(group);
    }
    function renderGraph() {
      const canvas = $("graph-canvas"); clear(canvas);
      if (!state.selected) {empty(canvas, "Every sample has a story", "Select Trace beside a snapshot row to follow its contributors and outcomes."); return;}
      const current = state.trace, lanes = snapshots.map(() => []);
      current.nodes.forEach(node => {const [snapshot, row] = address(node); lanes[snapshot].push({type: "row", key: node, snapshot, row});});
      current.diagnostics.filter(index => data.diagnostics[index].excluded).forEach(index => {
        const diagnostic = data.diagnostics[index];
        lanes[diagnostic.output_snapshot].push({type: "diagnostic", key: `diagnostic:${index}`, snapshot: diagnostic.output_snapshot, index});
      });
      const activeLanes = lanes.map((items, index) => ({items, index})).filter(lane => lane.items.length);
      const total = activeLanes.reduce((sum, lane) => sum + lane.items.length, 0);
      // Allocate the display budget across lanes, retaining the selected sample.
      const visible = new Set([state.selected]);
      for (let offset = 0; visible.size < Math.min(total, state.graphLimit); offset++) {
        let added = false;
        for (const lane of activeLanes) {
          if (lane.items[offset] && visible.size < state.graphLimit) {
            visible.add(lane.items[offset].key); added = true;
          }
        }
        if (!added) break;
      }
      const positions = new Map(), width = Math.max(430, activeLanes.length * 194 + 30);
      let maxItems = 1;
      activeLanes.forEach((lane, laneIndex) => {
        const shown = lane.items.filter(item => visible.has(item.key));
        maxItems = Math.max(maxItems, shown.length);
        shown.forEach((item, index) => positions.set(item.key, {x: 20 + laneIndex * 194, y: 76 + index * 93, item}));
      });
      const height = Math.max(340, 95 + maxItems * 93);
      graphDimensions = {width, height};
      const svg = svgElement("svg", {width, height, viewBox: `0 0 ${width} ${height}`, "aria-label": "Sample lineage through snapshot lanes", role: "group"});
      const defs = svgElement("defs"), marker = svgElement("marker", {id: "arrow", viewBox: "0 0 8 8", refX: 7, refY: 4, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse"});
      marker.append(svgElement("path", {d: "M0 0L8 4L0 8Z", fill: "#7fa4b2"})); defs.append(marker); svg.append(defs);
      activeLanes.forEach((lane, index) => {
        const x = 10 + index * 194, visibleCount = lane.items.filter(item => visible.has(item.key)).length;
        svg.append(svgElement("rect", {x, y: 0, width: 180, height, rx: 8, fill: index % 2 ? "#f1f5f8" : "#f8fafc"}));
        svg.append(svgElement("text", {x: x + 10, y: 25, class: "lane-name"}, short(snapshots[lane.index].name, 25)));
        svg.append(svgElement("text", {x: x + 10, y: 44, class: "lane-count"}, `${number(lane.items.length)} occurrences${visibleCount < lane.items.length ? ` · ${number(lane.items.length - visibleCount)} collapsed` : ""}`));
      });
      const link = (parent, child, excluded = false) => {
        if (!parent || !child) return;
        const x1 = parent.x + 160, y1 = parent.y + 35, x2 = child.x, y2 = child.y + 35;
        svg.append(svgElement("path", {d: `M${x1} ${y1}C${x1 + 18} ${y1},${x2 - 18} ${y2},${x2} ${y2}`,
          class: "graph-link" + (excluded ? " excluded" : ""), "marker-end": "url(#arrow)"}));
      };
      current.edges.forEach(index => {const edge = data.edges[index]; link(positions.get(key(edge[0], edge[1])), positions.get(key(edge[2], edge[3])));});
      current.diagnostics.forEach(index => {const diagnostic = data.diagnostics[index]; if (diagnostic.excluded) link(positions.get(key(diagnostic.snapshot, diagnostic.row)), positions.get(`diagnostic:${index}`), true);});
      positions.forEach(position => graphCard(svg, position.item, position.x, position.y));
      canvas.append(svg);
      $("show-more").hidden = visible.size >= total;
      $("show-more").textContent = `Show ${number(Math.min(200, total - visible.size))} more`;
      const omitted = total - visible.size;
      $("graph-note").textContent = omitted ? `${number(omitted)} occurrences collapsed. All rows remain in the complete trace list below.`
        : current.external_parents.length ? `${number(current.external_parents.length)} earlier parent references are outside this run. Inspect them in sample details.` : "Select a card to recenter its lineage. Scroll or drag to explore each step.";
      // Fit the whole journey when labels remain readable; narrow screens keep
      // native horizontal exploration instead of shrinking every card to a dot.
      const fitted = Math.min(1, canvas.clientWidth / width);
      if (state.zoom === 1 && fitted >= .8) state.zoom = fitted;
      resizeGraph();
      const selected = positions.get(state.selected);
      if (selected) {canvas.scrollLeft = 0; canvas.scrollTop = Math.max(0, selected.y * state.zoom - 120);}
    }
    function resizeGraph() {
      const svg = $("graph-canvas").querySelector("svg");
      if (svg) {svg.setAttribute("width", graphDimensions.width * state.zoom); svg.setAttribute("height", graphDimensions.height * state.zoom);}
    }
    function renderTraceTable() {
      const root = $("trace-table"); clear(root);
      if (!state.trace) {$("trace-list-label").textContent = "All sample occurrences and connections"; return;}
      const range = pageRange(state.trace.nodes.length, state.tracePage); state.tracePage = range.page;
      $("trace-list-label").textContent = `Complete trace · ${number(state.trace.nodes.length)} sample occurrences · ${number(state.trace.edges.length)} connections`;
      const table = element("table"), head = element("thead"), tr = element("tr");
      ["Snapshot", "Compound ID", "Row ID", "Direct contributors", "Inspect"].forEach(label => tr.append(element("th", label)));
      head.append(tr); table.append(head);
      const body = element("tbody");
      state.trace.nodes.slice(range.start, range.end).forEach(node => {
        const [s, r] = address(node), row = element("tr"), button = element("button", "Inspect", "row-link");
        row.append(element("td", snapshots[s].name), element("td", sampleLabel(s, r)), element("td", snapshots[s].rows[r].id), element("td", String((up.get(node) || []).length)));
        button.onclick = () => selectRow(s, r); const action = element("td"); action.append(button); row.append(action); body.append(row);
      });
      table.append(body); root.append(table);
      $("trace-page").textContent = pageText(range, state.trace.nodes.length);
      $("trace-prev").disabled = !range.page; $("trace-next").disabled = range.page === range.last;
      const connectionDetails = element("details"), summary = element("summary", "Connections on this page");
      const edgeList = element("div");
      summary.textContent = `All ${number(state.trace.edges.length)} connections`;
      const edgePager = element("div", undefined, "pager"), previousEdge = element("button", "Previous"), nextEdge = element("button", "Next"), edgeCaption = element("span");
      let edgePage = 0;
      function renderConnections() {
        const edgeRange = pageRange(state.trace.edges.length, edgePage); clear(edgeList);
        state.trace.edges.slice(edgeRange.start, edgeRange.end).forEach(index => {
          const edge = data.edges[index];
          edgeList.append(element("div", `${snapshots[edge[0]].name} / ${sampleLabel(edge[0], edge[1])} / row ${edge[1] + 1} → ${snapshots[edge[2]].name} / row ${edge[3] + 1}`, "metadata-pre"));
        });
        previousEdge.disabled = !edgeRange.page; nextEdge.disabled = edgeRange.page === edgeRange.last;
        edgeCaption.textContent = pageText(edgeRange, state.trace.edges.length);
      }
      previousEdge.onclick = () => {edgePage--; renderConnections();}; nextEdge.onclick = () => {edgePage++; renderConnections();};
      edgePager.append(previousEdge, edgeCaption, nextEdge); renderConnections();
      connectionDetails.append(summary, edgeList, edgePager); root.append(connectionDetails);
    }
    function renderFocus() {
      if (!state.selected) {
        $("focus-title").textContent = "Sample lineage"; $("trace-summary").textContent = "Every snapshot is available below, including empty results.";
      } else {
        const [s, r] = address(state.selected), current = state.trace;
        const inputs = current.nodes.filter(node => address(node)[0] === 0).length;
        const steps = new Set(current.nodes.map(node => address(node)[0])).size;
        $("focus-title").textContent = `Lineage · ${sampleLabel(s, r)}`;
        $("trace-summary").textContent = `${number(inputs)} input measurements · ${number(steps)} snapshots · ${number(current.nodes.length)} sample occurrences`;
      }
      renderGraph(); renderTraceTable(); renderInspector();
    }

    function renderMessages() {
      const query = $("message-search").value.toLowerCase(), step = $("message-step").value;
      const origin = $("message-origin").value, outcome = $("message-outcome").value;
      state.messageResults = data.diagnostics.map((diagnostic, index) => ({diagnostic, index})).filter(({diagnostic: d}) =>
        (!query || `${d.reason}\n${d.stage}`.toLowerCase().includes(query)) && (step === "all" || d.step === step) &&
        (origin === "all" || d.origin === origin) && (outcome === "all" || (outcome === "excluded" ? d.excluded === true : outcome === "retained" ? d.excluded === false : d.excluded === null)));
      const results = state.messageResults, range = pageRange(results.length, state.messagePage); state.messagePage = range.page;
      $("diagnostic-count").textContent = `${number(results.length)} of ${number(data.diagnostics.length)} messages`;
      $("message-page").textContent = pageText(range, results.length);
      $("message-prev").disabled = !range.page; $("message-next").disabled = range.page === range.last;
      if (!results.length) {empty($("messages-table"), data.diagnostics.length ? "No messages match" : "No recorded diagnostics", "Adjust the search or filters. Only messages stored in this run are available."); return;}
      clear($("messages-table"));
      const table = element("table"), head = element("thead"), tr = element("tr");
      ["Inspect", "Step / origin", "Sample", "Recorded message", "Outcome"].forEach(label => tr.append(element("th", label)));
      head.append(tr); table.append(head); const body = element("tbody");
      results.slice(range.start, range.end).forEach(({diagnostic: d, index}) => {
        const row = element("tr"), action = element("td"), button = element("button", d.row === null ? "Details" : "Trace", "row-link");
        button.onclick = () => selectDiagnostic(index); action.append(button);
        const stepCell = element("td", d.step); stepCell.append(element("div", d.origin === "input" ? "Input diagnostic" : "Step diagnostic", "muted"));
        const sample = element("td", d.compound_id || d.row_id); sample.title = d.row_id;
        const reason = element("td", d.reason, "message-reason"); reason.append(element("div", `Stage: ${d.stage}`, "muted"));
        const result = element("td"); result.append(element("span", d.excluded === null ? "Unspecified" : d.excluded ? "Excluded" : "Retained", "outcome" + (d.excluded ? " excluded" : "")));
        row.append(action, stepCell, sample, reason, result); body.append(row);
      });
      table.append(body); $("messages-table").append(table);
    }
    function setView(view) {
      state.view = view;
      $("rows-view").hidden = view !== "rows"; $("messages-view").hidden = view !== "messages";
      $("rows-tab").setAttribute("aria-selected", view === "rows"); $("messages-tab").setAttribute("aria-selected", view === "messages");
    }

    document.title = data.config.title || "Curation Atlas · AMPL";
    $("report-title").textContent = data.config.title || "Your data, step by step";
    $("report-subtitle").textContent = `${number(snapshots.length)} snapshots · ${number(snapshots[0].rows.length)} input measurements · ${number(snapshots[snapshots.length - 1].rows.length)} final rows. Follow any sample from source to result.`;
    $("run-reference").textContent = `Run ${data.run_id.slice(0, 12)}`;
    $("run-status").textContent = data.status === "failed" ? "PARTIAL RUN" : "COMPLETED";
    if (data.status === "failed") {
      $("run-status").classList.add("failed"); $("failed-step").hidden = false;
      $("failed-step").textContent = `Stopped at ${data.failed_step}. Completed snapshots remain available. The exception text was not saved in this run.`;
    }
    $("message-count").textContent = number(data.diagnostics.length);
    addOption($("message-step"), "all", "All steps");
    [...new Set(data.diagnostics.map(d => d.step))].forEach(step => addOption($("message-step"), step, step));
    $("rows-tab").onclick = () => setView("rows"); $("messages-tab").onclick = () => setView("messages");
    [$("rows-tab"), $("messages-tab")].forEach(tab => tab.onkeydown = event => {
      if (["ArrowLeft", "ArrowRight"].includes(event.key)) {
        event.preventDefault(); const target = state.view === "rows" ? "messages" : "rows";
        setView(target); $(target + "-tab").focus();
      }
    });
    let searchTimer;
    $("row-search").oninput = () => {
      viewStates[state.active].search = $("row-search").value;
      clearTimeout(searchTimer); searchTimer = setTimeout(invalidateRows, 100);
    };
    $("add-filter").onclick = () => {
      const response = snapshots[state.active].columns.findIndex(column => column.role === "Response");
      viewStates[state.active].filters.push({column: Math.max(0, response), op: "contains", value: "", upper: ""});
      renderFilterControls(); invalidateRows();
    };
    $("clear-filters").onclick = () => {const options = viewStates[state.active]; options.search = ""; options.filters = []; renderFilterControls(); invalidateRows();};
    $("row-prev").onclick = () => {viewStates[state.active].page--; renderRows();};
    $("row-next").onclick = () => {viewStates[state.active].page++; renderRows();};
    $("trace-prev").onclick = () => {state.tracePage--; renderTraceTable();};
    $("trace-next").onclick = () => {state.tracePage++; renderTraceTable();};
    ["message-search", "message-step", "message-origin", "message-outcome"].forEach(id => {
      $(id).addEventListener(id === "message-search" ? "input" : "change", () => {state.messagePage = 0; renderMessages();});
    });
    $("message-prev").onclick = () => {state.messagePage--; renderMessages();};
    $("message-next").onclick = () => {state.messagePage++; renderMessages();};
    $("zoom-in").onclick = () => {state.zoom = Math.min(2.5, state.zoom * 1.2); resizeGraph();};
    $("zoom-out").onclick = () => {state.zoom = Math.max(.35, state.zoom / 1.2); resizeGraph();};
    $("fit-graph").onclick = () => {
      state.zoom = Math.max(.8, Math.min(1, $("graph-canvas").clientWidth / graphDimensions.width));
      resizeGraph(); $("graph-canvas").scrollLeft = 0; $("graph-canvas").scrollTop = 0;
    };
    $("show-more").onclick = () => {state.graphLimit += 200; renderGraph();};
    $("expand-lineage").onclick = () => {
      const expanded = document.querySelector(".focus-section").classList.toggle("expanded");
      $("expand-lineage").setAttribute("aria-pressed", expanded);
      $("expand-lineage").textContent = expanded ? "Compact view" : "Expand view";
    };
    const canvas = $("graph-canvas"); let drag = null;
    canvas.onpointerdown = event => {
      if (event.target.closest(".graph-card")) return;
      drag = {x: event.clientX, y: event.clientY, left: canvas.scrollLeft, top: canvas.scrollTop};
      canvas.setPointerCapture(event.pointerId); canvas.classList.add("dragging");
    };
    canvas.onpointermove = event => {if (drag) {canvas.scrollLeft = drag.left - event.clientX + drag.x; canvas.scrollTop = drag.top - event.clientY + drag.y;}};
    canvas.onpointerup = canvas.onpointercancel = () => {drag = null; canvas.classList.remove("dragging");};

    // A small read-only API supports parity tests and downstream inspection.
    window.AmplCurationReport = Object.freeze({data, trace, compareCell, matchFilter, filteredRows, selectRow,
      getState: () => ({active: state.active, selected: state.selected, trace: state.trace, view: state.view})});
    renderNavigation(); renderFilterControls(); renderRows(); renderMessages();
    const initialSnapshot = snapshots.findLastIndex ? snapshots.findLastIndex(snapshot => snapshot.rows.length) : (() => {
      for (let index = snapshots.length - 1; index >= 0; index--) if (snapshots[index].rows.length) return index;
      return -1;
    })();
    if (initialSnapshot >= 0) {
      // Prefer a merged example so contributors are visible on first opening.
      const mergedRow = snapshots[initialSnapshot].rows.findIndex((_, index) => (up.get(key(initialSnapshot, index)) || []).length > 1);
      selectRow(initialSnapshot, Math.max(0, mergedRow));
    } else renderFocus();
  } catch (error) {
    $("fatal-error").hidden = false;
    $("fatal-error").textContent = `This report could not be opened: ${error.message}`;
    console.error(error);
  }
})();
