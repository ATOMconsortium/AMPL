# Dataset snapshots and row lineage

Both functions are in `atomsci/ddm/pipeline/model_datasets.py`: **`derive_rows` prepares row mappings and exclusion records; `Dataset.derive` validates them and creates a new snapshot.**

## What a snapshot is

A **snapshot** is a `Dataset` holding a copied table at a particular stage of processing, together with:

- Column roles, such as ID, SMILES, and responses.
- Internal row IDs identifying individual measurements.
- Provenance, operation history, lineage, and diagnostics.

For example, the input, standardized data, and aggregated data are three separate snapshots. Creating a child does not change its parent. A snapshot contains its loaded data; it does not automatically reread a source file.

The variables used below have these types:

```python
parent: Dataset       # Input snapshot
frame: pd.DataFrame   # Working copy of its table
child: Dataset        # New output snapshot
```

## What RowLineage records

A [`RowLineage`](atomsci/ddm/pipeline/model_datasets.py) is one contributor edge:

```python
edge: RowLineage = RowLineage(
    row_id="child-row",
    parent_fingerprint=parent.fingerprint,
    parent_row_id="parent-row",
)
```

It says: “This child row came from this row in this parent dataset.”

All three fields are strings. `row_id` and `parent_row_id` are **internal measurement row IDs**, separate from compound IDs. Repeated measurements of the same compound have distinct row IDs. `parent_fingerprint` identifies the parent's data content and column roles.

## 1. source_frame preserves identity while you work

`source_frame(parent)` returns a copy of the data with internal row IDs as its unnamed index:

```python
frame: pd.DataFrame = source_frame(parent)
```

For illustration, suppose the frame looks like this:

```text
index    compound_id    response
r1       A              10
r2       A              12
r3       B              99
```

Filtering or reordering this frame preserves the index, so the helper can identify the surviving measurements. Changes to `frame` do not change `parent`.

## 2. derive_rows builds the mappings

`derive_rows` has two modes.

**For filtering or changing existing rows**, it uses the frame's index:

```python
frame: pd.DataFrame = source_frame(parent)
# this is the filter_measurements operation
frame = frame.loc[["r2", "r1"]]

child: Dataset = derive_rows(
    parent,
    frame,
    operation="filter_measurements",
    reason="Failed quality criteria",
)
```

It takes the output row IDs from `frame.index` and creates one identity edge per surviving row:

```text
child r2 → parent r2
child r1 → parent r1
```

Each edge has the same child and parent row ID, plus `parent.fingerprint`. The output order follows the frame's order.

The index must contain unique parent row IDs. Unknown or duplicate indexes are rejected. Resetting the index before calling this mode loses the identity mapping.

**For aggregation**, you supply both `row_ids` and `lineage`. The frame's index is ignored:

```python
aggregate_frame: pd.DataFrame  # Computed aggregate table: one output row

child: Dataset = derive_rows(
    parent,
    aggregate_frame,
    operation="aggregate",
    row_ids=["merged-1"],
    lineage=[
        RowLineage(
            row_id="merged-1",
            parent_fingerprint=parent.fingerprint,
            parent_row_id=r,
        )
        for r in ["r1", "r2"]
    ],
    reason="Excluded from aggregation",
)
```

This records:

```text
child merged-1 → parent r1
child merged-1 → parent r2
```

_The scientific operation must supply every actual contributor. The helper cannot infer those relationships from an aggregated DataFrame._ The examples use short row IDs for readability; normal generated IDs are UUID strings. `aggregate_frame` must already have been computed before this example is executed.

## 3. Exclusions become diagnostics

`derive_rows` finds parent rows that contributed to no output:

```python
excluded = parent_row_ids - contributing_parent_row_ids
```

In both examples, `r3` has no output contribution. It receives a `RowDiagnostic` containing:

- Its parent row ID.
- The operation name as `stage`.
- The exclusion reason.
- Its compound ID and supplied SMILES.

You can supply detailed diagnostics yourself. The helper avoids adding a default exclusion diagnostic when that parent row already has a diagnostic supplied for this operation. A reason mapping can provide different reasons for different excluded rows.

A contributing row can also have a diagnostic; diagnostics are not limited to exclusions.

## 4. How derive_rows builds the child

After preparing the edges and diagnostics, `derive_rows`:

1. Copies the supplied configuration and adds `source_rows`, `output_rows`, and `excluded_rows`.
2. Records pandas and NumPy versions, combined with any supplied versions.
3. Resets the output frame's index—the identities are now carried separately in `row_ids`.
4. Calls `parent.derive(...)` with the output data, roles, row IDs, edges, configuration, versions, and diagnostics.
5. Returns the `Dataset` created by that call as `child`.

Conceptually, its final step is:

```python
child: Dataset = parent.derive(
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
```

So `derive_rows` prepares the bookkeeping; `Dataset.derive` performs the final validation and construction.

## 5. Dataset.derive validates and constructs

`Dataset.derive` checks that:

- Every edge references this parent's fingerprint and an existing parent row.
- Every output row has at least one edge, with no edges targeting undeclared output rows.
- An output that retains a parent row ID points only to that same parent row. A merge therefore needs a new ID.

It creates a `Derivation` describing the operation, parent fingerprint, configuration, and versions. It then constructs a fresh `Dataset`, whose constructor also validates the data, column roles, and unique row IDs.

The new snapshot receives:

```python
history = parent.history + (new_derivation,)
lineage = supplied_edges
diagnostics = parent.diagnostics + new_diagnostics
provenance = parent.provenance
```

The data is copied into the child, and the parent remains unchanged.

**History and diagnostics accumulate, but `child.lineage` contains only its immediate-parent edges.** Following several stages requires looking at each snapshot's lineage. Also, `Dataset.derive` does not automatically diagnose excluded parent rows—that convenience comes from `derive_rows`.

## 6. How version information is recorded and saved

Version records describe two parts of a snapshot's lifecycle: **performing an operation** and **saving an artifact**.

### Operation versions

Each operation appends a `Derivation` to `child.history`. Its `versions` field has type `Dict[str, str]`. `derive_rows` automatically records pandas and NumPy, then merges in the versions supplied by the operation:

```python
dependency_versions: Dict[str, str] = {
    "pandas": pd.__version__,
    "numpy": np.__version__,
}
dependency_versions.update(versions or {})
```

The built-in operations record the following libraries:

| Operation | Libraries recorded | Purpose |
|---|---|---|
| SMILES standardization | pandas, NumPy, RDKit | Table and value handling; molecular standardization |
| Relation standardization | pandas, NumPy | Table and value handling |
| Ki-to-pKi conversion | pandas, NumPy | Table handling, concentration conversion, finite-value checks, and logarithms |
| Outlier removal | pandas, NumPy, SciPy | Table handling and the numerical environment associated with the filtering wrapper |
| Assay aggregation | pandas, NumPy, RDKit, SciPy | Grouping and numerical calculations, molecular identity handling, and Gaussian censored-mean estimation |

These are selected dependency records, rather than a complete environment lockfile. Recording a library does not imply that every calculation uses it directly. Calling `Dataset.derive` directly records only the versions supplied by its caller; automatic pandas/NumPy recording comes from `derive_rows`.

### AMPL implementation identifiers

Each built-in operation also records an implementation identifier in `versions["implementation"]`, using this pattern:

```text
ampl:<implementation_name>:<installed_package_version>
```

For an installed AMPL version of `1.9.0`, the identifiers are:

| Operation | Implementation identifier |
|---|---|
| SMILES standardization | `ampl:dataset_standardization:1.9.0` |
| Relation standardization | `ampl:dataset_relation_standardization:1.9.0` |
| Ki-to-pKi conversion | `ampl:dataset_ki_to_pki:1.9.0` |
| Outlier removal | `ampl:dataset_outlier_filter:1.9.0` |
| Assay aggregation | `ampl:aggregate_assay_data:1.9.0` |

The shared internal helper reads the installed package metadata when an operation runs:

```python
from importlib import metadata

package_version: str = metadata.version("atomsci-ampl")
identifier: str = f"ampl:dataset_outlier_filter:{package_version}"
```

The `1.9.0` values above are examples, not hard-coded operation revisions. AMPL must be installed: missing package metadata raises `PackageNotFoundError`, with no guessed version or `"unknown"` fallback for these identifiers.

At package build time, Hatchling reads the release version from the repository's `VERSION` file, as configured in `pyproject.toml`, and places it in the package metadata. At operation time, the identifier uses that installed metadata. It does not derive a version from Git or distinguish local edits within the same release.

### Save-time versions and persistence

Explicit artifact saving records pandas, NumPy, and PyArrow versions at the top level of `manifest.json`. These describe the DataFrame/numerical environment and the Parquet storage implementation used to save the artifact. Operation history, including each operation's version records, is saved separately inside `dataset.history`:

```text
manifest.json
├── versions                  # Environment used to save the artifact
└── dataset
    └── history
        ├── operation 1
        │   └── versions      # Environment used for operation 1
        └── operation 2
            └── versions      # Environment used for operation 2
```

Saving in a different environment preserves the earlier operation versions. Reloading restores those records without running operations or replacing their recorded versions. Existing history entries retain their original implementation identifiers.

The artifact's `format_version: 1`, `fingerprint_version: 1`, and `scalar-v1` object encoding remain separate storage and hashing contracts. They do not change with the AMPL package release. Operation versions and implementation identifiers belong to history, which is excluded from dataset fingerprints and content equality.
