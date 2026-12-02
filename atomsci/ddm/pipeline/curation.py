"""Standalone Dataset curation adapters with explicit derivation and diagnostics.

Scientific implementations stay in utils; importing these adapters does not load
model backends. All operations return new snapshots and write no files.
"""

import logging
import uuid
from typing import Literal, Mapping, Optional

import numpy as np
import pandas as pd

from atomsci.ddm.pipeline.model_datasets import (
    Dataset,
    DatasetColumns,
    DatasetError,
    _implementation_identifier,
    derive_rows,
    source_frame,
)

log = logging.getLogger(__name__)


def base_smiles_from_smiles(
    dataset: Dataset,
    *,
    output_col: str = "base_rdkit_smiles",
    useIsomericSmiles: bool = True,
    removeCharges: bool = False,
    useCanonicalTautomers: bool = False,
    workers: int = 1,
    strict: bool = False,
) -> Dataset:
    """Standardize supplied SMILES and derive a snapshot with identity lineage.

    Preserve supplied strings and source order. Failed standardizations are
    excluded with diagnostics. Fragment/isotope-parent behavior and the explicit
    stereochemistry, charge and tautomer options are inherited from struct_utils.
    The output column becomes the molecular-identity role. Existing declared
    features are dropped and recorded because standardization can invalidate
    their molecular representation; other source columns/responses are retained.
    """
    # Validate the Dataset and scientific options before loading chemistry code.
    if not isinstance(dataset, Dataset):
        raise DatasetError("Standardization requires a Dataset")

    boolean_options = {
        "useIsomericSmiles": useIsomericSmiles,
        "removeCharges": removeCharges,
        "useCanonicalTautomers": useCanonicalTautomers,
        "strict": strict,
    }
    for name, value in boolean_options.items():
        if not isinstance(value, bool):
            raise DatasetError(f"{name} must be a boolean")

    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise DatasetError("workers must be a positive integer")
    if not isinstance(output_col, str) or not output_col:
        raise DatasetError("output_col must be a nonempty column name")

    # Prepare a source copy and protect existing columns from accidental overwrite.
    roles = dataset.columns
    frame = source_frame(dataset)
    if output_col in frame and output_col != roles.molecular_identity_col:
        raise DatasetError(
            "output_col must be new or the existing molecular-identity column"
        )

    settings = {
        "useIsomericSmiles": useIsomericSmiles,
        "removeCharges": removeCharges,
        "useCanonicalTautomers": useCanonicalTautomers,
        "workers": workers,
    }
    supplied_smiles = frame[roles.smiles_col].tolist()

    # Reuse the native parent-structure implementation with explicit options.
    from rdkit import __version__ as rdkit_version
    from atomsci.ddm.utils.struct_utils import base_smiles_from_smiles as standardize

    standardized = standardize(supplied_smiles, **settings)

    # Validate alignment and exclude failed structures; prior features become invalid.
    if len(standardized) != len(frame):
        raise DatasetError("Standardization returned an incompatible row count")

    frame[output_col] = standardized
    usable = frame[output_col].map(
        lambda value: isinstance(value, str) and bool(value.strip())
    )
    frame = frame.loc[usable].drop(columns=list(roles.feature_cols)).copy()

    # Declare the new identity role and record surviving/excluded row derivations.
    columns = DatasetColumns(
        id_col=roles.id_col,
        smiles_col=roles.smiles_col,
        response_cols=roles.response_cols,
        molecular_identity_col=output_col,
    )
    configuration = {
        **settings,
        "smiles_col": roles.smiles_col,
        "output_col": output_col,
        "dropped_feature_cols": list(roles.feature_cols),
    }
    result = derive_rows(
        dataset,
        frame,
        operation="base_smiles_from_smiles",
        columns=columns,
        configuration=configuration,
        reason="Molecular standardization failed",
        strict=strict,
        versions={
            "implementation": _implementation_identifier("dataset_standardization"),
            "rdkit": rdkit_version,
        },
    )

    # Report exclusions without changing application logging configuration.
    if len(result) < len(dataset):
        log.warning(
            "Standardization excluded %d rows; inspect diagnostics",
            len(dataset) - len(result),
        )
    return result


def aggregate_assay_data(
    dataset: Dataset,
    value_col: str = "VALUE_NUM",
    output_value_col: Optional[str] = None,
    label_actives: bool = True,
    active_thresh: Optional[float] = None,
    id_col: Optional[str] = None,
    smiles_col: Optional[str] = None,
    relation_col: Optional[str] = "VALUE_FLAG",
    date_col: Optional[str] = None,
    verbose: bool = False,
    *,
    metadata_policy: Literal["drop", "require_equal"] = "drop",
    measurement_error: Optional[float] = None,
    strict: bool = False,
) -> Dataset:
    """Aggregate through the Dataset-aware utils adapter and derive_rows.

    Retain its Gaussian censoring calculations, metadata policies, exclusions,
    representative IDs, and many-to-one lineage. The underlying adapter records
    one derivation entry; this wrapper does not derive the result a second time.
    Specify relation_col=None explicitly for uncensored data.
    """
    # Validate the public input before dispatching to the scientific adapter.
    if not isinstance(dataset, Dataset):
        raise DatasetError("The pipeline aggregation wrapper requires a Dataset")

    # The adapter computes aggregates and records their contributor mappings once.
    from atomsci.ddm.utils.curate_data import aggregate_assay_data as aggregate

    result = aggregate(
        dataset,
        value_col=value_col,
        output_value_col=output_value_col,
        label_actives=label_actives,
        active_thresh=active_thresh,
        id_col=id_col,
        smiles_col=smiles_col,
        relation_col=relation_col,
        date_col=date_col,
        verbose=verbose,
        metadata_policy=metadata_policy,
        measurement_error=measurement_error,
        strict=strict,
    )

    # Enforce the wrapper's Dataset result contract.
    if not isinstance(result, Dataset):
        raise DatasetError("The aggregation adapter did not return a Dataset")
    return result


def standardize_relations(
    dataset: Dataset,
    db: Optional[str] = None,
    rel_col: Optional[str] = None,
    output_rel_col: Optional[str] = None,
    invert: bool = False,
    *,
    strict: bool = False,
) -> Dataset:
    """Normalize censoring operators with row lineage and exclusion diagnostics.

    Reuse the existing native rules: missing means equality, qualifiers map to
    =, <, or >, ChEMBL quotes are stripped, and invert reverses inequalities for a
    decreasing response transformation such as pKi. Unknown/non-string operators
    are excluded and diagnosed. strict rejects exclusions/inherited diagnostics.

    Resolve rel_col from the legacy database defaults when omitted. Output defaults
    to that same column in the new snapshot; supplying a new output_rel_col retains
    the original operators, including missing values. Source roles, metadata,
    ordering and row IDs are preserved. Scientific/model roles cannot be overwritten.
    """
    # Validate options and resolve database-specific input-column defaults.
    if not isinstance(dataset, Dataset):
        raise DatasetError("Relation standardization requires a Dataset")
    if not isinstance(invert, bool) or not isinstance(strict, bool):
        raise DatasetError("invert and strict must be booleans")

    defaults = {
        "ChEMBL": "standard_relation",
        "DTC": "standard_relation",
        "GoStar": "activity_prefix",
    }
    if db is not None and db not in defaults:
        raise DatasetError("db must be ChEMBL, DTC, GoStar, or None")
    if rel_col is None:
        if db is None:
            raise DatasetError("Provide rel_col or a supported db")
        rel_col = defaults[db]

    if not isinstance(rel_col, str) or not rel_col:
        raise DatasetError("rel_col must be a nonempty column name")
    output_rel_col = rel_col if output_rel_col is None else output_rel_col
    if not isinstance(output_rel_col, str) or not output_rel_col:
        raise DatasetError("output_rel_col must be a nonempty column name")

    # Prepare source rows and protect identity, response, and feature roles.
    frame = source_frame(dataset)
    if rel_col not in frame:
        raise DatasetError(f"Relation column is missing: {rel_col}")

    roles = dataset.columns
    protected = {roles.id_col, roles.smiles_col, roles.molecular_identity_col}
    protected.update(roles.response_cols + roles.feature_cols)
    if rel_col in protected or output_rel_col in protected:
        raise DatasetError(
            "Relation columns cannot overwrite identity, task, or feature roles"
        )
    if output_rel_col != rel_col and output_rel_col in frame:
        raise DatasetError("output_rel_col must be new or the input relation column")

    # Normalize only string/missing operators using the existing scientific rules.
    # Object dtype lets the native '=' fill work with categorical input columns.
    valid_type = frame[rel_col].map(
        lambda value: isinstance(value, str) or pd.isna(value)
    )
    working = frame.loc[valid_type].copy()
    working[rel_col] = working[rel_col].astype(object)

    from atomsci.ddm.utils.curate_data import standardize_relations as normalize

    result_frame = normalize(
        working,
        db=db,
        rel_col=rel_col,
        output_rel_col=output_rel_col,
        invert=invert,
    )

    # Restore supplied operators when a separate output was requested, and explain exclusions.
    if output_rel_col != rel_col:
        result_frame[rel_col] = frame.loc[result_frame.index, rel_col]

    remaining = set(result_frame.index)
    reasons = {
        row_id: f"Unsupported censoring operator in {rel_col}: {frame.loc[row_id, rel_col]!r}"
        for row_id in frame.index
        if row_id not in remaining
    }

    # Record normalization/inversion as a distinct operation with identity lineage.
    result = derive_rows(
        dataset,
        result_frame,
        operation="standardize_relations",
        reason=reasons,
        strict=strict,
        configuration={
            "db": db,
            "rel_col": rel_col,
            "output_rel_col": output_rel_col,
            "invert": invert,
            "missing_relation": "equality",
        },
        versions={
            "implementation": _implementation_identifier("dataset_relation_standardization")
        },
    )

    # Report excluded operators through the module logger.
    if len(result) < len(dataset):
        log.warning(
            "Relation standardization excluded %d rows; inspect diagnostics",
            len(dataset) - len(result),
        )
    return result


def convert_Ki_to_pKi(
    dataset: Dataset,
    value_col: Optional[str] = None,
    unit_col: str = "standard_units",
    output_value_col: str = "pKi",
    *,
    unit_factors_to_molar: Optional[Mapping[str, float]] = None,
    strict: bool = False,
) -> Dataset:
    """Convert positive Ki concentrations to pKi and record row derivation.

    Compute -log10(Ki in molar units). Default units match the tutorial (nM
    and µM); supply a mapping of unit strings to positive finite molar factors
    for other units. Missing, nonnumeric, nonpositive or nonfinite measurements,
    unsupported units, and numerical failures are excluded with diagnostics.
    strict rejects exclusions/inherited diagnostics.

    Resolve an omitted value_col only for a single declared response. Replace
    that response role with output_value_col, preserving other tasks, features,
    metadata, source values, surviving row IDs and order. Output must be new or
    the input value column. This operation does not change censoring operators:
    use standardize_relations(..., invert=True) separately for Ki inequalities.
    Return a new snapshot without writing files or mutating the source.
    """
    # Validate options before accessing rows or performing numerical conversion.
    if not isinstance(dataset, Dataset):
        raise DatasetError("Ki conversion requires a Dataset")
    if not isinstance(strict, bool):
        raise DatasetError("strict must be a boolean")
    roles = dataset.columns
    if value_col is None:
        if len(roles.response_cols) != 1:
            raise DatasetError(
                "Specify value_col when the Dataset does not have exactly one task"
            )
        value_col = roles.response_cols[0]
    for name, value in (
        ("value_col", value_col),
        ("unit_col", unit_col),
        ("output_value_col", output_value_col),
    ):
        if not isinstance(value, str) or not value:
            raise DatasetError(f"{name} must be a nonempty column name")

    factors = {"nM": 1e-9, "µM": 1e-6}
    if unit_factors_to_molar is not None:
        if not isinstance(unit_factors_to_molar, Mapping):
            raise DatasetError("unit_factors_to_molar must be a mapping")
        factors = dict(unit_factors_to_molar)
    if not factors:
        raise DatasetError("unit_factors_to_molar must not be empty")
    for unit, factor in factors.items():
        if (
            not isinstance(unit, str) or not unit
            or isinstance(factor, bool)
            or not isinstance(factor, (int, float, np.integer, np.floating))
            or not np.isfinite(factor) or factor <= 0
        ):
            raise DatasetError(
                "Unit factors require nonempty names and positive finite numbers"
            )
    factors = {unit: float(factor) for unit, factor in factors.items()}

    # Protect identity/features and prevent accidental metadata/task overwrites.
    frame = source_frame(dataset)
    missing = [column for column in (value_col, unit_col) if column not in frame]
    if missing:
        raise DatasetError(f"Ki conversion columns are missing: {missing}")
    protected = {roles.id_col, roles.smiles_col, roles.molecular_identity_col}
    protected.update(roles.feature_cols)
    if value_col in protected or output_value_col in protected:
        raise DatasetError("Ki conversion cannot overwrite identity or feature roles")
    if output_value_col == unit_col or value_col == unit_col:
        raise DatasetError("Value and unit columns must be distinct")
    if output_value_col != value_col and output_value_col in frame:
        raise DatasetError("output_value_col must be new or the input value column")

    # Parse concentrations and units without changing the original input columns.
    values = pd.to_numeric(frame[value_col], errors="coerce").to_numpy(
        dtype=float, na_value=np.nan
    )
    scales = frame[unit_col].map(
        lambda unit: factors.get(unit, np.nan) if isinstance(unit, str) else np.nan
    ).to_numpy(dtype=float, na_value=np.nan)
    valid_values = np.isfinite(values) & (values > 0)
    valid_units = np.isfinite(scales)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        converted = -np.log10(values * scales)
    valid = valid_values & valid_units & np.isfinite(converted)
    reasons = {
        row_id: (
            "Invalid Ki concentration: expected a positive finite measurement"
            if not valid_values[index]
            else "Unsupported or missing concentration unit"
            if not valid_units[index]
            else "Numerical failure converting Ki to pKi"
        )
        for index, row_id in enumerate(frame.index)
        if not valid[index]
    }
    frame = frame.loc[valid].copy()
    frame[output_value_col] = converted[valid]

    # Promote pKi to a response while retaining other declared tasks and features.
    responses = tuple(
        output_value_col if column == value_col else column
        for column in roles.response_cols
    )
    if value_col not in roles.response_cols:
        responses += (output_value_col,)
    columns = roles.copy(update={"response_cols": responses})
    result = derive_rows(
        dataset,
        frame,
        operation="convert_Ki_to_pKi",
        columns=columns,
        reason=reasons,
        strict=strict,
        configuration={
            "value_col": value_col,
            "unit_col": unit_col,
            "output_value_col": output_value_col,
            "unit_factors_to_molar": factors,
            "censoring_relations": "unchanged; invert separately for Ki to pKi",
        },
        versions={
            "implementation": _implementation_identifier("dataset_ki_to_pki"),
            "numpy": np.__version__,
        },
    )
    if len(result) < len(dataset):
        log.warning(
            "Ki conversion excluded %d rows; inspect diagnostics",
            len(dataset) - len(result),
        )
    return result


def remove_outlier_replicates(
    dataset: Dataset,
    response_col: Optional[str] = None,
    id_col: Optional[str] = None,
    max_diff_from_median: float = 1.0,
    *,
    strict: bool = False,
) -> Dataset:
    """Wrap the existing median-deviation filter with row identity and diagnostics.

    Default to the declared ID role and the sole response column; ambiguous
    responses require response_col. Explicit id_col can select molecular grouping.
    Missing grouping values and nonfinite/nonnumeric responses are excluded before
    filtering. Preserve source values, dtypes, columns, row order and surviving
    IDs. Record each invalid/outlier exclusion, even when a whole group is removed.
    """
    # Validate the Dataset and the numerical filtering threshold.
    if not isinstance(dataset, Dataset):
        raise DatasetError("Outlier removal requires a Dataset")
    if not isinstance(strict, bool):
        raise DatasetError("strict must be a boolean")

    invalid_threshold = (
        isinstance(max_diff_from_median, bool)
        or not isinstance(max_diff_from_median, (int, float, np.number))
        or not np.isfinite(max_diff_from_median)
        or max_diff_from_median < 0
    )
    if invalid_threshold:
        raise DatasetError("max_diff_from_median must be finite and nonnegative")

    # Resolve the response/grouping columns without guessing among multiple responses.
    if response_col is None:
        if len(dataset.columns.response_cols) != 1:
            raise DatasetError(
                "Specify response_col when the Dataset does not have exactly one task"
            )
        response_col = dataset.columns.response_cols[0]
    id_col = dataset.columns.id_col if id_col is None else id_col

    frame = source_frame(dataset)
    missing = [column for column in (response_col, id_col) if column not in frame]
    if missing:
        raise DatasetError(f"Outlier-filter columns are missing: {missing}")

    # Identify invalid responses/groups and retain a reason for each excluded row.
    parsed_values = pd.to_numeric(frame[response_col], errors="coerce")
    values = pd.Series(
        parsed_values.to_numpy(dtype=float, na_value=np.nan),
        index=frame.index,
    )
    blank_group = frame[id_col].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    has_group = frame[id_col].notna() & ~blank_group
    valid = has_group & np.isfinite(values)
    reasons = {
        row_id: (
            "Missing grouping value"
            if not has_group.loc[row_id]
            else "Missing or nonfinite assay measurement"
        )
        for row_id in frame.index
        if not valid.loc[row_id]
    }

    # Add a temporary identity marker because the legacy utility resets its index.
    marker = "__ampl_curation_row_" + uuid.uuid4().hex
    while marker in frame:
        marker = "__ampl_curation_row_" + uuid.uuid4().hex

    working = frame.loc[valid].copy()
    working[response_col] = values.loc[working.index]
    working[marker] = working.index

    # Run the native median filter without its legacy print summaries.
    import scipy
    from atomsci.ddm.utils.curate_data import (
        remove_outlier_replicates as filter_replicates,
    )

    if len(working):
        selected = filter_replicates(
            working,
            response_col=response_col,
            id_col=id_col,
            max_diff_from_median=float(max_diff_from_median),
            emit_messages=False,
        )
        selected_ids = set(selected[marker])
    else:
        selected_ids = set()

    # Translate rejected IDs into outlier diagnostics and restore original source rows.
    for row_id in working.index:
        if row_id not in selected_ids:
            reasons[row_id] = "Measurement exceeds maximum deviation from group median"

    retained_ids = [row_id for row_id in frame.index if row_id in selected_ids]
    retained_frame = frame.loc[retained_ids].copy()

    # Derive from original rows, preserving their dtypes/order and excluding the marker.
    result = derive_rows(
        dataset,
        retained_frame,
        operation="remove_outlier_replicates",
        reason=reasons,
        strict=strict,
        configuration={
            "group_by": id_col,
            "response_col": response_col,
            "max_diff_from_median": float(max_diff_from_median),
        },
        versions={
            "implementation": _implementation_identifier("dataset_outlier_filter"),
            "scipy": scipy.__version__,
        },
    )

    # Summarize exclusions through logging while the result carries full diagnostics.
    if len(result) < len(dataset):
        log.warning(
            "Outlier filtering excluded %d rows; inspect diagnostics",
            len(dataset) - len(result),
        )
    return result
