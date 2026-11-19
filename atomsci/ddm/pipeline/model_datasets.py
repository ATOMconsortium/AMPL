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


<<<<<<< HEAD
class DatasetError(ValueError):
    """Invalid dataset content, configuration, or row alignment."""
=======
# *****************************************************************************************
def create_and_load_model_dataset(params, ds_client=None):
    """Factory function for creating and loading a ModelDataset object.

    Args:
        params (Namespace object): contains all parameter information.

        ds_client (Datastore client)
    Returns:
        (ModelDataset): instantiated ModelDataset subclass specified by params, with data loaded
    """
    featurization = feat.create_featurization(params)
    dataset = create_model_dataset(params, featurization, ds_client=None)

    # Load featurized data (this will use scaled_descriptors if available)
    dataset.get_featurized_data()

    return dataset

# ****************************************************************************************
def create_model_dataset(params, featurization, ds_client=None):
    """Factory function for creating DatastoreDataset or FileDataset objects.

    Args:
        params (Namespace object): contains all parameter information.

        featurization (Featurization object): The featurization object created by ModelDataset or input as an argument
        in the factory function.

        ds_client (Datastore client)

    Returns:
        either (DatastoreDataset) or (FileDataset) or (DatastoreEmbeddingDataset) or (FileEmbeddingDataset): instantiated ModelDataset subclass specified by params
    """
    if params.featurizer == 'embedding' and params.datastore:
        return DatastoreEmbeddingDataset(params, featurization, ds_client)
    if params.featurizer == 'embedding':
        return FileEmbeddingDataset(params, featurization)
    elif params.datastore:
        return DatastoreDataset(params, featurization, ds_client)
    else:
        return FileDataset(params, featurization)

# ****************************************************************************************
def create_minimal_dataset(params, featurization, contains_responses=False):
    """Create a MinimalDataset object for non-persistent data (e.g., a list of compounds or SMILES
    strings or a data frame). This object will be suitable for running predictions on a pretrained
    model, but not for training.

    Args:
        params (Namespace object): contains all parameter information.

        featurization (Featurization object): The featurization object created by ModelDataset or input as an argument
        in the factory function.

        contains_responses (Boolean): Boolean specifying whether the dataset has a column with response values

    Returns:
        (MinimalDataset): a new MinimalDataset object

    """
    return MinimalDataset(params, featurization, contains_responses)


# ****************************************************************************************
def should_persist_featurized_data(params):
    """Return whether featurized datasets should be persisted for this run.

    Prediction-time AD calculations sometimes featurize training data only as a
    transient intermediate. In those cases we want the featurization itself,
    but not an attempt to write cached descriptor files alongside the source
    training dataset.
    """

    return getattr(params, 'persist_featurized_data', True)

# ****************************************************************************************
def check_task_columns(params, dset_df):
    """Check that the data frame dset_df contains all the columns listed in params.response_cols.

    Args:
        params (Namespace): Parsed parameter structure; must include response_cols parameter at minimum.

        dset_df (pd.DataFrame): Dataset as a DataFrame that contains columns for the prediction tasks

    Raises:
        ValueError:
            If response columns not set in params.
            If input dataset is missing response columns

    """
    if params.response_cols is None:
        raise ValueError("Unable to determine prediction tasks for dataset")
    missing_tasks = list(set(params.response_cols) - set(dset_df.columns.values))
    if len(missing_tasks) > 0:
        raise ValueError(f"Requested prediction task columns {missing_tasks} are missing from training dataset")
>>>>>>> master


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


ColumnsInput: TypeAlias = Union[DatasetColumns, Mapping[str, Any]]
DiagnosticInput: TypeAlias = Union[RowDiagnostic, Mapping[str, Any]]
LineageInput: TypeAlias = Union[RowLineage, Mapping[str, Any]]
DerivationInput: TypeAlias = Union[Derivation, Mapping[str, Any]]
RecordT = TypeVar("RecordT", bound=_Contract)


def _json_copy(value: Mapping[str, Any]) -> Dict[str, Any]:
    """Require portable JSON metadata, including finite numbers."""
    try:
<<<<<<< HEAD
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
=======
        path_metadata = Path(path)
        # TODO: MJT I have this if statement to deal with the permission errors on /ds/projdata. May not be necessary.
        if path_metadata.group() != group:
            shutil.chown(path, group=group)
            os.chmod(path, 0o770)
    except FileNotFoundError:
        # On LC, it seems that os.walk() can return files that are pending removal
        pass

# ****************************************************************************************
def key_value_list_to_dict(kvp_list):
    """Convert a key-value pair list from the datastore metadata into a proper dictionary

    Args:
        kvp_list (list): List of key-value pairs

    Returns:
        (dictionary): the kvp-list reformatted as a dictionary
    """
    return {d['key']: d['value'] for d in kvp_list}

# ***************************************************************************************
# TODO: This function refers to hardcoded directories on TTB. It is only called by model_pipeline.regenerate_results.
# Consider moving this function outside the pipeline code.
def create_split_dataset_from_metadata(model_metadata, ds_client, save_file=False):
    """Function that pulls the split metadata from the datastore and then joins that info with the dataset itself.
    Args:
        model_metadata (Namespace): Namespace object of model metadata

        ds_client: datastore client

        save_file (Boolean): Boolean specifying whether we want to save split dataset to disk

    Returns:
        (DataFrame): DataFrame with subset information and response column
    """
    split_uuid = model_metadata.split_uuid
    dset_key = model_metadata.dataset_key
    bucket = model_metadata.bucket
    print(dset_key)
    try:
        split_metadata = dsf.search_datasets_by_key_value('split_dataset_uuid', split_uuid, ds_client, operator='in',
                                                          bucket=bucket)
        split_oid = split_metadata['dataset_oid'].values[0]
        split_df = dsf.retrieve_dataset_by_dataset_oid(split_oid, client=ds_client)
    except (KeyError, IndexError, ValueError) as e:
        print(f"Error when loading split file:\n{e!s}")
        return None
    try:
        dataset_df = dsf.retrieve_dataset_by_datasetkey(dset_key, bucket, client=ds_client)
    except (KeyError, ValueError) as e:
        print(f"Error when loading dataset:\n{e!s}")
        return None
    try:
        #TODO Need to investigate why these are not the same length
        #print(len(set(dataset_df['compound_id'].values.tolist()) - set(split_df['cmpd_id'].values.tolist())))
        joined_dataset = dataset_df.merge(split_df, how='inner', left_on='compound_id', right_on='cmpd_id').drop('cmpd_id', axis=1)
    except (KeyError, ValueError) as e:
        print(f"Error when joining dataset with split dataset:\n{e!s}")
        return None
    if save_file:
        shortened_key = dset_key.rstrip('.csv')
        res_path = '/ds/projdata/gsk_data/split_joined_datasets'
        filename = f'{shortened_key}_{split_uuid}_{model_metadata.splitter}_split_dataset.csv'
        joined_dataset.to_csv(os.path.join(res_path, filename), index=False)
    return joined_dataset

# ***************************************************************************************
# TODO: This function isn't used anywhere; consider removing it.
def save_joined_dataset(joined_dataset, split_metadata):
    """DEPRECATED: Refers to absolute file paths that no longer exist.

    Args:
        joined_dataset (DataFrame): DataFrame containing split information with the response column

        split_metadata (dictionary): Dictionary containing metadata with split info

    Returns:
        None
    """
    print(split_metadata['metadata'])
    dset_key = split_metadata['dataset_key']
    split_uuid = split_metadata['metadata']['split_uuid']
    res_path = '/ds/projdata/gsk_data/split_joined_datasets'
    filename = f'{dset_key}_{split_uuid}_split_dataset.csv'
    joined_dataset.to_csv(os.path.join(res_path, filename), index=False)
    """
    title = 'Joined dataset for dataset %s and split UUID %s' % (dset_key, split_uuid)
    description = "Joined dataset dset_key %s with split labels for split UUID %s" % (dset_key, split_uuid)
    # TODO: Need a way to differentiate between original file and this
    tags = split_metadata['tags']
    key_values = split_metadata['metadata']
    # dfs.upload_df_to_DS(joined_dataset, bucket, filename, title, description, tags, key_values, client=ds_client)
    """

# ****************************************************************************************
def get_classes(y):
    """Returns the class indices for a set of labels"""
    
    # remove nan's automatically flattens the array
    # even if there are no nan's in it
    class_indeces = set(y[~np.isnan(y)])

    return class_indeces

# ****************************************************************************************

class ModelDataset:
    """Base class representing a dataset for data-driven modeling. Subclasses are specialized for dealing with
    dataset objects persisted in the datastore or in the filesystem.

    Attributes:

        set in __init__:
            params (Namespace object): contains all parameter information

            log (logger object): logger for all warning messages.

            dataset_name (str): set from the parameter object, the name of the dataset

            output_dit (str): The root directory for saving output files

            split_strategy (str): the flag for determining the split strategy (e.g. 'train_test_valid','k-fold')

            featurization (Featurization object): The featurization object created by ModelDataset or input as an
            argument in the factory function.

            splitting (Splitting object): A splitting object created by the ModelDataset intiailization method

            combined_train_valid_data (dc.Dataset): A dataset object (initialized as None), of the merged train
            and valid splits

            combined_train_valid_data (dc.NumpyDataset): Cache for combined training and validation data, 
            used by k-fold CV code

            subset_response_dict (dictionary): Cache for subset-specific response values matched to IDs, 
            used by k-fold CV code

            subset_weight_dict (dictionary): Cache for subset-specific weights matched to IDs, 
            used by k-fold CV code

            untransformed_response_dict (dictionary): Cache for untransformed response values 
            matched to IDs, used by k-fold CV code


        set in get_featurized_data:
            dataset: A new featurized DeepChem Dataset.

            n_features: The count of features (int)

            vals: The response col after featurization (np.array)

            attr: A pd.dataframe containing the compound ids and smiles

        set in get_dataset_tasks:
            tasks (list): list of prediction task columns

        set in split_dataset or load_presplit_dataset:
            train_valid_dsets:  A list of tuples of (training,validation) DeepChem Datasets

            test_dset: (dc.data.Dataset): The test dataset to be held out

            train_valid_attr: A list of tuples of (training,validation) attribute DataFrames

            test_attr: The attribute DataFrame for the test set, containing compound IDs and SMILES strings.
    """

    def __init__(self, params, featurization):
        """Initializes ModelDataset object.

        Arguments:
            params (Namespace object): contains all parameter information.

            featurization: Featurization object; will be created if necessary based on params

        """
        self.params = params
        self.log = logging.getLogger('ATOM')
        self.dataset_name = self.params.dataset_name
        self.dataset_oid = None
        self.output_dir = self.params.output_dir
        # By default, a ModelDataset contains both features and response data. Subclasses can
        # override this.
        self.contains_responses = True

        # Create object to delegate featurization to
        if featurization is None:
            self.featurization = feat.create_featurization(self.params)
        else:
            # Reuse existing Featurization object
            self.featurization = featurization

        if self.params.previously_split and self.params.split_uuid is None:
            raise ValueError(
                    f"previously_split is set to True but no split_uuid provided for dataset {self.dataset_name}")
        if not self.params.previously_split and self.params.split_uuid is not None:
            self.log.info("previously_split is set False; ignoring split_uuid passed as parameter")
            self.params.split_uuid = None
        if self.params.split_uuid is None:
            self.split_uuid = str(uuid.uuid4())
        else:
            self.split_uuid = self.params.split_uuid
        # Defer creating the splitting object until we know if we're using a previous split or a new one
        self.splitting = None

        # Cache for combined training and validation data, used by k-fold CV code
        self.combined_train_valid_data = None
        # Cache for subset-specific response values matched to IDs, used by k-fold CV code
        self.subset_response_dict = {}
        # Cache for subset-specific weights matched to IDs, used by k-fold CV code
        self.subset_weight_dict = {}
        # Cache for untransformed response values matched to IDs, used by k-fold CV code
        self.untransformed_response_dict = {}


    # ****************************************************************************************
    def load_full_dataset(self):
        """Loads the dataset from the datastore or the file system.

        Raises:
            NotImplementedError: The method is implemented by subclasses
        """
        raise NotImplementedError

    # ****************************************************************************************
    def load_featurized_data(self):
        """Loads prefeaturized data from the datastore or filesystem. Returns a data frame,
        which is then passed to featurization.extract_prefeaturized_data() for processing.

        Raises:
            NotImplementedError: The method is implemented by subclasses

        """
        raise NotImplementedError

    # ****************************************************************************************
    def get_featurized_data(self, params=None):
        """Does whatever is necessary to prepare a featurized dataset.
        Loads an existing prefeaturized dataset if one exists and if parameter previously_featurized is
        set True; otherwise loads a raw dataset and featurizes it. Creates an associated DeepChem Dataset
        object.

        Side effects:
            Sets the following attributes in the ModelDataset object:
                dataset: A new featurized DeepChem Dataset.
                n_features: The count of features (int)
                vals: The response col after featurization (np.array)
                attr: A pd.dataframe containing the compound ids and smiles
                untranfsormed_dataset: A NumpyDataset containing untransformed data
        """
        
        if params is None:
            params = self.params
        if params.previously_featurized and (not isinstance(self.featurization, feat.DynamicFeaturization)):
            try:
                self.log.debug("Attempting to load featurized dataset")
                featurized_dset_df = self.load_featurized_data()
                if (params.max_dataset_rows > 0) and (len(featurized_dset_df) > params.max_dataset_rows):
                    featurized_dset_df = featurized_dset_df.sample(n=params.max_dataset_rows)
                featurized_dset_df[params.id_col] = featurized_dset_df[params.id_col].astype(str)
                self.log.debug("Got dataset, attempting to extract data")
                features, ids, self.vals, self.attr = self.featurization.extract_prefeaturized_data(
                                                           featurized_dset_df, params)
                self.n_features = self.featurization.get_feature_count()
                self.log.debug("Creating deepchem dataset")
                
                # don't do make_weights which convert all NaN rows into 0 for hybrid model
                if params.model_type != "hybrid":
                    self.vals, w = feat.make_weights(self.vals, is_class=params.prediction_type=='classification')
                else:
                    w = np.ones_like(self.vals)

                if params.prediction_type=='classification':
                    w = w.astype(np.float32)

                self.update_untransformed_responses(ids, self.vals)
                self.dataset = NumpyDataset(features, self.vals, ids=ids, w=w)
                self.log.info("Using prefeaturized data; number of features = " + str(self.n_features))
                return
            except (FileNotFoundError, NotImplementedError, MissingSmilesError) as e: 
                self.log.debug(f"Exception when trying to load featurized data:\n{e!s}")
                self.log.info(f"Featurized dataset not previously saved for dataset {self.dataset_name}, creating new")
        else:
            self.log.info(f"Creating new featurized dataset for dataset {self.dataset_name}")
        dset_df = self.load_full_dataset()
        sample_only = False
        if (params.max_dataset_rows > 0) and (len(dset_df) > params.max_dataset_rows):
            dset_df = dset_df.sample(n=params.max_dataset_rows).reset_index(drop=True)
            sample_only = True
        check_task_columns(params, dset_df)
        features, ids, self.vals, self.attr, w, featurized_dset_df = self.featurization.featurize_data(dset_df, params, self.contains_responses)
        if not sample_only and should_persist_featurized_data(params):
            self.save_featurized_data(featurized_dset_df)

        self.n_features = self.featurization.get_feature_count()
        self.log.debug("Number of features: " + str(self.n_features))
           
        # Create the DeepChem dataset       
        self.update_untransformed_responses(ids, self.vals)
        self.dataset = NumpyDataset(features, self.vals, ids=ids, w=w)
        # Checking for minimum number of rows
        if len(self.dataset) < params.min_compound_number:
            self.log.info(f"Dataset of length {len(self.dataset)} is shorter than the recommended length {params.min_compound_number}")

    # ****************************************************************************************
    def get_dataset_tasks(self, dset_df):
        """Sets self.tasks to the list of prediction task (response) columns defined by the current model parameters.

        Args:
            dset_df (pd.DataFrame): Dataset as a DataFrame that contains columns for the prediction tasks

        Returns:
            sucess (boolean): True is self.tasks is set. False if not user supplied.

        Side effects:
            Sets the self.tasks attribute to be the list of prediction task columns
        """

        # Superclass method just looks in params; is called by subclasses (therefore, should NOT raise an exception if this fails)
        self.tasks = None
        if self.params.response_cols is not None:
            if isinstance(self.params.response_cols, list):
                self.tasks = self.params.response_cols
            else:
                self.tasks = [self.params.response_cols]
        return self.tasks is not None

    # ****************************************************************************************
    def split_dataset(self, random_state=None, seed=None):
        """Splits the dataset into paired training/validation and test subsets, according to the split strategy
                selected by the model params. For traditional train/valid/test splits, there is only one training/validation
                pair. For k-fold cross-validation splits, there are k different train/valid pairs; the validation sets are
                disjoint but the training sets overlap.

        Side effects:
           Sets the following attributes in the ModelDataset object:
               train_valid_dsets:  A list of tuples of (training,validation) DeepChem Datasets

               test_dset: (dc.data.Dataset): The test dataset to be held out

               train_valid_attr: A list of tuples of (training,validation) attribute DataFrames

               test_attr: The attribute DataFrame for the test set, containing compound IDs and SMILES strings.
        """

        # Create object to delegate splitting to.
        if self.splitting is None:
            self.splitting = split.create_splitting(self.params, random_state=random_state, seed=seed)
        self.train_valid_dsets, self.test_dset, self.train_valid_attr, self.test_attr = \
            self.splitting.split_dataset(self.dataset, self.attr, self.params.smiles_col)
        if self.train_valid_dsets is None:
            raise ValueError(f"Dataset {self.dataset_name} did not split properly")
        if self.params.prediction_type == 'classification':
            self._validate_classification_dataset()

    # ****************************************************************************************

    def _validate_classification_dataset(self):
        """Verifies that this is a valid data for classification
        Checks that all classes are represented in all subsets. This causes performance metrics to crash.
        Checks that multi-class labels are between 0 and class_number
        """
        if not self._check_classes():
            raise ClassificationDataException(f"Dataset {self.dataset_name} does not have all classes represented in a split")
        if not self._check_deepchem_classes():
            raise ClassificationDataException(f"Dataset {self.dataset_name} does not have all classes labeled using positive integers 0 <= i < {self.params.class_number}")

    def _check_classes(self):
        """Checks to see if all classes are represented in all splits.

        Returns:
            (Boolean): boolean specifying if all classes are specified in all splits
        """
        ref_class_set = get_classes(self.train_valid_dsets[0][0].y)
        num_classes = len(ref_class_set)
        if num_classes != self.params.class_number:
            logger = logging.getLogger('ATOM')
            logger.warning(f"Expected class_number:{self.params.class_number} "
                           f"classes but got {num_classes} instead. Double check "
                           "response columns or class_number parameter.")
        for train, valid in self.train_valid_dsets:
            if ref_class_set != get_classes(train.y):
                return False
            if ref_class_set != get_classes(valid.y):
                return False

        return ref_class_set == get_classes(self.test_dset.y)

    # ****************************************************************************************

    def _check_deepchem_classes(self):
        """Checks if classes adhear to DeepChem class index convention. Classes must be >=0 and < class_number

        Returns:
            (Boolean): boolean spechifying if classes adhear to DeepChem convention
        """
        classes = get_classes(self.dataset.y)
        return all(0 <= c < self.params.class_number for c in list(classes))

    # ****************************************************************************************

    def get_split_metadata(self):
        """Creates a dictionary of the parameters related to dataset splitting, to be saved in the model tracker
        along with the other metadata needed to reproduce a model run.

        Returns:
            dict: A dictionary containing the data needed to reproduce the current dataset training/validation/test
            splits, including the lists of compound IDs for each split subset
        """
        split_data = {'split_uuid': self.split_uuid}
        for param in split.split_params:
            split_data[param] = self.params.__dict__.get(param, None)
        return split_data

    # ****************************************************************************************
    def create_dataset_split_table(self):
        """Generates a data frame containing the information needed to reconstruct the current
        train/valid/test or k-fold split.

        Returns:
            split_df (DataFrame): Table with one row per compound in the dataset, with columns:
                cmpd_id:    Compound ID

                subset:     The subset the compound was assigned to in the split. Either 'train', 'valid',
                            'test', or 'train_valid'. 'train_valid' is used for a k-fold split to indicate
                            that the compound was rotated between training and validation sets.

                fold:       For a k-fold split, an integer indicating the fold in which the compound was in
                            the validation set. Is zero for compounds in the test set and for all compounds
                            when a train/valid/test split was used.
        """
        ids = []
        subsets = []
        folds = []
        # ksm: Consider moving this method to the Splitting class
        if self.params.split_strategy == 'k_fold_cv':
            for fold, (train_attr, valid_attr) in enumerate(self.train_valid_attr):
                nvalid = valid_attr.shape[0]
                ids = ids + valid_attr.index.values.tolist()
                subsets += ['train_valid'] * nvalid
                folds += [fold] * nvalid
        else:
            train_attr, valid_attr = self.train_valid_attr[0]
            ntrain = train_attr.shape[0]
            ids = ids + train_attr.index.values.tolist()
            subsets += ['train'] * ntrain

            nvalid = valid_attr.shape[0]
            ids = ids + valid_attr.index.values.tolist()
            subsets += ['valid'] * nvalid
            folds += [0] * (ntrain+nvalid)

        ntest = self.test_attr.shape[0]
        ids = ids + self.test_attr.index.values.tolist()
        subsets += ['test'] * ntest
        folds += [0] * ntest

        split_df = pd.DataFrame({'cmpd_id': ids, 'subset': subsets, 'fold': folds})
        split_df = split_df.drop_duplicates(subset='cmpd_id')
        return split_df

    # ****************************************************************************************
    def load_presplit_dataset(self, directory=None, random_state=None, seed=None):
        """Loads a table of compound IDs assigned to split subsets, and uses them to split
        the currently loaded featurized dataset.

        Args:
            directory (str): Optional directory where the split table is stored; used only by FileDataset.

            Defaults to the directory containing the current dataset.

        Returns:
            success (boolean): True if the split table was loaded successfully and used to split the dataset.

        Side effects:
                Sets the following attributes of the ModelDataset object
                    train_valid_dsets:  A list of tuples of (training,validation) DeepChem Datasets

                    test_dset: (dc.data.Dataset): The test dataset to be held out

                    train_valid_attr: A list of tuples of (training,validation) attribute DataFrames

                    test_attr: The attribute DataFrame for the test set, containing compound IDs and SMILES strings.
        Raises:
            Exception: Catches exceptions from split.select_dset_by_attr_ids
                            or from other errors while splitting dataset using metadata
        """

        # Load the split table from the datastore or filesystem
        self.splitting = split.create_splitting(self.params, random_state=random_state, seed=seed)

        try:
            split_df, split_kv = self.load_dataset_split_table(directory)
        except (OSError, ValueError) as e:
            self.log.error(f"Error when loading dataset split table:\n{e!s}")
            sys.exit(1)

        self.train_valid_attr = []
        self.train_valid_dsets = []

        # Override the splitting-related model parameters, if they differ from the ones stored with the split table
        if split_kv is not None:
            for param in split.split_params:
                if param in split_kv and self.params.__dict__[param] != split_kv[param]:
                        self.log.warning(f"Warning: {param} = {split_kv[param]!s} in split table, {self.params.__dict__[param]!s} in model params; using split table value.")
                        self.params.__dict__[param] = split_kv[param]

        # Create object to delegate splitting to.
        if self.params.split_strategy == 'k_fold_cv':
            train_valid_df = split_df[split_df.subset == 'train_valid']
            for f in range(self.splitting.num_folds):
                train_df = train_valid_df[train_valid_df.fold != f]
                valid_df = train_valid_df[train_valid_df.fold == f]
                train_dset = split.select_dset_by_id_list(self.dataset, train_df.cmpd_id.astype(str).values)
                valid_dset = split.select_dset_by_id_list(self.dataset, valid_df.cmpd_id.astype(str).values)
                train_attr = split.select_attrs_by_dset_ids(train_dset, self.attr)
                valid_attr = split.select_attrs_by_dset_ids(valid_dset, self.attr)
                self.train_valid_dsets.append((train_dset, valid_dset))
                self.train_valid_attr.append((train_attr, valid_attr))
        else:
            train_df = split_df[split_df.subset == 'train']
            valid_df = split_df[split_df.subset == 'valid']
            train_dset = split.select_dset_by_id_list(self.dataset, train_df.cmpd_id.astype(str).values)
            valid_dset = split.select_dset_by_id_list(self.dataset, valid_df.cmpd_id.astype(str).values)
            train_attr = split.select_attrs_by_dset_ids(train_dset, self.attr)
            valid_attr = split.select_attrs_by_dset_ids(valid_dset, self.attr)
            self.train_valid_dsets.append((train_dset, valid_dset))
            self.train_valid_attr.append((train_attr, valid_attr))

        test_df = split_df[split_df.subset == 'test']
        self.test_dset = split.select_dset_by_id_list(self.dataset, test_df.cmpd_id.astype(str).values)
        self.test_attr = split.select_attrs_by_dset_ids(self.test_dset, self.attr)

        self.log.warning('Previous dataset split restored')
        return True


    # ****************************************************************************************

    def combined_training_data(self):
        """Returns a DeepChem Dataset object containing data for the combined training & validation compounds.

        Returns:
            combined_dataset (dc.data.Dataset): Dataset containing the combined training
            and validation data.

        Side effects:
            Overwrites the combined_train_valid_data attribute of the ModelDataset with the combined data
        """
        # All of the splits have the same combined train/valid data, regardless of whether we're using
        # k-fold or train/valid/test splitting.
        if self.combined_train_valid_data is None:
            # normally combining one fold is sufficient, but if SMOTE or undersampling is being used
            # just combining the first fold isn't enough
            (train, valid) = self.train_valid_dsets[0]
            combined_X = np.concatenate((train.X, valid.X), axis=0)
            combined_y = np.concatenate((train.y, valid.y), axis=0)
            combined_w = np.concatenate((train.w, valid.w), axis=0)
            combined_ids = np.concatenate((train.ids, valid.ids))

            if self.params.sampling_method=='SMOTE' or self.params.sampling_method=='undersampling':
                # for each successive fold, merge in any new compounds
                # this loop just won't run if there are no additional folds
                for train, valid in self.train_valid_dsets[1:]:
                    fold_ids = np.concatenate((train.ids, valid.ids))
                    new_id_indexes = [i for i in range(len(fold_ids)) if i not in combined_ids]

                    fold_ids = fold_ids[new_id_indexes]
                    fold_X = np.concatenate((train.X, valid.X), axis=0)[new_id_indexes]
                    fold_y = np.concatenate((train.y, valid.y), axis=0)[new_id_indexes]
                    fold_w = np.concatenate((train.w, valid.w), axis=0)[new_id_indexes]

                    combined_X = np.concatenate((combined_X, fold_X), axis=0)
                    combined_y = np.concatenate((combined_y, fold_y), axis=0)
                    combined_w = np.concatenate((combined_w, fold_w), axis=0)
                    combined_ids = np.concatenate((combined_ids, fold_ids))

            self.combined_train_valid_data = NumpyDataset(combined_X, combined_y, w=combined_w, ids=combined_ids)
        return self.combined_train_valid_data

    # ****************************************************************************************

    def has_all_feature_columns(self, dset_df):
        """Compare the columns in dataframe dset_df against the feature columns required by
        the current featurization and descriptor_type param. Returns True if dset_df contains
        all the required columns.

        Args:
            dset_df (DataFrame): Feature matrix

        Returns:
            (Boolean): boolean specifying whether there are any missing columns in dset_df
        """
        missing_cols = set(self.featurization.get_feature_columns()) - set(dset_df.columns.values)
        return (len(missing_cols) == 0)

    # *************************************************************************************

    def get_subset_responses_and_weights(self, subset):
        """Returns a dictionary mapping compound IDs in the given dataset subset to arrays of response values
        and weights.  Used by the perf_data module under k-fold CV.

        Args:
            subset (string): Label of subset, 'train', 'test', or 'valid'

        Returns:
            tuple(response_dict, weight_dict)
                (response_dict): dictionary mapping compound ids to arrays of per-task untransformed response values
                (weight_dict): dictionary mapping compound ids to arrays of per-task weights
        """
        if subset not in self.subset_response_dict:
            if subset in ('train', 'valid', 'train_valid'):
                dataset = self.combined_training_data()
            elif subset == 'test':
                dataset = self.test_dset
            else:
                raise ValueError(f'Unknown dataset subset type "{subset}"')

            response_vals = dict(zip(dataset.ids, self.get_untransformed_responses(dataset.ids)))

            w = dataset.w
            weights = {id: w[i,:] for i, id in enumerate(dataset.ids)}
            self.subset_response_dict[subset] = response_vals
            self.subset_weight_dict[subset] = weights
        return self.subset_response_dict[subset], self.subset_weight_dict[subset]

    # *************************************************************************************

    def update_untransformed_responses(self, ids, y):
        """
        Updates self.untransformed_response_dict with the given ids and y

        Parameters:
        ids (list or np.ndarray): List or array of IDs for which to retrieve untransformed response values.

        y (list or np.ndarray): List or array of responses values.

        Returns:
        None
        """
        self.untransformed_response_dict.update(
            dict(zip(ids, y))
>>>>>>> master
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

<<<<<<< HEAD
    @property
    def assignments(self) -> pd.DataFrame:
        return self._assignments.copy(deep=True)
=======
        Side effects:
            Sets the following attributes in the ModelDataset object:
                dataset: A new featurized DeepChem Dataset.
                n_features: The count of features (int)
                vals: The response col after featurization (np.array)
                attr: A pd.dataframe containing the compound ids and smiles
                input_dataset: This is used for saving splits
        """

        self._create_input_dataset()

        if params is None:
            params = self.params
        load_success = False
        # see if input features have alraedy been calculated
        if params.previously_featurized:
            try:
                self.log.debug("Attempting to load featurized dataset")
                featurized_dset_df = self.input_dataset.load_featurized_data()
                if (params.max_dataset_rows > 0) and (len(featurized_dset_df) > params.max_dataset_rows):
                    featurized_dset_df = featurized_dset_df.sample(n=params.max_dataset_rows)
                featurized_dset_df[params.id_col] = featurized_dset_df[params.id_col].astype(str)

                load_success = True
                should_save = False

            except AssertionError:
                raise
            except Exception as e:  # noqa: BLE001
                self.log.debug(f"Exception when trying to load featurized data:\n{e!s}")
                self.log.info(f"Featurized dataset not previously saved for dataset {self.input_dataset.dataset_name}, creating new")

        # if not, calculate input features
        if not load_success:
            self.log.info(f"Creating new featurized dataset for dataset {self.input_dataset.dataset_name}")
            dset_df = self.input_dataset.load_full_dataset()
            should_save = True
            if (params.max_dataset_rows > 0) and (len(dset_df) > params.max_dataset_rows):
                dset_df = dset_df.sample(n=params.max_dataset_rows).reset_index(drop=True)
                should_save = False
            check_task_columns(params, dset_df)
            _, _, _, _, _, featurized_dset_df = self.featurization.input_featurization.featurize_data(
                                                    dset_df,
                                                    self.featurization.input_data_params,
                                                    self.input_dataset.contains_responses)
            load_success = True

        if should_save and should_persist_featurized_data(params):
            self.input_dataset.save_featurized_data(featurized_dset_df)

        # calculate the embedding
        features, ids, self.vals, self.attr, w, featurized_dset_df = self.featurization.featurize_data(
                                                    featurized_dset_df, params, self.contains_responses)
        self.n_features = self.featurization.get_feature_count()
        self.log.debug("Number of features: " + str(self.n_features))
           
        # Create the DeepChem dataset       
        self.update_untransformed_responses(ids, self.vals)
        self.dataset = NumpyDataset(features, self.vals, ids=ids, w=w)
        # Checking for minimum number of rows
        if len(self.dataset) < params.min_compound_number:
            self.log.warning(f"Dataset of length {len(self.dataset)} is shorter than the required length {params.min_compound_number}")
>>>>>>> master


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
