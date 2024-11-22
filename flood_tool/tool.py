'''Example module in template package.'''

import os

from collections.abc import Sequence
from typing import List

import numpy as np
import pandas as pd

from .geo import *  # noqa: F401, F403

__all__ = [
    'Tool',
    '_data_dir',
    '_example_dir',
    'flood_class_from_postcode_methods',
    'flood_class_from_location_methods',
    'house_price_methods',
    'local_authority_methods',
    'historic_flooding_methods',
]

_data_dir = os.path.join(os.path.dirname(__file__), 'resources')
_example_dir = os.path.join(os.path.dirname(__file__), 'example_data')


# dictionaries with keys of short name and values of long name of
# classification/regression methods

# You should add your own methods here
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBRegressor, XGBClassifier

flood_class_from_postcode_methods = {
    'all_zero_risk': 'All zero risk',
    'fcp_Random_Forest_Classifier': RandomForestClassifier( # This is the best-performance model
        n_estimators=300,
        min_samples_split=5,
        min_samples_leaf=1,
        max_features='log2',
        max_depth=30,
        bootstrap=True
    ),
    'fcp_XGBRegressor': XGBRegressor(
        subsample=0.8,
        reg_lambda=1,
        reg_alpha=1,
        n_estimators=200,
        min_child_weight=1,
        max_depth=7,
        learning_rate=0.2,
        gamma=0.2,
        colsample_bytree=1.0
    )
}

flood_class_from_location_methods = {
    'all_zero_risk': 'All zero risk',
    'fcpl_Random_Forest_Classifier': RandomForestClassifier(
        n_estimators=100,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        max_depth=None,
        bootstrap=False
    ),
    'fcpl_XGBRegressor': XGBRegressor(
        subsample=0.8,
        reg_lambda=1,
        reg_alpha=1,
        n_estimators=200,
        min_child_weight=1,
        max_depth=7,
        learning_rate=0.2,
        gamma=0.2,
        colsample_bytree=1.0
    )
}
historic_flooding_methods = {
    'all_false': 'All False',
    'hf_Random_Forest_Classifier': RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        random_state=42
    ),
    'hf_XGBClassifier': XGBClassifier(
        random_state=42,
        subsample=1.0,
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1
    )
}
house_price_methods = {
    'all_england_median': 'All England median',
    'hp_XGBRegressor' : XGBRegressor(
        n_estimators=200,
        max_depth=10,
        learning_rate=0.1,
        min_child_weight=7,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=42
    )
}
local_authority_methods = {
    'all_nan': 'All NaN',
    'la_Random_Forest_Classifier': RandomForestClassifier(
        n_estimators=50,
        max_depth=15,
        random_state=42
    )
}
methods = {
    "flood_class_from_postcode_methods": [flood_class_from_postcode_methods, 'riskLabel'],
    "flood_class_from_location_methods": [flood_class_from_location_methods, 'riskLabel'],
    "historic_flooding_methods": [historic_flooding_methods, 'historicallyFlooded'],
    "house_price_methods": [house_price_methods, 'medianPrice'],
    "local_authority_methods": [local_authority_methods, 'localAuthority'],
}

IMPUTATION_CONSTANTS = {
    'soilType': 'Unsurveyed/Urban',
    'elevation': 60.0,
    'nearestWatercourse': '',
    'distanceToWatercourse': 80,
    'localAuthority': np.nan
}


class Tool(object):
    '''Class to interact with a postcode database file.'''

    def __init__(self, labelled_unit_data: str = '',
                 unlabelled_unit_data: str = '',
                 sector_data: str = '', district_data: str = '',
                 additional_data: dict = {}):

        '''
        Parameters
        ----------

        unlabelled_unit_data : str, optional
            Filename of a .csv file containing geographic location
            data for postcodes.

        labelled_unit_data: str, optional
            Filename of a .csv containing class labels for specific
            postcodes.

        sector_data : str, optional
            Filename of a .csv file containing information on households
            by postcode sector.

        district_data : str, optional
            Filename of a .csv file containing information on households
            by postcode district.

        additional_data: dict, optional
            Dictionary containing additional .csv files containing addtional
            information on households.
        '''

        # Set defaults if no inputs provided
        if labelled_unit_data == '':
            labelled_unit_data = os.path.join(_data_dir,
                                              'postcodes_labelled.csv')

        if unlabelled_unit_data == '':
            unlabelled_unit_data = os.path.join(_example_dir,
                                                'postcodes_unlabelled.csv')

        if sector_data == '':
            sector_data = os.path.join(_data_dir,
                                       'sector_data.csv')
        if district_data == '':
            district_data = os.path.join(_data_dir,
                                         'district_data.csv')
            
        self._trained_models = {}
        self._result_df = {}
        # store all input data
        self.unlabelled_unit_data = pd.read_csv(unlabelled_unit_data)
        self.sector_data = pd.read_csv(sector_data)
        self.district_data = pd.read_csv(district_data)
        self._postcodedb = pd.read_csv(labelled_unit_data)

        # reference dictionary for probabilities
        self._class_to_flood_prob = {7: 0.05,  # note class 7 is >= 5%. Given label is the lower bound.
                               6: 0.03,
                               5: 0.02,
                               4: 0.01,
                               3: 0.005,
                               2: 0.002,
                               1: 0.001}  # note class 1 is <= 0.1%. Given label is the upper bound.


    # Define a function for data processing
    def _get_train_test_data(self, model):
        """
        Prepares training and testing data for a given model by processing features,
        handling missing values, and applying transformations.

        Parameters
        ----------
        model : str
            The key identifying the model type. Must match one of the predefined
            method groups such as `flood_class_from_postcode_methods`, 
            `flood_class_from_location_methods`, `historic_flooding_methods`,
            `local_authority_methods`, or `house_price_methods`.

        Returns
        -------
        tuple
            A tuple containing:
            - X_train : pandas.DataFrame
                The transformed feature set for training.
            - X_test : pandas.DataFrame
                The transformed feature set for testing.
            - y : pandas.Series
                The target variable for training.

        Raises
        ------
        ValueError
            If the provided model key is not found in any of the predefined method groups.

        Notes
        -----
        - This function builds pipelines to preprocess features, including logarithmic,
        scaling, standardization, one-hot encoding, and frequency encoding.
        - Handles missing values and outliers based on the model type.
        - Generates additional interaction features (e.g., multiplication and division
        interactions between `easting` and `northing`).

        Examples
        --------
        Example usage of `_get_train_test_data`:

        >>> tool = Tool()
        >>> X_train, X_test, y = tool._get_train_test_data("hf_Random_Forest_Classifier")
        >>> print(X_train.shape, X_test.shape, y.shape)
        (1000, 20) (300, 20) (1000,)
        """
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, FunctionTransformer
        from sklearn.base import BaseEstimator, TransformerMixin
        from sklearn.compose import ColumnTransformer
        import numpy as np

        class FrequencyEncoder(BaseEstimator, TransformerMixin):
            def __init__(self):
                self.freq_map = {} 

            def fit(self, X, y=None):
                for col in X.columns:
                    self.freq_map[col] = X[col].value_counts(normalize=True).to_dict()
                return self

            def transform(self, X):
                X_transformed = X.copy()
                for col in X.columns:
                    if col in self.freq_map:
                        X_transformed[col] = X[col].map(self.freq_map[col]).fillna(0) 
                return X_transformed    

        def build_pipeline(log_features, scale_features, standard_features, onehot_features, frequency_features):
            log_transformer = Pipeline([('log', FunctionTransformer(np.log1p, validate=True))])
            scale_transformer = Pipeline([('scale', RobustScaler())])
            standard_transformer = Pipeline([('standard', StandardScaler())])
            onehot_transformer = Pipeline([('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
            frequency_transformer = Pipeline([('frequency', FrequencyEncoder())])

            return ColumnTransformer(
                transformers=[
                    ('log', log_transformer, log_features),
                    ('scaler', scale_transformer, scale_features),
                    ('standard', standard_transformer, standard_features),
                    ('onehot', onehot_transformer, onehot_features),
                    ('frequency', frequency_transformer, frequency_features)
                ]
            )

        def outlier_handling(X_train):
            lower_limit = X_train['medianPrice'].quantile(0.05)
            upper_limit = X_train['medianPrice'].quantile(0.95)
            mask = (X_train['medianPrice'] >= lower_limit) & (X_train['medianPrice'] <= upper_limit)
            
            X_train = X_train[mask]
            return X_train

        df = self._postcodedb.copy()
        df['mulitiplication_interaction'] = df['easting'] * df['northing']
        df['division_interaction'] = df['easting'] / df['northing']
        X_test = self.unlabelled_unit_data.copy(deep=True)

        if model in flood_class_from_postcode_methods.keys():
            target_column = 'riskLabel'
            drop_columns = ['riskLabel', 'medianPrice', 'historicallyFlooded', 'nearestWatercourse']

        elif model in flood_class_from_location_methods.keys():
            target_column = 'riskLabel'
            drop_columns = ['riskLabel', 'medianPrice', 'historicallyFlooded', 'nearestWatercourse']

        elif model in historic_flooding_methods.keys():
            target_column = 'historicallyFlooded'
            drop_columns = ['historicallyFlooded', 'riskLabel', 'medianPrice', 'nearestWatercourse']

        elif model in local_authority_methods.keys():
            target_column = 'localAuthority'
            drop_columns = ['localAuthority', 'riskLabel', 'medianPrice', 'historicallyFlooded', 'nearestWatercourse']

        elif model in house_price_methods.keys():
            target_column = 'medianPrice'
            drop_columns = ['riskLabel', 'medianPrice', 'historicallyFlooded', 'nearestWatercourse']

        else:
            raise ValueError(f"Model {model} not found in methods.")

        df = df.set_index('postcode')
        y = df[target_column].copy()
        X = df
        if model in house_price_methods:
            X = self.impute_missing_values(X, method='mean')
            X = outlier_handling(X)
            y = X[target_column].copy()

        X = X.drop(columns=drop_columns, errors='ignore')

        X_test = X_test.set_index('postcode')
        X_test['mulitiplication_interaction'] = X_test['easting'] * X_test['northing']
        X_test['division_interaction'] = X_test['easting'] / X_test['northing']

        if model in local_authority_methods.keys():
            X_test = X_test.drop(columns=['nearestWatercourse', 'localAuthority'])
        else:
            X_test = X_test.drop(columns=['nearestWatercourse'])

        log_features = ['distanceToWatercourse']
        scale_features = ['easting', 'northing', 'elevation']
        standard_features = ['distanceToWatercourse', 'mulitiplication_interaction', 'division_interaction']
        onehot_features = ['soilType']
        frequency_features = ['localAuthority']

        if (model in flood_class_from_postcode_methods or 
            model in flood_class_from_location_methods or
            model in house_price_methods):
            pipeline = build_pipeline(log_features, scale_features, standard_features, onehot_features, frequency_features)
        else:
            num_features = X.select_dtypes(include=['float64', 'int64']).columns
            cat_features = X.select_dtypes(include=['object']).columns

            pipeline = ColumnTransformer([
                ('num', Pipeline([('scaler', StandardScaler())]), num_features),
                ('cat', Pipeline([('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), cat_features)
            ])

        X_train = pipeline.fit_transform(X)
        X_test = pipeline.transform(X_test)

        X_train = pd.DataFrame(X_train)
        X_test = pd.DataFrame(X_test)
        return X_train, X_test, y

    
    # Define another function for updating labeled data
    def _update_labels(self, update_labels):
        """
        Update labeled data
        """
        try:
            new_data = pd.read_csv(update_labels)
            required_columns = ['postcode', 'localAuthority', 'riskLabel', 'medianPrice', 'historicallyFlooded']
            if not set(required_columns).issubset(new_data.columns):
                raise ValueError(f"The file {update_labels} does not contain required columns: {required_columns}")
            self._postcodedb = new_data

        except Exception as error:
            print(f"Error updating labelled data: {error}")


    def fit(self, models: List = [], update_labels: str = '',
        update_hyperparameters: bool = False, **kwargs):
        """
        Fit/train specified models using a labeled dataset and make predictions on test data.

        This method updates the labeled data if a new dataset is provided, trains the specified
        models using the labeled dataset, and makes predictions on the test data. Optionally,
        hyperparameters for the models can be updated during training.

        Parameters
        ----------
        models : list of str, optional
            List of model keys to train. If not provided, all available models
            will be trained by default.
        update_labels : str, optional
            Path to a .csv file containing an updated labeled dataset. If provided,
            the labeled dataset will be updated before training.
        update_hyperparameters : bool, optional
            Whether to allow hyperparameter tuning for the models during training. Default is False.
        **kwargs : dict
            Additional hyperparameters to pass to the models during training, if applicable.

        Returns
        -------
        None
            This method does not return a value but updates the trained model objects and 
            stores the combined prediction DataFrame in `self._result_df`.

        Raises
        ------
        ValueError
            If a specified model key is not found in any predefined model groups.
        RuntimeError
            If predictions fail or the data is improperly formatted.

        Notes
        -----
        - The method first updates the labeled dataset if `update_labels` is provided.
        - Training is performed on the labeled dataset, and predictions are made on
        the test dataset stored in `self.unlabelled_unit_data`.
        - For classification models in `historic_flooding_methods`, predictions are 
        thresholded using predefined probabilities.
        - Results are stored as a combined DataFrame with test predictions and labeled
        data merged together.

        Examples
        --------
        Example usage of `fit` method:

        >>> tool = Tool()
        >>> tool.fit(models=["hf_Random_Forest_Classifier", "hf_XGBClassifier"], 
                    update_labels="updated_labels.csv",
                    update_hyperparameters=True, max_depth=10, n_estimators=200)
        >>> result = tool._result_df["hf_Random_Forest_Classifier"]
        >>> print(result.head())
        """
        # Update labelled data if provided
        if update_labels:
            print('Updating labelled sample file...')
            self._update_labels(update_labels)

        if models == []:
            models = list(flood_class_from_postcode_methods.keys()) + list(flood_class_from_location_methods.keys()) + list(historic_flooding_methods.keys()) + list(local_authority_methods.keys()) + list(house_price_methods.keys()) 

        # Loop through each model
        for model in models:
            print(f"Processing model: {model}")

            # Prepare train-test data for the modelS
            X_train, X_test, y_train = self._get_train_test_data(model)

            # Retrieve the corresponding model object
            dictionary = None
            for method_group in methods.values():
                method_dict = method_group[0]
                target_column = method_group[1]

                if model in method_dict:
                    dictionary = (method_dict, target_column)
                    break

            if dictionary is None:
                raise ValueError(f"Model {model} not found in methods.")
            
            model_obj = dictionary[0][model]

            if isinstance(model_obj, str):
                continue

            # Update hyperparameters if required
            if update_hyperparameters:
                print(f"Tuning hyperparameters for {model}...")
                if hasattr(model_obj, "set_params"):
                    model_obj.set_params(**kwargs)

            # Train the model
            print(f"Training model: {model}...")

            model_obj.fit(X_train, y_train)
            self._trained_models[model] = model_obj
            print(f"Model {model} trained successfully.")

            # Predict on test data for different situations
            if model in historic_flooding_methods.keys():
                def predict_threshold(model_obj, X, threshold):
                    y_prob = model_obj.predict_proba(X)[:,1]
                    y_pred = [1 if i > threshold else 0 for i in y_prob]
                    return y_pred
                
                # adjust threshold
                if model == 'hf_Random_Forest_Classifier':
                    y_test_pred = predict_threshold(model_obj, X_test, 0.22219260161766372)
                elif model == 'hf_XGBClassifier':
                    y_test_pred = predict_threshold(model_obj, X_test, 0.27578145265579224)

            else:
                y_test_pred = model_obj.predict(X_test)

            if all(isinstance(x, (str)) for x in y_test_pred):
                pass
            else:
                y_test_pred = np.round(y_test_pred).astype(int)

            target_column = dictionary[1]  # e.g., 'riskLabel', 'historicallyFlooded'

            result_df = self.unlabelled_unit_data.copy(deep=True)
            result_df[target_column] = y_test_pred

            # Merge with labelled data (self._postcodedb)
            label_data = self._postcodedb.copy(deep=True)
            combined_df = pd.concat([label_data, result_df], axis=0).set_index('postcode')
            combined_df = combined_df[~combined_df.index.duplicated(keep='first')]

            # Store the combined DataFrame in the dictionary
            self._result_df[model] = combined_df


    def lookup_easting_northing(self, postcodes: Sequence,
                                dtype: np.dtype = np.float64) -> pd.DataFrame:
        '''
        Get a dataframe of OS eastings and northings from a sequence of
        input postcodes in the labelled or unlabelled datasets.

        Parameters
        ----------

        postcodes: sequence of strs
            Sequence of postcodes.

        dtype: numpy.dtype, optional
            Data type of the easting and northing columns.

        Returns
        -------

        pandas.DataFrame
            DataFrame containing columns of 'easthing' and 'northing',
            indexed by the input postcodes. Invalid postcodes (i.e. those
            not in the available postcodes file) return as NaN.

        Examples
        --------

        >>> tool = Tool()
        >>> results = tool.lookup_easting_northing(['RH16 2QE'])
        >>> results  # doctest: +NORMALIZE_WHITESPACE
                   easting  northing
        RH16 2QE  535295.0  123643.0
        >>> results = tool.lookup_easting_northing(['RH16 2QE', 'AB1 2PQ'])
        >>> results  # doctest: +NORMALIZE_WHITESPACE
                   easting  northing
        RH16 2QE  535295.0  123643.0
        AB1 2PQ        NaN       NaN
        '''
        # Consider the situation of empty input
        if len(postcodes) == 0:
            return pd.DataFrame(columns=['easting', 'northing'], index=postcodes).astype(dtype)

        # Make sure the existence of required columns
        if not {'easting', 'northing'}.issubset(self._postcodedb.columns):
            raise ValueError(" 'easting' and 'northing' columns are missing.")

        postcodes = pd.Index(postcodes)

        frame = self._postcodedb.copy()
        frame = frame.set_index('postcode')
        frame = frame.reindex(postcodes)

        return frame.loc[postcodes, ['easting', 'northing']].astype(dtype)


    def lookup_lat_long(self, postcodes: Sequence,
                        dtype: np.dtype = np.float64) -> pd.DataFrame:
        '''
        Get a Pandas dataframe containing GPS latitude and longitude
        information for a sequence of postcodes in the labelled or
        unlabelled datasets.

        Parameters
        ----------

        postcodes: sequence of strs
            Sequence of postcodes.

        dtype: numpy.dtype, optional
            Data type of the latitude and longitude columns.

        Returns
        -------

        pandas.DataFrame
            DataFrame containing only WGS84 latitude and longitude pairs for
            the input postcodes. Missing/Invalid postcodes (i.e. those not in
            the input unlabelled postcodes file) return as NaNs in the latitude
            and longitude columns.

        Examples
        --------
        >>> tool = Tool()
        >>> tool.lookup_lat_long(['M34 7QL']) # doctest: +SKIP
                latitude  longitude
        postcode
        M34 7QL  53.4461    -2.0997
        '''
        # INCOMPLETE: continue your work here

        # Considering the empty input situation
        if len(postcodes) == 0:
            return pd.DataFrame(columns=['latitude', 'longitude'],
                            index=postcodes, dtype=dtype)
        # Use the previous function to find the easting and northing data
        easting_northing = self.lookup_easting_northing(postcodes)

        # Call the function from geo.py
        latitudes, longitudes = get_gps_lat_long_from_easting_northing(
            east=easting_northing['easting'], north=easting_northing['northing'],dtype=dtype)

        return pd.DataFrame({'longitude': longitudes, 'latitude':latitudes},
                            index=postcodes, dtype=dtype)


    def impute_missing_values(self, dataframe: pd.DataFrame,
                              method: str = 'knn',
                              constant_values: dict = IMPUTATION_CONSTANTS
                              ) -> pd.DataFrame:
        '''
        Impute missing values in a dataframe.

        Parameters
        ----------

        dataframe : pandas.DataFrame
            DataFrame (in the format of the unlabelled postcode data)
            potentially containing missing values as NaNs, or with missing
            columns.

        method : str, optional
            Method to use for imputation. Options include:
            - 'mean', to use the mean for the labelled dataset
            - 'constant', to use a constant value for imputation
            - 'knn' to use k-nearest neighbours imputation from the
              labelled dataset

        constant_values : dict, optional
            Dictionary containing constant values to
            use for imputation in the format {column_name: value}.
            Only used if method is 'constant'.

        Returns
        -------

        pandas.DataFrame
            DataFrame with missing values imputed.

        Examples
        --------

        >>> tool = Tool()
        >>> missing = os.path.join(_example_dir, 'postcodes_missing_data.csv')
        >>> data = pd.read_csv(missing)
        >>> data = tool.impute_missing_values(data)  # doctest: +SKIP
        '''
        # INCOMPLETE: continue your work here. Feel free to add more
        # methods for imputation. If you do, remember to update the docstring
        from sklearn.impute import SimpleImputer, KNNImputer
        from sklearn.neighbors import NearestNeighbors
        from scipy.stats import mode

        # Check the correct form of the input
        if not isinstance(dataframe, pd.DataFrame):
            raise ValueError("Input must be a pandas DataFrame.")
        
        # Check if the method is correct
        if method not in ['mean', 'constant', 'knn']:
            raise ValueError(f"Unsupported method '{method}'. Choose from 'mean', 'constant', or 'knn'.")

        # Make sure all necessary columns are present
        for column in constant_values.keys():
            if column not in dataframe.columns:
                dataframe[column] = np.nan
        
        # Find nuemrical columns and categorical columns
        dataframe = dataframe.reset_index(drop=True) # Reset index
        numeric_cols = dataframe.select_dtypes(include=['number']).columns
        categorical_cols = dataframe.select_dtypes(exclude=['number']).columns

        if method == 'mean':
            # Numerical columns by mean
            if len(numeric_cols) > 0:
                num_imputer = SimpleImputer(strategy='mean')
                dataframe[numeric_cols] = num_imputer.fit_transform(dataframe[numeric_cols])

            # Categorical columns by most_frequent
            if len(categorical_cols) > 0:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                dataframe[categorical_cols] = cat_imputer.fit_transform(dataframe[categorical_cols])

        elif method == 'constant':
            for column, value in constant_values.items():
                if column in dataframe.columns:
                    dataframe[column].fillna(value, inplace=True)

        elif method == 'knn':
            imputer = KNNImputer(n_neighbors=5)
            dataframe[numeric_cols] = imputer.fit_transform(dataframe[numeric_cols])

            # KNN cannot be used for categorical data. 
            # Instead, we can use KNN to geographic feature and then use mode as imputer.
            dataframe[categorical_cols] = dataframe[categorical_cols].replace(to_replace=['', ' '], value=np.nan)

            # Take out the geographic features
            geographic_features = dataframe[['easting', 'northing']]

            # Basing on the location, use the categorical data of other nearby data to fill the nan 
            knn_model = NearestNeighbors(n_neighbors=5).fit(geographic_features)
            distances, neighbors = knn_model.kneighbors(geographic_features)
            for col in categorical_cols:
                # Boolean mask
                missing_mask = dataframe[col].isnull()
                for idx, is_missing in enumerate(missing_mask):
                    if is_missing:
                        # Set a boolean in order to run the for loop
                        filled = False
                        for neighbor_idx, distance in zip(neighbors[idx], distances[idx]):
                            if distance == 0:  # Skip itself
                                continue
                            neighbor_value = dataframe.iloc[neighbor_idx][col]
                            if not pd.isnull(neighbor_value):  # Find the neighbors which have the categorical data
                                dataframe.at[idx, col] = neighbor_value
                                filled = True
                                break
                        if not filled:
                            if col == 'soilType':
                                dataframe.at[idx, col] = 'Unsurveyed/Urban' # From Constant method
                            elif col == 'nearestWatercourse':
                                most_frequent_value = dataframe['nearestWatercourse'].mode()[0]  # Find the most frequent data
                                dataframe.at[idx, col] = most_frequent_value
                            elif col == 'localAuthority':
                                most_frequent_value = dataframe['localAuthority'].mode()[0]  # Find the most frequent data
                                dataframe.at[idx, col] = most_frequent_value 

        return dataframe


    def predict_flood_class_from_postcode(self, postcodes: Sequence[str],
                                          method: str = 'all_zero_risk'
                                          ) -> pd.Series:
        """
        Predict flood probability classification for a collection of postcodes.

        This method generates predictions of flood risk classifications for a given
        list of postcode units, using the specified classification method. If the
        method is 'all_zero_risk', the function assigns a default classification to
        all postcodes. For trained models, it retrieves predictions from the results
        stored in `self._result_df`.

        Parameters
        ----------
        postcodes : sequence of str
            A sequence (e.g., list or array) of postcode units to generate predictions for.
        method : str, optional
            The classification method to use. Must be a key in the 
            `flood_class_from_postcode_methods` dictionary or 'all_zero_risk'.
            Default is 'all_zero_risk'.

        Returns
        -------
        pandas.Series
            A Series of flood risk classification labels indexed by the provided
            postcodes. For postcodes not present in the trained model's result data,
            the method assigns `NaN` as the value.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the result DataFrame for the specified method is missing or if the
            target column for predictions is not present in the result DataFrame.

        Notes
        -----
        - If 'all_zero_risk' is specified as the method, the function assigns a 
        default classification of 1 to all postcodes.
        - For trained models, the function retrieves predictions from 
        `self._result_df` based on the specified method.
        """

        if method == 'all_zero_risk':
            return pd.Series(
            data=np.ones(len(postcodes), int),
            index=np.asarray(postcodes),
            name='riskLabel',
        )
    
        if method not in self._trained_models:
            raise RuntimeError(f"Model {method} is not trained. Please call `fit()` first.")
        
        if method not in self._result_df:
            raise ValueError(f"No result DataFrame found for the method: {method}")

        result_df = self._result_df[method]

        dictionary = next(d for d in methods.values() if method in d[0])
        target_column = dictionary[1]  # e.g., 'riskLabel', 'historicallyFlooded'

        if target_column not in result_df.columns:
            raise ValueError(f"Target column '{target_column}' not found in result DataFrame for method: {method}")

        postcodes = pd.Series(postcodes).drop_duplicates()

        predictions = result_df.get(target_column, pd.Series(index=postcodes))

        predictions = predictions.reindex(postcodes, fill_value=np.nan)
 
        return pd.Series(predictions, name=target_column)


    def lookup_postcode(self, eastings: Sequence[float], northings: Sequence[float],
                    dtype: np.dtype = np.float64) -> pd.Series:
        """
        Get postcodes corresponding to sequences of OS eastings and northings.

        Parameters
        ----------
        eastings : Sequence[float]
            Sequence of easting values.
        northings : Sequence[float]
            Sequence of northing values.
        dtype : numpy.dtype, optional
            Data type of the easting and northing columns.

        Returns
        -------
        pandas.Series
            Series containing postcodes indexed by the input coordinates.
            Invalid coordinates (i.e., those not in the available postcodes
            file) return as NaN.

        Examples
        --------
        >>> tool = Tool()
        >>> results = tool.lookup_postcode([535295, 400000], [123643, 800000])
        >>> results  # doctest: +NORMALIZE_WHITESPACE
        0    RH16 2QE
        1    AB12 3CD
        dtype: object
        >>> results = tool.lookup_postcode([535295, 999999], [123643, 999999])
        >>> results  # doctest: +NORMALIZE_WHITESPACE
        0    RH16 2QE
        1         NaN
        dtype: object
        """
        # Ensure input sequences have the same length
        if len(eastings) != len(northings):
            raise ValueError("Input sequences 'eastings' and 'northings' must have the same length.")

        # Ensure required columns exist in _postcodedb
        if not {'postcode', 'easting', 'northing'}.issubset(self._postcodedb.columns):
            raise ValueError("'postcode', 'easting', and 'northing' columns are missing in the database.")

        # Create a DataFrame from the input sequences
        coordinates = pd.DataFrame({
            'easting': eastings,
            'northing': northings
        }).astype(dtype)

        # Perform a merge to find matching postcodes
        frame = self._postcodedb[['postcode', 'easting', 'northing']].copy()
        result = pd.merge(coordinates, frame, on=['easting', 'northing'], how='left')

        # Return the postcodes, with index matching the input
        return pd.Series(result['postcode'].values, index=range(len(eastings)), name='postcode')


    def predict_flood_class_from_OSGB36_location(
            self, eastings: Sequence[float], northings: Sequence[float],
            method: str = 'all_zero_risk') -> pd.Series:
        '''
        Predict flood probability classification for a collection of locations.

        This method generates flood risk classification predictions for a given
        set of geographic coordinates specified as eastings and northings on the
        Ordnance Survey National Grid (OSGB36) datum. If the method is 'all_zero_risk',
        it assigns a default classification to all locations. For trained models,
        it retrieves predictions based on the nearest neighbor in the result dataset.

        Parameters
        ----------
        eastings : sequence of float
            Sequence of OSGB36 easting coordinates.
        northings : sequence of float
            Sequence of OSGB36 northing coordinates.
        method : str, optional
            The classification method to use. Must be a key in the 
            `flood_class_from_location_methods` dictionary or 'all_zero_risk'.
            Default is 'all_zero_risk'.

        Returns
        -------
        pandas.Series
            A Series of flood risk classification labels indexed by location tuples
            in the form `(easting, northing)`. For locations where predictions are
            not available, `NaN` is returned.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the result DataFrame for the specified method is missing or does not
            contain the required columns ('easting', 'northing', target_column).

        Notes
        -----
        - If the method is 'all_zero_risk', the function assigns a default classification
        of 1 to all locations.
        - For trained models, the function uses a KDTree for nearest neighbor search
        to match the input locations with the result dataset.
        - The returned predictions are indexed by the input `(easting, northing)` tuples.
        '''
        from scipy.spatial import KDTree
        if method == 'all_zero_risk':
            return pd.Series(
                data=np.ones(len(eastings), int),
                index=[(est, nth) for est, nth in zip(eastings, northings)],
                name='riskLabel',
            )
        elif method not in self._trained_models:
            raise RuntimeError(f"Model {method} is not trained. Please call `fit()` before `predict()`.")
        elif method in self._result_df:
            result_df = self._result_df[method]
        else:
            raise ValueError(f"No result DataFrame found for the method: {method}")
        
        # Retrieve target column
        dictionary = next(d for d in methods.values() if method in d[0])
        target_column = dictionary[1]  # e.g., 'riskLabel', 'historicallyFlooded'

        # Ensure necessary columns exist
        if not {'easting', 'northing', target_column}.issubset(result_df.columns):
            raise ValueError(f"Result DataFrame for method {method} must contain 'easting', 'northing', and {target_column}.")
    
        # Build KDTree for nearest neighbor search
        kdtree = KDTree(result_df[['easting', 'northing']].values)
        input_coordinates = np.column_stack((eastings, northings))

        # Query KDTree for nearest neighbors
        _ , indices = kdtree.query(input_coordinates, k=1)

        # Extract predictions based on nearest neighbors
        predictions = result_df.iloc[indices][target_column].values

        # Return results as a pandas Series with (easting, northing) as index
        return pd.Series(
            data=predictions,
            index=[(est, nth) for est, nth in zip(eastings, northings)],
            name=target_column,
        )


    def predict_flood_class_from_WGS84_locations(
            self, longitudes: Sequence[float], latitudes: Sequence[float],
            method: str = 'all_zero_risk') -> pd.Series:
        '''
        Predict flood probability classification for a collection of WGS84 locations.

        This method generates flood risk classification predictions for a given
        set of geographic coordinates specified as WGS84 longitudes and latitudes.
        If the method is 'all_zero_risk', it assigns a default classification to
        all locations. For trained models, it first converts WGS84 coordinates
        to OSGB36 coordinates and then retrieves predictions based on the transformed
        coordinates.

        Parameters
        ----------
        longitudes : sequence of float
            A sequence of WGS84 longitude coordinates.
        latitudes : sequence of float
            A sequence of WGS84 latitude coordinates.
        method : str, optional
            The classification method to use. Must be a key in the
            `flood_class_from_location_methods` dictionary or 'all_zero_risk'.
            Default is 'all_zero_risk'.

        Returns
        -------
        pandas.Series
            A Series of flood risk classification labels multi-indexed by location
            tuples in the form `(longitude, latitude)`. For locations where predictions
            are not available, `NaN` is returned.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the transformation from WGS84 to OSGB36 coordinates fails or produces
            invalid results.

        Notes
        -----
        - If the method is 'all_zero_risk', the function assigns a default classification
        of 1 to all locations.
        - For trained models, WGS84 coordinates are first transformed to OSGB36
        coordinates using the `get_easting_northing_from_gps_lat_long` function.
        - Predictions are generated using the OSGB36 coordinates and the method
        `predict_flood_class_from_OSGB36_location`.
        '''

        if method == 'all_zero_risk':
            idx = pd.MultiIndex.from_tuples([(lng, lat) for lng, lat in
                                             zip(longitudes, latitudes)])
            return pd.Series(
                data=np.ones(len(longitudes), int),
                index=idx,
                name='riskLabel',
            )
        elif method not in self._trained_models:
            raise RuntimeError(f"Model {method} is not trained. Please call `fit()` before `predict()`.")
        
        easting, northing = get_easting_northing_from_gps_lat_long(latitudes, longitudes)
        # Predict flood classes using postcodes
        predictions = self.predict_flood_class_from_OSGB36_location(easting, northing, method=method)

        # Adjust index to be (easting, northing) tuples
        predictions.index = [(lng, lat) for lng, lat in zip(longitudes, latitudes)]

        return predictions        


    def predict_median_house_price(
            self, postcodes: Sequence[str],
            method: str = 'all_england_median'
            ) -> pd.Series:
        '''
        Predict median house prices for a collection of postcodes.

        This method generates estimates of median house prices for the given
        postcodes using the specified regression method. If the method is
        'all_england_median', the function assigns the median house price
        from the entire dataset to all postcodes. For trained regression models,
        it retrieves predictions from the results stored in `self._result_df`.

        Parameters
        ----------
        postcodes : sequence of str
            A sequence (e.g., list or array) of postcode units to generate predictions for.
        method : str, optional
            The regression method to use. Must be a key in the
            `house_price_methods` dictionary or 'all_england_median'.
            Default is 'all_england_median'.

        Returns
        -------
        pandas.Series
            A Series of median house price estimates indexed by postcodes.
            For postcodes not present in the trained model's result data,
            the method assigns `NaN` as the value.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the result DataFrame for the specified method is missing or does
            not contain the required target column.

        Notes
        -----
        - If the method is 'all_england_median', the function assigns the median
        house price from the labeled dataset to all postcodes.
        - For trained models, predictions are retrieved based on the specified method.
        - If the model specified by `method` is not trained, the function
        automatically calls `self.fit()` to train the model.
        '''

        if method not in self._trained_models:
            print(f"Model {method} not found. Training model...")
            # If the model isn't trained, call fit to train it
            self.fit(models=[method])
        
        if method == 'all_england_median':
            median_price = self._postcodedb['medianPrice'].median()
            return pd.Series(
                data=[median_price] * len(postcodes),
                index=postcodes,
                name='medianPrice',
            )
        if method == 'hp_XGBRegressor':
            if method not in self._trained_models:
                raise RuntimeError(f"Model {method} is not trained. Please call `fit()` before `predict()`.")
            if method in self._result_df:
                result_df = self._result_df[method]
            else:
                raise ValueError(f"No result DataFrame found for the method: {method}")
            
            dictionary = next(d for d in methods.values() if method in d[0])
            target_column = dictionary[1]
            
            prediction = result_df.loc[postcodes, target_column].reindex(postcodes, fill_value=np.nan)

            return pd.Series(prediction, name=target_column)


    def predict_local_authority(
        self, eastings: Sequence[float], northings: Sequence[float],
        method: str = 'all_nan'
    ) -> pd.Series:
        '''
        Predict local authorities for a sequence of OSGB36 locations.

        This method generates predictions for the local authorities associated with
        a given set of OSGB36 coordinates (eastings and northings). If the method is
        'all_nan', it assigns `NaN` to all input locations. For trained models, it
        retrieves predictions based on the nearest neighbor in the result dataset.

        Parameters
        ----------
        eastings : sequence of float
            A sequence of OSGB36 easting coordinates.
        northings : sequence of float
            A sequence of OSGB36 northing coordinates.
        method : str, optional
            The classification method to use. Must be a key in the 
            `local_authority_methods` dictionary or 'all_nan'.
            Default is 'all_nan'.

        Returns
        -------
        pandas.Series
            A Series of predicted local authorities for the input locations, indexed
            by multi-index tuples in the form `(easting, northing)`.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the result DataFrame for the specified method is missing or does not
            contain the required columns ('easting', 'northing', 'localAuthority').

        Notes
        -----
        - If the method is 'all_nan', the function assigns `NaN` to all locations.
        - For trained models, the method uses a KDTree for nearest neighbor search
        to find the closest location in the result dataset and retrieve predictions.
        - The returned predictions are indexed by the input `(easting, northing)` tuples.
        '''
        from scipy.spatial import KDTree

        if method == 'all_nan':
            idx = pd.MultiIndex.from_tuples([(est, nth) for est, nth in
                                             zip(eastings, northings)])
            return pd.Series(
                data=np.full(len(eastings), np.nan),
                index=idx,
                name='localAuthority',
            )
        elif method not in self._trained_models:
            raise RuntimeError(f"Model {method} is not trained. Please call `fit()` first.")
        
        elif method in self._trained_models:
            result_df = self._result_df[method]

        else:
            raise ValueError(f"No result DataFrame found for the method: {method}")
        
        result_df['(easting, northing)'] = list(zip(result_df['easting'], result_df['northing']))
        result_df.set_index('(easting, northing)', inplace=True)

        index_array = np.array(result_df.index.to_list())

        kdtree = KDTree(index_array)
        input_coordinates = np.column_stack((eastings, northings))
        _, indices = kdtree.query(input_coordinates, k=1)
        predicted_local_authorities = result_df.iloc[indices]['localAuthority'].values

        multiindex = pd.MultiIndex.from_tuples(
            [(e, n) for e, n in zip(eastings, northings)],
            names=['easting', 'northing']
        )
        result = pd.Series(predicted_local_authorities, index=multiindex, name='localAuthority')
    
        return result


    def predict_historic_flooding(
            self, postcodes: Sequence[str],
            method: str = 'all_false'
            ) -> pd.Series:
        '''
        Predict whether a collection of postcodes has experienced historic flooding.

        This method generates predictions indicating whether a given list of postcodes
        has historically experienced flooding. If the method is 'all_false', it assigns
        `False` to all postcodes. For trained classification models, it retrieves predictions
        from the results stored in `self._result_df`.

        Parameters
        ----------
        postcodes : sequence of str
            A sequence (e.g., list or array) of postcode units to generate predictions for.
        method : str, optional
            The classification method to use. Must be a key in the
            `historic_flooding_methods` dictionary or 'all_false'.
            Default is 'all_false'.

        Returns
        -------
        pandas.Series
            A Series indicating whether each postcode has experienced historic flooding,
            indexed by the postcodes. Missing postcodes are assigned `NaN`.

        Raises
        ------
        RuntimeError
            If the specified method is not trained or not found in `self._trained_models`.
        ValueError
            If the result DataFrame for the specified method is missing or does not
            contain the required target column.

        Notes
        -----
        - If the method is 'all_false', the function assigns `False` to all postcodes.
        - For trained models, the function retrieves predictions based on the specified method.
        - Predictions for postcodes not present in the result dataset are filled with `NaN`.
        '''

        if method == 'all_false':
            return pd.Series(
                data=np.full(len(postcodes), False),
                index=np.asarray(postcodes),
                name='historicallyFlooded',
            )
        
        elif method not in self._trained_models:
            raise RuntimeError(f"Model {method} is not trained. Please call `fit()` before `predict()`.")
        
        elif method in self._trained_models:
            result_df = self._result_df[method]
            
        else:
            raise ValueError(f"No result DataFrame found for the method: {method}")
        
        # Determine the target column name for predictions
        dictionary = next(d for d in methods.values() if method in d[0])
        target_column = dictionary[1]  # e.g., 'riskLabel', 'historicallyFlooded'

        # Handle missing postcodes in the result DataFrame
        if target_column not in result_df.columns:
            raise ValueError(f"Target column '{target_column}' not found in result DataFrame for method: {method}")

        # Extract predictions for the specified postcodes
        predictions = result_df.loc[postcodes, target_column]

        # Handle missing predictions by filling NaN for missing postcodes
        predictions = predictions.reindex(postcodes, fill_value=np.nan)

        return pd.Series(data=predictions, name='historicallyFlooded')


    def estimate_total_value(self, postal_data: Sequence[str], 
                             prediction_method = 'all_england_median',
                             imputation_method = 'knn') -> pd.Series:
        '''
        Return a series of estimates of the total property values
        of a sequence of postcode units or postcode sectors.

        The estimate is based on the median house price for the area and an
        estimate of the number of properties it contains.

        Parameters
        ----------

        postal_data : sequence of strs
            Sequence of postcode units or postcode sectors (either
            may be used).
        imputation_method : str (optional)
            The strategy to impute missing values in the house price 
            data with. One of `knn`, `most_frequent`, `mean`, or 
            another strategy recognised by sklearn's SimpleImputer.


        Returns
        -------

        pandas.Series
            Series of total property value estimates indexed by locations.
        '''
        # get reference data, with which we can look up medianPrice

        # labelled data is missing some median price values - predict these using the requested method
        labelled = self._postcodedb[['postcode', 'medianPrice']]
        labelled_missing = labelled[labelled['medianPrice'].isna()]
        labelled_missing.loc[:,'medianPrice'] = self.predict_median_house_price(labelled_missing['postcode'], 
                                                                          method = prediction_method)
        
        # impute missing data in other columns
        unlabelled = self.impute_missing_values(self.unlabelled_unit_data, method = imputation_method)
        unlabelled['medianPrice'] = self.predict_median_house_price(unlabelled['postcode'], 
                                                                    method = prediction_method) 

        house_price_data = pd.concat([labelled, unlabelled[['postcode','medianPrice']]])

        # get sector data for reference
        sector_data = self.sector_data.copy()
        sector_data['postcodeSector'] = sector_data['postcodeSector'].str.replace('  ', ' ')
        
        # determine if we have been given sector or total postcode data
        # by inspecting the length of the outward element
        _, outward_code = postal_data[0].split()
        if len(outward_code) == 1:
            postal_data_type = 'postcodeSector'
            out = pd.DataFrame(postal_data, columns = ['postcodeSector'])
            out = out.join(sector_data.set_index('postcodeSector'), on = 'postcodeSector')

            # join the median house price. as we are using sector data, we will take the mean of all postcodes (i.e. the mean-median price)
            house_price_data['postcodeSector'] = house_price_data['postcode'].apply(lambda x: x.split()[0]+' '+x.split()[1][0])
            out = out.join(house_price_data.groupby('postcodeSector').agg({'medianPrice':'mean'}), on = 'postcodeSector')

        else:
            postal_data_type = 'postcode'
            out = pd.DataFrame(postal_data, columns = ['postcode'])
            
            # join number of houses. only have data per sector, so use mean values as an approximation.
            out['postcodeSector'] = out['postcode'].apply(lambda x: x.split()[0]+' '+x.split()[1][0])  # sector is outward code+space+first letter of inward
            out = out.join(sector_data.set_index('postcodeSector'), on = 'postcodeSector')
            out['households'] = out['households']/out['numberOfPostcodeUnits']  # taking the no. households as the mean household count per postcode in the sector

            # join median house price
            out = out.join(house_price_data.set_index('postcode'), on = 'postcode')
        

        out['totalValue'] = out['households'] * out['medianPrice']

        return out[[postal_data_type, 'totalValue']].set_index(postal_data_type)

    def estimate_total_population(self, postal_data: Sequence[str]) -> pd.Series:
        '''
        Estimate the total population for a sequence of postcode units or sectors.

        This method calculates population estimates for either postcode units or
        postcode sectors based on sector-level headcount data. Estimates for
        postcode sectors are more precise due to the aggregated nature of the data,
        while estimates for postcode units are derived by distributing the sector
        population among its units.

        Parameters
        ----------
        postal_data : sequence of str
            A sequence of postcode units (e.g., "AB1 2CD") or postcode sectors
            (e.g., "AB1 2").

        Returns
        -------
        pandas.Series
            A Series containing the total population estimates, indexed by the input
            postcodes (either postcode units or postcode sectors).

        Raises
        ------
        ValueError
            If the input `postal_data` format is invalid or cannot be processed.

        Notes
        -----
        - For postcode sectors, the population is directly retrieved from sector-level
        data.
        - For postcode units, the population is estimated by dividing the sector
        population equally among all units in the sector.
        '''
        # get sector data for reference
        sector_data = self.sector_data.copy()
        sector_data['postcodeSector'] = sector_data['postcodeSector'].str.replace('  ', ' ')


        # determine if we have been given sector or total postcode data
        # by inspecting the length of the outward element
        _, outward_code = postal_data[0].split()
        if len(outward_code) == 1:
            postal_data_type = 'postcodeSector'
            out = pd.DataFrame(postal_data, columns = ['postcodeSector'])
            out = out.join(sector_data.set_index('postcodeSector'), on = 'postcodeSector', how = 'left')
        else:
            postal_data_type = 'postcode'
            out = pd.DataFrame(postal_data, columns = ['postcode'])

            out['postcodeSector'] = out['postcode'].apply(lambda x: x.split()[0]+' '+x.split()[1][0])  # sector is outward code, space, first letter of inward
            
            
            out = out.join(sector_data.set_index('postcodeSector'), on = 'postcodeSector', how = 'left')
            out['headcount'] = out['headcount']/out['numberOfPostcodeUnits']  # taking the headcount as the mean headcount/postcode in the sector

        out.rename(columns={'headcount':'population'}, inplace = True)

        return out[[postal_data_type, 'population']].set_index(postal_data_type)

    def estimate_annual_human_flood_risk(self, postcodes: Sequence[str],
                                         risk_labels: [pd.Series | None] = None
                                         ) -> pd.Series:
        '''
        Estimate the annual human flood risk for a collection of postcodes.

        This method calculates the total annual risk to human life for each
        given postcode, based on population estimates and flood probability.
        Risk is defined as:
            Risk = 0.1 * (total population) * (flood probability)

        If `risk_labels` are not provided, the method predicts flood risk
        classifiers using `predict_flood_class_from_postcode`.

        Parameters
        ----------
        postcodes : sequence of str
            A sequence of postcode units for which flood risk is to be estimated.
        risk_labels : pandas.Series, optional
            A Series containing flood risk classifications, indexed by postcodes.
            If not provided, the method will automatically predict risk labels
            using the internal model.

        Returns
        -------
        pandas.Series
            A Series of total annual human flood risk estimates, indexed by postcode.

        Raises
        ------
        ValueError
            If the population data or flood probabilities are missing or invalid.

        Notes
        -----
        - The flood risk probability is mapped from the flood risk classification
        using `self._class_to_flood_prob`.
        - Population data is estimated using the `estimate_total_population` method.
        - The impact coefficient is set as a constant (0.1) for all calculations.
        '''
        if isinstance(risk_labels, type(None)):
            # if no risk labels specified, predict using our model
            out = self.predict_flood_class_from_postcode(postcodes)
        else:
            # otherwise, just extract those specified
            out = risk_labels[risk_labels.index.isin(postcodes)].copy()

        out = out.reset_index()  # convert to DataFrame
        out.rename(columns = {'index':'postcode'}, inplace = True)
        out['floodProb'] = out['riskLabel'].map(self._class_to_flood_prob)

        # delegate getting population data to function
        out = out.join(self.estimate_total_population(postcodes), on = 'postcode')

        out['humanRisk'] = 0.1 * out['floodProb'] * out['population']

        return out[['postcode', 'humanRisk']].set_index('postcode')

    def estimate_annual_flood_economic_risk(
            self, postcodes: Sequence[str],
            risk_labels: [pd.Series | None] = None,
            prediction_method: dict = {'flood_class':'all_zero_risk',
                                       'total_value':'all_england_median'},
            imputation_method: str = 'knn'
            ) -> pd.Series:
        '''
        Estimate the annual economic flood risk for a collection of postcodes.

        This method calculates the total annual economic flood risk for each given postcode
        based on property values and flood probabilities. The risk is defined as:
            Risk = 0.05 * (total property value) * (flood probability)

        If `risk_labels` are not provided, the method predicts flood risk classifiers
        using the specified prediction method. Missing property values are imputed
        using the chosen imputation strategy.

        Parameters
        ----------
        postcodes : sequence of str
            A sequence of postcode units for which economic flood risk is to be estimated.
        risk_labels : pandas.Series, optional
            A Pandas Series containing flood risk classifications, indexed by postcodes.
            If not provided, the method will predict risk labels using the specified 
            `prediction_method['flood_class']`.
        prediction_method : dict, optional
            A dictionary specifying the methods used for predictions:
            - `'flood_class'`: The method to predict flood risk classifications. Must
            be a key in `flood_tool.flood_class_from_postcode_methods`.
            - `'total_value'`: The method to predict median property value. Must be
            a key in `flood_tool.house_price_methods`.
            Default is `{'flood_class': 'all_zero_risk', 'total_value': 'all_england_median'}`.
        imputation_method : str, optional
            The strategy to impute missing property values. Options include:
            - `'knn'`: Use K-Nearest Neighbors for imputation.
            - `'most_frequent'`: Fill missing values with the most frequent value.
            - `'mean'`: Fill missing values with the mean.
            - Any other strategy supported by sklearn's `SimpleImputer`.
            Default is `'knn'`.

        Returns
        -------
        pandas.Series
            A Series of total annual economic flood risk estimates, indexed by postcode.

        Raises
        ------
        ValueError
            If the property value data or flood probabilities are missing or invalid.

        Notes
        -----
        - The flood risk probability is mapped from the flood risk classification
        using `self._class_to_flood_prob`.
        - Property value data is estimated using the `estimate_total_value` method.
        - Missing property values are handled using the specified imputation strategy.
        - The damage coefficient is set as a constant (0.05) for all calculations.
        '''
        # if not provided, predict flood class. otherwise, just extract those provided
        if isinstance(risk_labels, type(None)):
            out = self.predict_flood_class_from_postcode(postcodes, method = prediction_method['flood_class'])
        else:
            # otherwise, just extract those specified
            out = risk_labels[risk_labels['postcode'].isin(postcodes)].copy()
        
        # dataframe storing calculations - to be indexed with the final result and returned
        out = out.reset_index()
        out.rename(columns = {'index':'postcode'}, inplace = True)

        out['floodProb'] = out['riskLabel'].map(self._class_to_flood_prob)
        
        out = out.join(self.estimate_total_value(postcodes, prediction_method['total_value'], imputation_method), on = 'postcode')

        out['economicRisk'] = 0.05 * out['floodProb'] * out['totalValue']

        return out[['postcode','economicRisk']].set_index('postcode')
