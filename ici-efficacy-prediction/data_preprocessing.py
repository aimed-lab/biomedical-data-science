"""
Data Preprocessing Module for ICI Efficacy Prediction

This module handles the preprocessing of multi-omics data including:
- Gene expression data (RNA-seq)
- Immune cell composition data
- Tumor mutation data
- Cytokine profiles

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')


class ICIDataPreprocessor:
    """
    Comprehensive data preprocessor for ICI efficacy prediction.

    This class handles:
    1. Data cleaning and validation
    2. Missing value imputation
    3. Data normalization/standardization
    4. Feature selection
    5. Data integration from multiple omics sources
    """

    def __init__(self,
                 imputation_strategy='knn',
                 scaling_method='standard',
                 feature_selection_method='mutual_info',
                 n_features_to_select=50):
        """
        Initialize the preprocessor with specified parameters.

        Parameters:
        -----------
        imputation_strategy : str, default='knn'
            Method for imputing missing values. Options: 'mean', 'median', 'knn'
        scaling_method : str, default='standard'
            Method for scaling features. Options: 'standard', 'robust'
        feature_selection_method : str, default='mutual_info'
            Method for feature selection. Options: 'f_classif', 'mutual_info'
        n_features_to_select : int, default=50
            Number of top features to select
        """
        self.imputation_strategy = imputation_strategy
        self.scaling_method = scaling_method
        self.feature_selection_method = feature_selection_method
        self.n_features_to_select = n_features_to_select

        # Initialize transformers (will be fitted during preprocessing)
        self.imputer = None
        self.scaler = None
        self.feature_selector = None
        self.selected_features = None

    def validate_data(self, df, data_type='gene_expression'):
        """
        Validate input data quality and structure.

        Parameters:
        -----------
        df : pd.DataFrame
            Input data to validate
        data_type : str
            Type of data being validated

        Returns:
        --------
        pd.DataFrame
            Validated dataframe
        bool
            Validation status
        """
        print(f"\n{'='*60}")
        print(f"Validating {data_type} data...")
        print(f"{'='*60}")

        # Check for empty dataframe
        if df.empty:
            print(f"ERROR: {data_type} dataframe is empty!")
            return df, False

        # Check data shape
        print(f"Data shape: {df.shape[0]} samples x {df.shape[1]} features")

        # Check for duplicated columns
        duplicated_cols = df.columns[df.columns.duplicated()].tolist()
        if duplicated_cols:
            print(f"WARNING: Found {len(duplicated_cols)} duplicated columns. Removing...")
            df = df.loc[:, ~df.columns.duplicated()]

        # Check for constant columns (no variance)
        constant_cols = df.columns[df.nunique() <= 1].tolist()
        if constant_cols:
            print(f"WARNING: Found {len(constant_cols)} constant columns. Removing...")
            df = df.drop(columns=constant_cols)

        # Check missing value percentage
        missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
        high_missing = missing_pct[missing_pct > 50].index.tolist()
        if high_missing:
            print(f"WARNING: {len(high_missing)} features have >50% missing values")
            print(f"Consider removing these features: {high_missing[:5]}...")

        print(f"Overall missing values: {df.isnull().sum().sum()} "
              f"({df.isnull().sum().sum() / df.size * 100:.2f}%)")
        print(f"Validation completed!\n")

        return df, True

    def impute_missing_values(self, df, fit=True):
        """
        Impute missing values using the specified strategy.

        Parameters:
        -----------
        df : pd.DataFrame
            Data with potential missing values
        fit : bool, default=True
            Whether to fit the imputer or use existing one

        Returns:
        --------
        pd.DataFrame
            Data with imputed values
        """
        print(f"\n{'='*60}")
        print(f"Imputing missing values using {self.imputation_strategy} strategy...")
        print(f"{'='*60}")

        if df.isnull().sum().sum() == 0:
            print("No missing values found. Skipping imputation.")
            return df

        # Initialize imputer based on strategy
        if fit:
            if self.imputation_strategy == 'knn':
                self.imputer = KNNImputer(n_neighbors=5, weights='distance')
            elif self.imputation_strategy in ['mean', 'median']:
                self.imputer = SimpleImputer(strategy=self.imputation_strategy)
            else:
                raise ValueError(f"Unknown imputation strategy: {self.imputation_strategy}")

            # Fit and transform
            imputed_data = self.imputer.fit_transform(df)
        else:
            if self.imputer is None:
                raise ValueError("Imputer not fitted. Set fit=True for training data.")
            imputed_data = self.imputer.transform(df)

        # Convert back to DataFrame
        df_imputed = pd.DataFrame(imputed_data,
                                   columns=df.columns,
                                   index=df.index)

        print(f"Imputation completed!")
        return df_imputed

    def normalize_data(self, df, fit=True):
        """
        Normalize/standardize the data using the specified method.

        Parameters:
        -----------
        df : pd.DataFrame
            Data to normalize
        fit : bool, default=True
            Whether to fit the scaler or use existing one

        Returns:
        --------
        pd.DataFrame
            Normalized data
        """
        print(f"\n{'='*60}")
        print(f"Normalizing data using {self.scaling_method} scaler...")
        print(f"{'='*60}")

        # Initialize scaler based on method
        if fit:
            if self.scaling_method == 'standard':
                self.scaler = StandardScaler()
            elif self.scaling_method == 'robust':
                self.scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown scaling method: {self.scaling_method}")

            # Fit and transform
            scaled_data = self.scaler.fit_transform(df)
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Set fit=True for training data.")
            scaled_data = self.scaler.transform(df)

        # Convert back to DataFrame
        df_scaled = pd.DataFrame(scaled_data,
                                 columns=df.columns,
                                 index=df.index)

        print(f"Normalization completed!")
        print(f"Mean: {df_scaled.mean().mean():.4f}, Std: {df_scaled.std().mean():.4f}")
        return df_scaled

    def select_features(self, X, y, fit=True):
        """
        Select the most informative features for prediction.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series or np.array
            Target labels
        fit : bool, default=True
            Whether to fit the selector or use existing one

        Returns:
        --------
        pd.DataFrame
            Data with selected features
        """
        print(f"\n{'='*60}")
        print(f"Selecting top {self.n_features_to_select} features "
              f"using {self.feature_selection_method}...")
        print(f"{'='*60}")

        # Adjust n_features if it exceeds available features
        n_features = min(self.n_features_to_select, X.shape[1])

        if fit:
            # Initialize feature selector
            if self.feature_selection_method == 'f_classif':
                self.feature_selector = SelectKBest(score_func=f_classif,
                                                     k=n_features)
            elif self.feature_selection_method == 'mutual_info':
                self.feature_selector = SelectKBest(score_func=mutual_info_classif,
                                                     k=n_features)
            else:
                raise ValueError(f"Unknown feature selection method: "
                               f"{self.feature_selection_method}")

            # Fit and transform
            X_selected = self.feature_selector.fit_transform(X, y)

            # Get selected feature names
            mask = self.feature_selector.get_support()
            self.selected_features = X.columns[mask].tolist()

            # Get feature scores
            scores = self.feature_selector.scores_
            feature_scores = pd.DataFrame({
                'feature': X.columns,
                'score': scores
            }).sort_values('score', ascending=False)

            print(f"\nTop 10 features by importance:")
            print(feature_scores.head(10).to_string(index=False))

        else:
            if self.feature_selector is None or self.selected_features is None:
                raise ValueError("Feature selector not fitted. Set fit=True for training data.")
            X_selected = X[self.selected_features]

        # Convert to DataFrame if needed
        if isinstance(X_selected, np.ndarray):
            X_selected = pd.DataFrame(X_selected,
                                     columns=self.selected_features,
                                     index=X.index)

        print(f"\nFeature selection completed!")
        print(f"Selected {len(self.selected_features)} features")
        return X_selected

    def integrate_multi_omics_data(self,
                                   gene_expr=None,
                                   immune_cells=None,
                                   mutations=None,
                                   cytokines=None):
        """
        Integrate multiple omics datasets into a single feature matrix.

        Parameters:
        -----------
        gene_expr : pd.DataFrame, optional
            Gene expression data (samples x genes)
        immune_cells : pd.DataFrame, optional
            Immune cell composition data (samples x cell types)
        mutations : pd.DataFrame, optional
            Tumor mutation data (samples x mutation features)
        cytokines : pd.DataFrame, optional
            Cytokine profile data (samples x cytokines)

        Returns:
        --------
        pd.DataFrame
            Integrated multi-omics data
        dict
            Information about data sources and feature counts
        """
        print(f"\n{'='*60}")
        print(f"Integrating multi-omics data...")
        print(f"{'='*60}")

        data_sources = {}
        dataframes = []

        # Process each data type
        if gene_expr is not None:
            # Add prefix to avoid column name conflicts
            gene_expr_prefixed = gene_expr.add_prefix('GeneExpr_')
            dataframes.append(gene_expr_prefixed)
            data_sources['gene_expression'] = gene_expr_prefixed.shape[1]
            print(f"Gene expression: {gene_expr.shape[0]} samples x "
                  f"{gene_expr.shape[1]} genes")

        if immune_cells is not None:
            immune_cells_prefixed = immune_cells.add_prefix('ImmuneCell_')
            dataframes.append(immune_cells_prefixed)
            data_sources['immune_cells'] = immune_cells_prefixed.shape[1]
            print(f"Immune cells: {immune_cells.shape[0]} samples x "
                  f"{immune_cells.shape[1]} cell types")

        if mutations is not None:
            mutations_prefixed = mutations.add_prefix('Mutation_')
            dataframes.append(mutations_prefixed)
            data_sources['mutations'] = mutations_prefixed.shape[1]
            print(f"Mutations: {mutations.shape[0]} samples x "
                  f"{mutations.shape[1]} features")

        if cytokines is not None:
            cytokines_prefixed = cytokines.add_prefix('Cytokine_')
            dataframes.append(cytokines_prefixed)
            data_sources['cytokines'] = cytokines_prefixed.shape[1]
            print(f"Cytokines: {cytokines.shape[0]} samples x "
                  f"{cytokines.shape[1]} cytokines")

        if not dataframes:
            raise ValueError("No data provided for integration!")

        # Concatenate all dataframes
        integrated_data = pd.concat(dataframes, axis=1)

        print(f"\nIntegration completed!")
        print(f"Final shape: {integrated_data.shape[0]} samples x "
              f"{integrated_data.shape[1]} features")
        print(f"Feature breakdown: {data_sources}")

        return integrated_data, data_sources

    def preprocess_pipeline(self, X, y=None, fit=True,
                           perform_feature_selection=True):
        """
        Complete preprocessing pipeline.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series or np.array, optional
            Target labels (required for feature selection)
        fit : bool, default=True
            Whether to fit transformers or use existing ones
        perform_feature_selection : bool, default=True
            Whether to perform feature selection

        Returns:
        --------
        pd.DataFrame
            Preprocessed data
        """
        print(f"\n{'#'*60}")
        print(f"# Starting preprocessing pipeline (fit={fit})")
        print(f"{'#'*60}")

        # Step 1: Validate data
        X, is_valid = self.validate_data(X, data_type='multi-omics')
        if not is_valid:
            raise ValueError("Data validation failed!")

        # Step 2: Impute missing values
        X = self.impute_missing_values(X, fit=fit)

        # Step 3: Normalize data
        X = self.normalize_data(X, fit=fit)

        # Step 4: Feature selection (only if labels provided and requested)
        if perform_feature_selection and y is not None:
            X = self.select_features(X, y, fit=fit)
        elif perform_feature_selection and not fit:
            # For test data, apply previously selected features
            if self.selected_features is not None:
                X = X[self.selected_features]

        print(f"\n{'#'*60}")
        print(f"# Preprocessing pipeline completed!")
        print(f"# Final data shape: {X.shape}")
        print(f"{'#'*60}\n")

        return X

    def save_preprocessor(self, filepath):
        """
        Save the fitted preprocessor for later use.

        Parameters:
        -----------
        filepath : str
            Path to save the preprocessor
        """
        import pickle

        preprocessor_state = {
            'imputer': self.imputer,
            'scaler': self.scaler,
            'feature_selector': self.feature_selector,
            'selected_features': self.selected_features,
            'imputation_strategy': self.imputation_strategy,
            'scaling_method': self.scaling_method,
            'feature_selection_method': self.feature_selection_method,
            'n_features_to_select': self.n_features_to_select
        }

        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_state, f)

        print(f"Preprocessor saved to: {filepath}")

    @staticmethod
    def load_preprocessor(filepath):
        """
        Load a previously fitted preprocessor.

        Parameters:
        -----------
        filepath : str
            Path to the saved preprocessor

        Returns:
        --------
        ICIDataPreprocessor
            Loaded preprocessor
        """
        import pickle

        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        # Create new preprocessor instance
        preprocessor = ICIDataPreprocessor(
            imputation_strategy=state['imputation_strategy'],
            scaling_method=state['scaling_method'],
            feature_selection_method=state['feature_selection_method'],
            n_features_to_select=state['n_features_to_select']
        )

        # Restore fitted transformers
        preprocessor.imputer = state['imputer']
        preprocessor.scaler = state['scaler']
        preprocessor.feature_selector = state['feature_selector']
        preprocessor.selected_features = state['selected_features']

        print(f"Preprocessor loaded from: {filepath}")
        return preprocessor


if __name__ == "__main__":
    # Example usage
    print("ICI Data Preprocessor - Example Usage")
    print("="*60)

    # Create sample data
    np.random.seed(42)
    n_samples = 100
    n_features = 50

    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = np.random.choice([0, 1], size=n_samples)  # 0: non-responder, 1: responder

    # Add some missing values
    mask = np.random.random(X.shape) < 0.1
    X[mask] = np.nan

    # Initialize and run preprocessor
    preprocessor = ICIDataPreprocessor(
        imputation_strategy='knn',
        scaling_method='standard',
        feature_selection_method='mutual_info',
        n_features_to_select=20
    )

    X_preprocessed = preprocessor.preprocess_pipeline(X, y, fit=True)

    print(f"\nOriginal data shape: {X.shape}")
    print(f"Preprocessed data shape: {X_preprocessed.shape}")
