"""
Model Training Module for ICI Efficacy Prediction

This module handles the training of machine learning models to predict
patient responses to immune checkpoint inhibitors.

Supported models:
- Random Forest
- Gradient Boosting (XGBoost, LightGBM)
- Support Vector Machines
- Logistic Regression
- Neural Networks

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    StratifiedKFold,
    GridSearchCV,
    RandomizedSearchCV
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class ICIModelTrainer:
    """
    Comprehensive model trainer for ICI efficacy prediction.

    This class handles:
    1. Model initialization and configuration
    2. Hyperparameter tuning
    3. Cross-validation
    4. Model training
    5. Model persistence
    """

    def __init__(self, model_type='random_forest', random_state=42):
        """
        Initialize the model trainer.

        Parameters:
        -----------
        model_type : str, default='random_forest'
            Type of model to train. Options:
            - 'random_forest': Random Forest Classifier
            - 'gradient_boosting': Gradient Boosting Classifier
            - 'xgboost': XGBoost Classifier (if available)
            - 'lightgbm': LightGBM Classifier (if available)
            - 'logistic_regression': Logistic Regression
            - 'svm': Support Vector Machine
            - 'neural_network': Multi-layer Perceptron
        random_state : int, default=42
            Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.best_params = None
        self.cv_scores = None

    def get_default_model(self):
        """
        Get the default model with reasonable hyperparameters.

        Returns:
        --------
        sklearn estimator
            Initialized model
        """
        print(f"\n{'='*60}")
        print(f"Initializing {self.model_type} model...")
        print(f"{'='*60}")

        if self.model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                random_state=self.random_state,
                n_jobs=-1,
                class_weight='balanced'
            )

        elif self.model_type == 'gradient_boosting':
            model = GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_samples_split=5,
                min_samples_leaf=2,
                subsample=0.8,
                random_state=self.random_state
            )

        elif self.model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not installed. Install with: pip install xgboost")
            model = xgb.XGBClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                eval_metric='logloss'
            )

        elif self.model_type == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM not installed. Install with: pip install lightgbm")
            model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                verbose=-1
            )

        elif self.model_type == 'logistic_regression':
            model = LogisticRegression(
                C=1.0,
                penalty='l2',
                solver='liblinear',
                max_iter=1000,
                random_state=self.random_state,
                class_weight='balanced'
            )

        elif self.model_type == 'svm':
            model = SVC(
                C=1.0,
                kernel='rbf',
                gamma='scale',
                probability=True,
                random_state=self.random_state,
                class_weight='balanced'
            )

        elif self.model_type == 'neural_network':
            model = MLPClassifier(
                hidden_layer_sizes=(100, 50),
                activation='relu',
                solver='adam',
                alpha=0.0001,
                learning_rate='adaptive',
                max_iter=500,
                random_state=self.random_state,
                early_stopping=True,
                validation_fraction=0.1
            )

        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        print(f"Model initialized with default parameters")
        return model

    def get_param_grid(self):
        """
        Get hyperparameter grid for the specified model.

        Returns:
        --------
        dict
            Parameter grid for hyperparameter tuning
        """
        if self.model_type == 'random_forest':
            return {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2']
            }

        elif self.model_type == 'gradient_boosting':
            return {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5, 10],
                'subsample': [0.6, 0.8, 1.0]
            }

        elif self.model_type == 'xgboost':
            return {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'min_child_weight': [1, 3, 5],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0]
            }

        elif self.model_type == 'lightgbm':
            return {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7],
                'num_leaves': [15, 31, 63],
                'subsample': [0.6, 0.8, 1.0],
                'colsample_bytree': [0.6, 0.8, 1.0]
            }

        elif self.model_type == 'logistic_regression':
            return {
                'C': [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear']
            }

        elif self.model_type == 'svm':
            return {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto', 0.001, 0.01]
            }

        elif self.model_type == 'neural_network':
            return {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 50, 25)],
                'activation': ['relu', 'tanh'],
                'alpha': [0.0001, 0.001, 0.01],
                'learning_rate': ['constant', 'adaptive']
            }

        else:
            return {}

    def train_with_cross_validation(self, X, y, cv_folds=5):
        """
        Train model with cross-validation.

        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target labels
        cv_folds : int, default=5
            Number of cross-validation folds

        Returns:
        --------
        float
            Mean cross-validation score
        """
        print(f"\n{'='*60}")
        print(f"Performing {cv_folds}-fold cross-validation...")
        print(f"{'='*60}")

        # Initialize model if not already done
        if self.model is None:
            self.model = self.get_default_model()

        # Perform stratified k-fold cross-validation
        cv = StratifiedKFold(n_splits=cv_folds,
                            shuffle=True,
                            random_state=self.random_state)

        # Calculate cross-validation scores
        self.cv_scores = cross_val_score(
            self.model, X, y,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1
        )

        print(f"\nCross-validation scores: {self.cv_scores}")
        print(f"Mean CV Score: {self.cv_scores.mean():.4f} (+/- {self.cv_scores.std() * 2:.4f})")

        return self.cv_scores.mean()

    def tune_hyperparameters(self, X, y, method='random', n_iter=20, cv_folds=5):
        """
        Tune model hyperparameters using grid search or random search.

        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target labels
        method : str, default='random'
            Search method: 'grid' or 'random'
        n_iter : int, default=20
            Number of iterations for random search
        cv_folds : int, default=5
            Number of cross-validation folds

        Returns:
        --------
        dict
            Best hyperparameters found
        """
        print(f"\n{'='*60}")
        print(f"Tuning hyperparameters using {method} search...")
        print(f"{'='*60}")

        # Get base model and parameter grid
        base_model = self.get_default_model()
        param_grid = self.get_param_grid()

        if not param_grid:
            print("No parameter grid available for this model type.")
            return {}

        # Initialize cross-validation
        cv = StratifiedKFold(n_splits=cv_folds,
                            shuffle=True,
                            random_state=self.random_state)

        # Perform search
        if method == 'grid':
            search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                verbose=1
            )
        else:  # random search
            search = RandomizedSearchCV(
                base_model,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring='roc_auc',
                n_jobs=-1,
                random_state=self.random_state,
                verbose=1
            )

        # Fit the search
        search.fit(X, y)

        # Store best parameters and model
        self.best_params = search.best_params_
        self.model = search.best_estimator_

        print(f"\nBest parameters found:")
        for param, value in self.best_params.items():
            print(f"  {param}: {value}")
        print(f"\nBest cross-validation score: {search.best_score_:.4f}")

        return self.best_params

    def train(self, X, y, tune_hyperparams=False, **kwargs):
        """
        Train the model on the provided data.

        Parameters:
        -----------
        X : pd.DataFrame or np.array
            Feature matrix
        y : pd.Series or np.array
            Target labels
        tune_hyperparams : bool, default=False
            Whether to perform hyperparameter tuning
        **kwargs : dict
            Additional arguments for hyperparameter tuning

        Returns:
        --------
        model
            Trained model
        """
        print(f"\n{'#'*60}")
        print(f"# Training {self.model_type} model")
        print(f"{'#'*60}")

        # Check class distribution
        unique, counts = np.unique(y, return_counts=True)
        class_dist = dict(zip(unique, counts))
        print(f"\nClass distribution in training data:")
        for label, count in class_dist.items():
            print(f"  Class {label}: {count} samples ({count/len(y)*100:.1f}%)")

        # Hyperparameter tuning if requested
        if tune_hyperparams:
            self.tune_hyperparameters(X, y, **kwargs)
        else:
            # Use default model
            if self.model is None:
                self.model = self.get_default_model()

            # Perform cross-validation
            self.train_with_cross_validation(X, y)

        # Train final model on all data
        print(f"\n{'='*60}")
        print(f"Training final model on complete dataset...")
        print(f"{'='*60}")

        self.model.fit(X, y)

        print(f"\nModel training completed!")

        # Display feature importances if available
        if hasattr(self.model, 'feature_importances_'):
            self.display_feature_importances(X)

        return self.model

    def display_feature_importances(self, X, top_n=20):
        """
        Display feature importances from the trained model.

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix with column names
        top_n : int, default=20
            Number of top features to display
        """
        if not hasattr(self.model, 'feature_importances_'):
            print("Model does not support feature importances.")
            return

        # Get feature importances
        importances = self.model.feature_importances_
        feature_names = X.columns if isinstance(X, pd.DataFrame) else [f'Feature_{i}' for i in range(len(importances))]

        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)

        print(f"\n{'='*60}")
        print(f"Top {top_n} Most Important Features:")
        print(f"{'='*60}")
        print(importance_df.head(top_n).to_string(index=False))

        return importance_df

    def save_model(self, filepath):
        """
        Save the trained model to disk.

        Parameters:
        -----------
        filepath : str
            Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")

        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'best_params': self.best_params,
            'cv_scores': self.cv_scores,
            'random_state': self.random_state
        }

        joblib.dump(model_data, filepath)
        print(f"\nModel saved to: {filepath}")

    @staticmethod
    def load_model(filepath):
        """
        Load a trained model from disk.

        Parameters:
        -----------
        filepath : str
            Path to the saved model

        Returns:
        --------
        ICIModelTrainer
            Loaded model trainer
        """
        model_data = joblib.load(filepath)

        trainer = ICIModelTrainer(
            model_type=model_data['model_type'],
            random_state=model_data.get('random_state', 42)
        )

        trainer.model = model_data['model']
        trainer.best_params = model_data.get('best_params')
        trainer.cv_scores = model_data.get('cv_scores')

        print(f"\nModel loaded from: {filepath}")
        return trainer


if __name__ == "__main__":
    # Example usage
    print("ICI Model Trainer - Example Usage")
    print("="*60)

    # Create sample data
    np.random.seed(42)
    n_samples = 200
    n_features = 30

    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    y = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Train Random Forest
    trainer = ICIModelTrainer(model_type='random_forest')
    trainer.train(X_train, y_train, tune_hyperparams=False)

    # Make predictions
    y_pred = trainer.model.predict(X_test)
    y_pred_proba = trainer.model.predict_proba(X_test)[:, 1]

    print(f"\nPredictions on test set:")
    print(f"Number of predicted responders: {sum(y_pred)}")
    print(f"Number of predicted non-responders: {len(y_pred) - sum(y_pred)}")
