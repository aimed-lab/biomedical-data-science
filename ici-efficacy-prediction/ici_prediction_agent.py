"""
ICI Efficacy Prediction Agent - Main Orchestration Module

This is the main module that orchestrates the complete workflow for
predicting immune checkpoint inhibitor efficacy in cancer patients.

Complete Pipeline:
1. Data loading and integration
2. Preprocessing and feature engineering
3. Model training with hyperparameter tuning
4. Model evaluation and validation
5. Predictions on new patients
6. Clinical report generation

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from data_preprocessing import ICIDataPreprocessor
from model_training import ICIModelTrainer
from model_evaluation import ICIModelEvaluator
from prediction import ICIPredictor


class ICIPredictionAgent:
    """
    Complete ICI efficacy prediction agent.

    This agent handles the end-to-end workflow from data loading to
    prediction and clinical report generation.
    """

    def __init__(self, output_dir='results', random_state=42):
        """
        Initialize the ICI prediction agent.

        Parameters:
        -----------
        output_dir : str, default='results'
            Directory to save all outputs
        random_state : int, default=42
            Random seed for reproducibility
        """
        self.output_dir = output_dir
        self.random_state = random_state

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Initialize components
        self.preprocessor = None
        self.trainer = None
        self.evaluator = None
        self.predictor = None

        # Store data
        self.train_data = {}
        self.test_data = {}

        print(f"\n{'#'*70}")
        print(f"# ICI EFFICACY PREDICTION AGENT")
        print(f"{'#'*70}")
        print(f"Output directory: {output_dir}")
        print(f"Random state: {random_state}")
        print(f"{'#'*70}\n")

    def load_data(self, data_dir, data_type='training'):
        """
        Load multi-omics data from directory.

        Parameters:
        -----------
        data_dir : str
            Directory containing the data files
        data_type : str, default='training'
            Type of data: 'training' or 'test'

        Returns:
        --------
        dict
            Dictionary containing all loaded data
        """
        print(f"\n{'='*70}")
        print(f"Loading {data_type} data from: {data_dir}")
        print(f"{'='*70}")

        data = {}

        # Load gene expression
        gene_expr_path = f"{data_dir}/gene_expression.csv"
        if os.path.exists(gene_expr_path):
            data['gene_expression'] = pd.read_csv(gene_expr_path)
            print(f"✓ Gene expression: {data['gene_expression'].shape}")
        else:
            print(f"✗ Gene expression file not found")

        # Load immune cells
        immune_cells_path = f"{data_dir}/immune_cells.csv"
        if os.path.exists(immune_cells_path):
            data['immune_cells'] = pd.read_csv(immune_cells_path)
            print(f"✓ Immune cells: {data['immune_cells'].shape}")
        else:
            print(f"✗ Immune cells file not found")

        # Load mutations
        mutations_path = f"{data_dir}/mutations.csv"
        if os.path.exists(mutations_path):
            data['mutations'] = pd.read_csv(mutations_path)
            print(f"✓ Mutations: {data['mutations'].shape}")
        else:
            print(f"✗ Mutations file not found")

        # Load cytokines
        cytokines_path = f"{data_dir}/cytokines.csv"
        if os.path.exists(cytokines_path):
            data['cytokines'] = pd.read_csv(cytokines_path)
            print(f"✓ Cytokines: {data['cytokines'].shape}")
        else:
            print(f"✗ Cytokines file not found")

        # Load labels
        labels_path = f"{data_dir}/labels.csv"
        if os.path.exists(labels_path):
            labels_df = pd.read_csv(labels_path)
            data['labels'] = labels_df['response'].values
            data['patient_ids'] = labels_df['patient_id'].values
            print(f"✓ Labels: {len(data['labels'])} samples")
            print(f"  - Responders: {sum(data['labels'])} ({sum(data['labels'])/len(data['labels'])*100:.1f}%)")
            print(f"  - Non-responders: {len(data['labels'])-sum(data['labels'])} ({(len(data['labels'])-sum(data['labels']))/len(data['labels'])*100:.1f}%)")
        else:
            print(f"✗ Labels file not found")

        if data_type == 'training':
            self.train_data = data
        else:
            self.test_data = data

        return data

    def preprocess_data(self, data, fit=True):
        """
        Preprocess the multi-omics data.

        Parameters:
        -----------
        data : dict
            Dictionary containing multi-omics data
        fit : bool, default=True
            Whether to fit the preprocessor

        Returns:
        --------
        pd.DataFrame
            Preprocessed and integrated data
        """
        print(f"\n{'='*70}")
        print(f"Preprocessing data (fit={fit})...")
        print(f"{'='*70}")

        # Initialize preprocessor if needed
        if self.preprocessor is None:
            self.preprocessor = ICIDataPreprocessor(
                imputation_strategy='knn',
                scaling_method='standard',
                feature_selection_method='mutual_info',
                n_features_to_select=50
            )

        # Integrate multi-omics data
        X_integrated, data_sources = self.preprocessor.integrate_multi_omics_data(
            gene_expr=data.get('gene_expression'),
            immune_cells=data.get('immune_cells'),
            mutations=data.get('mutations'),
            cytokines=data.get('cytokines')
        )

        # Preprocess
        y = data.get('labels')
        X_preprocessed = self.preprocessor.preprocess_pipeline(
            X_integrated, y=y, fit=fit, perform_feature_selection=(y is not None)
        )

        return X_preprocessed

    def train_model(self, X_train, y_train, model_type='random_forest',
                   tune_hyperparams=False):
        """
        Train a prediction model.

        Parameters:
        -----------
        X_train : pd.DataFrame
            Training features
        y_train : array-like
            Training labels
        model_type : str, default='random_forest'
            Type of model to train
        tune_hyperparams : bool, default=False
            Whether to perform hyperparameter tuning

        Returns:
        --------
        model
            Trained model
        """
        print(f"\n{'='*70}")
        print(f"Training {model_type} model...")
        print(f"{'='*70}")

        # Initialize trainer
        self.trainer = ICIModelTrainer(
            model_type=model_type,
            random_state=self.random_state
        )

        # Train model
        model = self.trainer.train(
            X_train, y_train,
            tune_hyperparams=tune_hyperparams,
            method='random',
            n_iter=20,
            cv_folds=5
        )

        return model

    def evaluate_model(self, model, X_test, y_test, feature_names=None):
        """
        Evaluate the trained model.

        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        X_test : pd.DataFrame
            Test features
        y_test : array-like
            Test labels
        feature_names : list, optional
            Feature names

        Returns:
        --------
        dict
            Evaluation metrics
        """
        print(f"\n{'='*70}")
        print(f"Evaluating model...")
        print(f"{'='*70}")

        # Initialize evaluator
        self.evaluator = ICIModelEvaluator()

        # Evaluate
        eval_dir = f"{self.output_dir}/evaluation"
        metrics = self.evaluator.evaluate_model(
            model, X_test, y_test,
            feature_names=feature_names,
            output_dir=eval_dir
        )

        return metrics

    def make_predictions(self, model, X_new, patient_ids=None):
        """
        Make predictions on new patients.

        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        X_new : pd.DataFrame
            New patient features
        patient_ids : list, optional
            Patient identifiers

        Returns:
        --------
        pd.DataFrame
            Prediction results
        """
        print(f"\n{'='*70}")
        print(f"Making predictions on new patients...")
        print(f"{'='*70}")

        # Initialize predictor
        self.predictor = ICIPredictor(model=model, preprocessor=None)

        # Make predictions
        predictions = self.predictor.predict_batch(X_new, patient_ids=patient_ids)

        # Save predictions
        pred_path = f"{self.output_dir}/predictions.csv"
        self.predictor.save_predictions(pred_path, format='csv')

        return predictions

    def run_complete_pipeline(self, train_data_dir, test_data_dir=None,
                             model_type='random_forest',
                             tune_hyperparams=False):
        """
        Run the complete end-to-end pipeline.

        Parameters:
        -----------
        train_data_dir : str
            Directory containing training data
        test_data_dir : str, optional
            Directory containing test data
        model_type : str, default='random_forest'
            Type of model to train
        tune_hyperparams : bool, default=False
            Whether to perform hyperparameter tuning

        Returns:
        --------
        dict
            Results including model, metrics, and predictions
        """
        print(f"\n{'#'*70}")
        print(f"# RUNNING COMPLETE ICI PREDICTION PIPELINE")
        print(f"# Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'#'*70}\n")

        results = {}

        # Step 1: Load training data
        train_data = self.load_data(train_data_dir, data_type='training')

        # Step 2: Preprocess training data
        X_train = self.preprocess_data(train_data, fit=True)
        y_train = train_data['labels']

        # Step 3: Train model
        model = self.train_model(
            X_train, y_train,
            model_type=model_type,
            tune_hyperparams=tune_hyperparams
        )
        results['model'] = model

        # Step 4: Save preprocessor and model
        preprocessor_path = f"{self.output_dir}/preprocessor.pkl"
        self.preprocessor.save_preprocessor(preprocessor_path)

        model_path = f"{self.output_dir}/trained_model.pkl"
        self.trainer.save_model(model_path)

        # Step 5: Evaluate on test data if provided
        if test_data_dir:
            test_data = self.load_data(test_data_dir, data_type='test')
            X_test = self.preprocess_data(test_data, fit=False)
            y_test = test_data['labels']

            metrics = self.evaluate_model(
                model, X_test, y_test,
                feature_names=X_test.columns.tolist()
            )
            results['metrics'] = metrics

            # Make predictions
            predictions = self.make_predictions(
                model, X_test,
                patient_ids=test_data.get('patient_ids')
            )
            results['predictions'] = predictions

        # Step 6: Generate summary report
        self.generate_summary_report(results)

        print(f"\n{'#'*70}")
        print(f"# PIPELINE COMPLETED SUCCESSFULLY")
        print(f"# End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"# Results saved to: {self.output_dir}")
        print(f"{'#'*70}\n")

        return results

    def generate_summary_report(self, results):
        """
        Generate a summary report of the pipeline results.

        Parameters:
        -----------
        results : dict
            Results from the pipeline
        """
        report_path = f"{self.output_dir}/summary_report.txt"

        with open(report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("ICI EFFICACY PREDICTION - SUMMARY REPORT\n")
            f.write("="*70 + "\n\n")

            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Output Directory: {self.output_dir}\n\n")

            # Model information
            if self.trainer:
                f.write("MODEL INFORMATION:\n")
                f.write("-"*70 + "\n")
                f.write(f"Model Type: {self.trainer.model_type}\n")
                if self.trainer.cv_scores is not None:
                    f.write(f"Cross-validation Score: {self.trainer.cv_scores.mean():.4f} "
                           f"(+/- {self.trainer.cv_scores.std() * 2:.4f})\n")
                f.write("\n")

            # Evaluation metrics
            if 'metrics' in results:
                f.write("EVALUATION METRICS:\n")
                f.write("-"*70 + "\n")
                metrics = results['metrics']
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        if isinstance(value, float):
                            f.write(f"{key}: {value:.4f}\n")
                        else:
                            f.write(f"{key}: {value}\n")
                f.write("\n")

            # Prediction summary
            if 'predictions' in results:
                f.write("PREDICTION SUMMARY:\n")
                f.write("-"*70 + "\n")
                preds = results['predictions']
                n_responders = sum(preds['prediction_label'] == 1)
                n_total = len(preds)
                f.write(f"Total patients: {n_total}\n")
                f.write(f"Predicted responders: {n_responders} ({n_responders/n_total*100:.1f}%)\n")
                f.write(f"Predicted non-responders: {n_total-n_responders} ({(n_total-n_responders)/n_total*100:.1f}%)\n")
                f.write(f"Average confidence: {preds['confidence'].mean():.3f}\n")
                f.write("\n")

            # Files generated
            f.write("FILES GENERATED:\n")
            f.write("-"*70 + "\n")
            f.write(f"✓ Trained model: trained_model.pkl\n")
            f.write(f"✓ Preprocessor: preprocessor.pkl\n")
            if 'predictions' in results:
                f.write(f"✓ Predictions: predictions.csv\n")
                f.write(f"✓ Evaluation plots: evaluation/\n")
            f.write("\n")

            f.write("="*70 + "\n")

        print(f"\nSummary report saved to: {report_path}")


def main():
    """Main function to run the complete pipeline."""
    import argparse

    parser = argparse.ArgumentParser(
        description='ICI Efficacy Prediction Agent'
    )
    parser.add_argument(
        '--train-data',
        type=str,
        required=True,
        help='Directory containing training data'
    )
    parser.add_argument(
        '--test-data',
        type=str,
        default=None,
        help='Directory containing test data'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Output directory for results'
    )
    parser.add_argument(
        '--model-type',
        type=str,
        default='random_forest',
        choices=['random_forest', 'gradient_boosting', 'xgboost',
                'lightgbm', 'logistic_regression', 'svm', 'neural_network'],
        help='Type of model to train'
    )
    parser.add_argument(
        '--tune-hyperparams',
        action='store_true',
        help='Perform hyperparameter tuning'
    )
    parser.add_argument(
        '--random-state',
        type=int,
        default=42,
        help='Random seed'
    )

    args = parser.parse_args()

    # Create and run agent
    agent = ICIPredictionAgent(
        output_dir=args.output_dir,
        random_state=args.random_state
    )

    results = agent.run_complete_pipeline(
        train_data_dir=args.train_data,
        test_data_dir=args.test_data,
        model_type=args.model_type,
        tune_hyperparams=args.tune_hyperparams
    )

    print("\n✓ Pipeline completed successfully!")
    print(f"  Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
