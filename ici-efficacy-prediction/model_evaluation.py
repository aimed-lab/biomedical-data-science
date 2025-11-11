"""
Model Evaluation Module for ICI Efficacy Prediction

This module provides comprehensive evaluation metrics and visualizations
for assessing model performance in predicting ICI responses.

Metrics included:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC, PR-AUC
- Confusion Matrix
- Classification Report
- Feature Importance Analysis

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report
)
import warnings
warnings.filterwarnings('ignore')


class ICIModelEvaluator:
    """
    Comprehensive model evaluator for ICI efficacy prediction.

    This class handles:
    1. Performance metric calculation
    2. Visualization generation
    3. Model comparison
    4. Clinical interpretation
    """

    def __init__(self):
        """Initialize the evaluator."""
        self.metrics = {}
        self.predictions = {}

    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """
        Calculate comprehensive evaluation metrics.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        y_pred_proba : array-like, optional
            Predicted probabilities for positive class

        Returns:
        --------
        dict
            Dictionary containing all metrics
        """
        print(f"\n{'='*60}")
        print(f"Calculating evaluation metrics...")
        print(f"{'='*60}")

        metrics = {}

        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, zero_division=0)
        metrics['f1_score'] = f1_score(y_true, y_pred, zero_division=0)

        # Specificity (True Negative Rate)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = metrics['recall']  # Same as recall

        # AUC metrics (if probabilities provided)
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
            metrics['pr_auc'] = average_precision_score(y_true, y_pred_proba)

        # Confusion matrix components
        metrics['true_positives'] = tp
        metrics['true_negatives'] = tn
        metrics['false_positives'] = fp
        metrics['false_negatives'] = fn

        # Store metrics
        self.metrics = metrics

        # Print metrics
        print(f"\nPerformance Metrics:")
        print(f"{'-'*60}")
        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"Recall:      {metrics['recall']:.4f}")
        print(f"F1-Score:    {metrics['f1_score']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")

        if y_pred_proba is not None:
            print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
            print(f"PR-AUC:      {metrics['pr_auc']:.4f}")

        print(f"\nConfusion Matrix:")
        print(f"  TP: {tp:4d}  |  FN: {fn:4d}")
        print(f"  FP: {fp:4d}  |  TN: {tn:4d}")

        return metrics

    def plot_confusion_matrix(self, y_true, y_pred, labels=['Non-responder', 'Responder'],
                              save_path=None):
        """
        Plot confusion matrix.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        labels : list, default=['Non-responder', 'Responder']
            Class labels
        save_path : str, optional
            Path to save the plot
        """
        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Create plot
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")

        plt.close()

    def plot_roc_curve(self, y_true, y_pred_proba, save_path=None):
        """
        Plot ROC curve.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities for positive class
        save_path : str, optional
            Path to save the plot
        """
        # Calculate ROC curve
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = roc_auc_score(y_true, y_pred_proba)

        # Create plot
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('Receiver Operating Characteristic (ROC) Curve',
                 fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to: {save_path}")

        plt.close()

    def plot_precision_recall_curve(self, y_true, y_pred_proba, save_path=None):
        """
        Plot Precision-Recall curve.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities for positive class
        save_path : str, optional
            Path to save the plot
        """
        # Calculate PR curve
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = average_precision_score(y_true, y_pred_proba)

        # Create plot
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkorange', lw=2,
                label=f'PR curve (AUC = {pr_auc:.3f})')

        # Baseline (proportion of positive class)
        baseline = np.sum(y_true) / len(y_true)
        plt.plot([0, 1], [baseline, baseline], color='navy', lw=2,
                linestyle='--', label=f'Baseline ({baseline:.3f})')

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curve', fontsize=16, fontweight='bold')
        plt.legend(loc='lower left', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"PR curve saved to: {save_path}")

        plt.close()

    def plot_feature_importance(self, feature_importance_df, top_n=20, save_path=None):
        """
        Plot feature importance.

        Parameters:
        -----------
        feature_importance_df : pd.DataFrame
            DataFrame with 'feature' and 'importance' columns
        top_n : int, default=20
            Number of top features to plot
        save_path : str, optional
            Path to save the plot
        """
        # Get top features
        top_features = feature_importance_df.head(top_n).copy()

        # Create plot
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_features['importance'].values)
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Importance', fontsize=12)
        plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to: {save_path}")

        plt.close()

    def plot_probability_distribution(self, y_true, y_pred_proba, save_path=None):
        """
        Plot distribution of predicted probabilities by class.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred_proba : array-like
            Predicted probabilities for positive class
        save_path : str, optional
            Path to save the plot
        """
        # Create DataFrame
        df = pd.DataFrame({
            'probability': y_pred_proba,
            'true_label': ['Responder' if y == 1 else 'Non-responder' for y in y_true]
        })

        # Create plot
        plt.figure(figsize=(10, 6))
        for label in df['true_label'].unique():
            subset = df[df['true_label'] == label]['probability']
            plt.hist(subset, bins=30, alpha=0.6, label=label, density=True)

        plt.xlabel('Predicted Probability of Response', fontsize=12)
        plt.ylabel('Density', fontsize=12)
        plt.title('Distribution of Predicted Probabilities by True Label',
                 fontsize=16, fontweight='bold')
        plt.legend(fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Probability distribution plot saved to: {save_path}")

        plt.close()

    def generate_classification_report(self, y_true, y_pred,
                                       labels=['Non-responder', 'Responder']):
        """
        Generate and print classification report.

        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        labels : list, default=['Non-responder', 'Responder']
            Class labels

        Returns:
        --------
        str
            Classification report
        """
        print(f"\n{'='*60}")
        print(f"Classification Report:")
        print(f"{'='*60}")

        report = classification_report(y_true, y_pred, target_names=labels)
        print(report)

        return report

    def evaluate_model(self, model, X_test, y_test, feature_names=None,
                      output_dir=None):
        """
        Comprehensive model evaluation.

        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        X_test : pd.DataFrame or np.array
            Test features
        y_test : array-like
            Test labels
        feature_names : list, optional
            Feature names
        output_dir : str, optional
            Directory to save plots and results

        Returns:
        --------
        dict
            Evaluation metrics
        """
        print(f"\n{'#'*60}")
        print(f"# Comprehensive Model Evaluation")
        print(f"{'#'*60}")

        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        # Store predictions
        self.predictions = {
            'y_true': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)

        # Generate classification report
        self.generate_classification_report(y_test, y_pred)

        # Generate plots
        if output_dir:
            import os
            os.makedirs(output_dir, exist_ok=True)

            print(f"\n{'='*60}")
            print(f"Generating evaluation plots...")
            print(f"{'='*60}")

            # Confusion matrix
            self.plot_confusion_matrix(
                y_test, y_pred,
                save_path=f"{output_dir}/confusion_matrix.png"
            )

            # ROC curve
            self.plot_roc_curve(
                y_test, y_pred_proba,
                save_path=f"{output_dir}/roc_curve.png"
            )

            # PR curve
            self.plot_precision_recall_curve(
                y_test, y_pred_proba,
                save_path=f"{output_dir}/pr_curve.png"
            )

            # Probability distribution
            self.plot_probability_distribution(
                y_test, y_pred_proba,
                save_path=f"{output_dir}/probability_distribution.png"
            )

            # Feature importance (if available)
            if hasattr(model, 'feature_importances_'):
                if feature_names is None:
                    feature_names = [f'Feature_{i}' for i in range(len(model.feature_importances_))]

                importance_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)

                self.plot_feature_importance(
                    importance_df,
                    save_path=f"{output_dir}/feature_importance.png"
                )

                # Save feature importance to CSV
                importance_df.to_csv(f"{output_dir}/feature_importance.csv", index=False)
                print(f"Feature importance saved to: {output_dir}/feature_importance.csv")

            print(f"\nAll plots saved to: {output_dir}")

        # Clinical interpretation
        self.print_clinical_interpretation(metrics)

        return metrics

    def print_clinical_interpretation(self, metrics):
        """
        Print clinical interpretation of the results.

        Parameters:
        -----------
        metrics : dict
            Evaluation metrics
        """
        print(f"\n{'='*60}")
        print(f"Clinical Interpretation:")
        print(f"{'='*60}")

        sensitivity = metrics['sensitivity']
        specificity = metrics['specificity']
        precision = metrics['precision']

        print(f"\n1. SENSITIVITY (Recall): {sensitivity:.2%}")
        print(f"   - {sensitivity*100:.1f}% of actual responders are correctly identified")
        print(f"   - Clinical Impact: Identifies patients who will benefit from ICI therapy")

        print(f"\n2. SPECIFICITY: {specificity:.2%}")
        print(f"   - {specificity*100:.1f}% of actual non-responders are correctly identified")
        print(f"   - Clinical Impact: Avoids unnecessary treatment and side effects")

        print(f"\n3. PRECISION (Positive Predictive Value): {precision:.2%}")
        print(f"   - {precision*100:.1f}% of predicted responders actually respond")
        print(f"   - Clinical Impact: Confidence in treatment recommendations")

        # Recommendations based on metrics
        print(f"\n4. RECOMMENDATIONS:")
        if sensitivity > 0.8 and specificity > 0.7:
            print("   ✓ Excellent model performance for clinical application")
        elif sensitivity > 0.7 or specificity > 0.7:
            print("   ~ Moderate performance - consider additional validation")
        else:
            print("   ✗ Performance may be insufficient for clinical use")
            print("   → Consider: more data, feature engineering, or different models")

        if precision < 0.5:
            print("   ⚠ Low precision - many false positives")
            print("   → May lead to unnecessary treatments")

        if sensitivity < 0.5:
            print("   ⚠ Low sensitivity - many false negatives")
            print("   → May miss patients who would benefit from treatment")

    def compare_models(self, models_dict, X_test, y_test):
        """
        Compare multiple models.

        Parameters:
        -----------
        models_dict : dict
            Dictionary of model_name: model pairs
        X_test : pd.DataFrame or np.array
            Test features
        y_test : array-like
            Test labels

        Returns:
        --------
        pd.DataFrame
            Comparison results
        """
        print(f"\n{'='*60}")
        print(f"Comparing {len(models_dict)} models...")
        print(f"{'='*60}")

        results = []

        for model_name, model in models_dict.items():
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]

            metrics = {
                'Model': model_name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred, zero_division=0),
                'Recall': recall_score(y_test, y_pred, zero_division=0),
                'F1-Score': f1_score(y_test, y_pred, zero_division=0),
                'ROC-AUC': roc_auc_score(y_test, y_pred_proba),
                'PR-AUC': average_precision_score(y_test, y_pred_proba)
            }
            results.append(metrics)

        # Create comparison DataFrame
        comparison_df = pd.DataFrame(results)
        comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)

        print(f"\nModel Comparison Results:")
        print(comparison_df.to_string(index=False))

        return comparison_df


if __name__ == "__main__":
    # Example usage
    print("ICI Model Evaluator - Example Usage")
    print("="*60)

    # Create sample data
    np.random.seed(42)
    n_samples = 100

    y_true = np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4])
    y_pred_proba = np.random.beta(2, 5, n_samples)
    y_pred_proba[y_true == 1] += 0.3  # Make responders have higher probabilities
    y_pred_proba = np.clip(y_pred_proba, 0, 1)
    y_pred = (y_pred_proba > 0.5).astype(int)

    # Evaluate
    evaluator = ICIModelEvaluator()
    metrics = evaluator.calculate_metrics(y_true, y_pred, y_pred_proba)
    evaluator.generate_classification_report(y_true, y_pred)
