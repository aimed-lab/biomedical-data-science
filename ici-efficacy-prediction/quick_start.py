"""
Quick Start Script for ICI Efficacy Prediction

This script demonstrates the complete workflow:
1. Generate example data
2. Train a model
3. Evaluate performance
4. Make predictions
5. Generate reports

Run this script to test the complete pipeline!

Author: Claude AI Agent
Date: 2025-11-11
"""

import os
import sys

def main():
    """Run the complete quick start workflow."""

    print("\n" + "="*70)
    print("ICI EFFICACY PREDICTION - QUICK START")
    print("="*70 + "\n")

    print("This script will:")
    print("  1. Generate synthetic example data")
    print("  2. Train a Random Forest model")
    print("  3. Evaluate model performance")
    print("  4. Make predictions on test patients")
    print("  5. Generate clinical reports")
    print("\nThis will take approximately 2-3 minutes...\n")

    input("Press Enter to continue...")

    # Step 1: Generate example data
    print("\n" + "="*70)
    print("STEP 1: Generating Example Data")
    print("="*70 + "\n")

    from generate_example_data import ICIExampleDataGenerator

    # Training data
    print("Generating training dataset (200 patients)...")
    train_gen = ICIExampleDataGenerator(n_samples=200, random_state=42)
    train_data = train_gen.generate_complete_dataset()
    train_gen.save_dataset(train_data, 'data/training')

    # Test data
    print("\nGenerating test dataset (50 patients)...")
    test_gen = ICIExampleDataGenerator(n_samples=50, random_state=123)
    test_data = test_gen.generate_complete_dataset()
    test_gen.save_dataset(test_data, 'data/test')

    print("\n✓ Data generation completed!\n")
    input("Press Enter to continue to model training...")

    # Step 2-5: Run complete pipeline
    print("\n" + "="*70)
    print("STEP 2-5: Running Complete ML Pipeline")
    print("="*70 + "\n")

    from ici_prediction_agent import ICIPredictionAgent

    agent = ICIPredictionAgent(
        output_dir='results',
        random_state=42
    )

    results = agent.run_complete_pipeline(
        train_data_dir='data/training',
        test_data_dir='data/test',
        model_type='random_forest',
        tune_hyperparams=False
    )

    # Print summary
    print("\n" + "="*70)
    print("QUICK START COMPLETED SUCCESSFULLY!")
    print("="*70 + "\n")

    print("Results Summary:")
    print("-" * 70)

    if 'metrics' in results:
        metrics = results['metrics']
        print(f"\nModel Performance:")
        print(f"  • Accuracy:    {metrics['accuracy']:.2%}")
        print(f"  • Precision:   {metrics['precision']:.2%}")
        print(f"  • Recall:      {metrics['recall']:.2%}")
        print(f"  • F1-Score:    {metrics['f1_score']:.2%}")
        print(f"  • ROC-AUC:     {metrics['roc_auc']:.3f}")
        print(f"  • PR-AUC:      {metrics['pr_auc']:.3f}")

    if 'predictions' in results:
        preds = results['predictions']
        n_responders = sum(preds['prediction_label'] == 1)
        n_total = len(preds)
        print(f"\nPredictions on Test Patients:")
        print(f"  • Total patients:       {n_total}")
        print(f"  • Predicted responders: {n_responders} ({n_responders/n_total*100:.1f}%)")
        print(f"  • Average confidence:   {preds['confidence'].mean():.1%}")

    print(f"\nGenerated Files:")
    print(f"  • Trained model:        results/trained_model.pkl")
    print(f"  • Preprocessor:         results/preprocessor.pkl")
    print(f"  • Predictions:          results/predictions.csv")
    print(f"  • Evaluation plots:     results/evaluation/")
    print(f"  • Summary report:       results/summary_report.txt")

    print("\n" + "="*70)
    print("Next Steps:")
    print("="*70)
    print("\n1. View evaluation plots in: results/evaluation/")
    print("2. Check predictions in: results/predictions.csv")
    print("3. Read summary report: results/summary_report.txt")
    print("\n4. Try different models:")
    print("   python ici_prediction_agent.py --train-data data/training \\")
    print("       --test-data data/test --model-type xgboost")
    print("\n5. Use the trained model for new predictions (see README.md)")
    print("\n" + "="*70 + "\n")

    # Show example of individual patient prediction
    print("="*70)
    print("Example: Individual Patient Prediction")
    print("="*70 + "\n")

    from prediction import ICIPredictor
    import pandas as pd

    # Load model and preprocessor
    predictor = ICIPredictor()
    predictor.load_model('results/trained_model.pkl')
    predictor.load_preprocessor('results/preprocessor.pkl')

    # Load test data
    gene_expr = pd.read_csv('data/test/gene_expression.csv')
    immune_cells = pd.read_csv('data/test/immune_cells.csv')
    mutations = pd.read_csv('data/test/mutations.csv')
    cytokines = pd.read_csv('data/test/cytokines.csv')

    # Integrate data for first patient
    from data_preprocessing import ICIDataPreprocessor
    temp_preprocessor = ICIDataPreprocessor()
    X_integrated, _ = temp_preprocessor.integrate_multi_omics_data(
        gene_expr=gene_expr.iloc[[0]],
        immune_cells=immune_cells.iloc[[0]],
        mutations=mutations.iloc[[0]],
        cytokines=cytokines.iloc[[0]]
    )

    # Make prediction
    result = predictor.predict_single_patient(
        X_integrated.iloc[0],
        patient_id='Test_Patient_001'
    )

    # Generate clinical report
    report = predictor.generate_patient_report(
        result,
        patient_clinical_data={
            'Age': '65 years',
            'Cancer Type': 'Non-small cell lung cancer',
            'Stage': 'IV',
            'Performance Status': 'ECOG 1'
        }
    )

    print(report)

    print("\n" + "="*70)
    print("Quick start completed! Check README.md for more examples.")
    print("="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nQuick start interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        print("\nPlease ensure all required packages are installed:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
