"""
Prediction Module for ICI Efficacy Prediction

This module handles making predictions for new cancer patients using
trained models and preprocessors.

Features:
- Individual patient predictions
- Batch predictions
- Confidence intervals
- Treatment recommendations
- Clinical reports

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


class ICIPredictor:
    """
    Predictor for ICI efficacy in new cancer patients.

    This class handles:
    1. Loading trained models and preprocessors
    2. Making predictions for new patients
    3. Generating confidence scores
    4. Providing treatment recommendations
    5. Creating clinical reports
    """

    def __init__(self, model=None, preprocessor=None):
        """
        Initialize the predictor.

        Parameters:
        -----------
        model : sklearn estimator, optional
            Trained prediction model
        preprocessor : ICIDataPreprocessor, optional
            Fitted data preprocessor
        """
        self.model = model
        self.preprocessor = preprocessor
        self.predictions = None

    def load_model(self, model_path):
        """
        Load a trained model.

        Parameters:
        -----------
        model_path : str
            Path to the saved model
        """
        from model_training import ICIModelTrainer

        trainer = ICIModelTrainer.load_model(model_path)
        self.model = trainer.model
        print(f"Model loaded successfully from: {model_path}")

    def load_preprocessor(self, preprocessor_path):
        """
        Load a fitted preprocessor.

        Parameters:
        -----------
        preprocessor_path : str
            Path to the saved preprocessor
        """
        from data_preprocessing import ICIDataPreprocessor

        self.preprocessor = ICIDataPreprocessor.load_preprocessor(preprocessor_path)
        print(f"Preprocessor loaded successfully from: {preprocessor_path}")

    def predict_single_patient(self, patient_data, patient_id=None):
        """
        Make prediction for a single patient.

        Parameters:
        -----------
        patient_data : pd.Series or dict
            Patient's feature values
        patient_id : str, optional
            Patient identifier

        Returns:
        --------
        dict
            Prediction results including class, probability, and recommendation
        """
        if self.model is None:
            raise ValueError("No model loaded. Load a model first.")

        # Convert to DataFrame if needed
        if isinstance(patient_data, dict):
            patient_data = pd.Series(patient_data)

        # Reshape for prediction
        X = patient_data.values.reshape(1, -1)

        # Preprocess if preprocessor available
        if self.preprocessor is not None:
            feature_names = patient_data.index.tolist()
            X_df = pd.DataFrame(X, columns=feature_names)
            X_df = self.preprocessor.preprocess_pipeline(X_df, fit=False,
                                                         perform_feature_selection=True)
            X = X_df.values

        # Make prediction
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]

        # Create result
        result = {
            'patient_id': patient_id if patient_id else 'Unknown',
            'prediction': 'Responder' if prediction == 1 else 'Non-responder',
            'prediction_label': int(prediction),
            'responder_probability': float(probability[1]),
            'non_responder_probability': float(probability[0]),
            'confidence': float(max(probability)),
            'recommendation': self._generate_recommendation(probability[1])
        }

        return result

    def predict_batch(self, patient_data_df, patient_ids=None):
        """
        Make predictions for multiple patients.

        Parameters:
        -----------
        patient_data_df : pd.DataFrame
            DataFrame with patient feature values (rows=patients, cols=features)
        patient_ids : list, optional
            List of patient identifiers

        Returns:
        --------
        pd.DataFrame
            Prediction results for all patients
        """
        if self.model is None:
            raise ValueError("No model loaded. Load a model first.")

        print(f"\n{'='*60}")
        print(f"Making predictions for {len(patient_data_df)} patients...")
        print(f"{'='*60}")

        # Preprocess if preprocessor available
        if self.preprocessor is not None:
            X = self.preprocessor.preprocess_pipeline(patient_data_df, fit=False,
                                                      perform_feature_selection=True)
        else:
            X = patient_data_df

        # Make predictions
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)

        # Create results DataFrame
        results = pd.DataFrame({
            'patient_id': patient_ids if patient_ids is not None else [f'Patient_{i}' for i in range(len(X))],
            'prediction': ['Responder' if p == 1 else 'Non-responder' for p in predictions],
            'prediction_label': predictions,
            'responder_probability': probabilities[:, 1],
            'non_responder_probability': probabilities[:, 0],
            'confidence': np.max(probabilities, axis=1)
        })

        # Add recommendations
        results['recommendation'] = results['responder_probability'].apply(
            self._generate_recommendation
        )

        # Store predictions
        self.predictions = results

        # Print summary
        self._print_batch_summary(results)

        return results

    def _generate_recommendation(self, responder_probability):
        """
        Generate treatment recommendation based on probability.

        Parameters:
        -----------
        responder_probability : float
            Probability of being a responder

        Returns:
        --------
        str
            Treatment recommendation
        """
        if responder_probability >= 0.7:
            return "STRONGLY RECOMMEND: High likelihood of response to ICI therapy"
        elif responder_probability >= 0.5:
            return "RECOMMEND: Moderate likelihood of response to ICI therapy"
        elif responder_probability >= 0.3:
            return "CONSIDER: Low-moderate likelihood of response - discuss alternatives"
        else:
            return "NOT RECOMMENDED: Low likelihood of response - consider alternative therapies"

    def _print_batch_summary(self, results):
        """
        Print summary of batch predictions.

        Parameters:
        -----------
        results : pd.DataFrame
            Prediction results
        """
        n_total = len(results)
        n_responders = sum(results['prediction_label'] == 1)
        n_non_responders = n_total - n_responders

        avg_resp_prob = results['responder_probability'].mean()
        avg_confidence = results['confidence'].mean()

        print(f"\nPrediction Summary:")
        print(f"{'-'*60}")
        print(f"Total patients:       {n_total}")
        print(f"Predicted responders: {n_responders} ({n_responders/n_total*100:.1f}%)")
        print(f"Predicted non-responders: {n_non_responders} ({n_non_responders/n_total*100:.1f}%)")
        print(f"Average responder probability: {avg_resp_prob:.3f}")
        print(f"Average prediction confidence: {avg_confidence:.3f}")

    def generate_patient_report(self, patient_result, patient_clinical_data=None):
        """
        Generate a detailed clinical report for a patient.

        Parameters:
        -----------
        patient_result : dict
            Prediction result from predict_single_patient
        patient_clinical_data : dict, optional
            Additional clinical information (age, cancer type, stage, etc.)

        Returns:
        --------
        str
            Formatted clinical report
        """
        report = []
        report.append("="*70)
        report.append("IMMUNE CHECKPOINT INHIBITOR EFFICACY PREDICTION REPORT")
        report.append("="*70)
        report.append("")

        # Patient Information
        report.append("PATIENT INFORMATION:")
        report.append("-"*70)
        report.append(f"Patient ID: {patient_result['patient_id']}")

        if patient_clinical_data:
            for key, value in patient_clinical_data.items():
                report.append(f"{key.title()}: {value}")
        report.append("")

        # Prediction Results
        report.append("PREDICTION RESULTS:")
        report.append("-"*70)
        report.append(f"Predicted Response:     {patient_result['prediction']}")
        report.append(f"Confidence Level:       {patient_result['confidence']:.1%}")
        report.append("")

        report.append("Response Probabilities:")
        report.append(f"  - Responder:          {patient_result['responder_probability']:.1%}")
        report.append(f"  - Non-responder:      {patient_result['non_responder_probability']:.1%}")
        report.append("")

        # Clinical Recommendation
        report.append("CLINICAL RECOMMENDATION:")
        report.append("-"*70)
        report.append(patient_result['recommendation'])
        report.append("")

        # Interpretation
        report.append("INTERPRETATION:")
        report.append("-"*70)
        confidence = patient_result['confidence']
        prob_resp = patient_result['responder_probability']

        if confidence >= 0.8:
            report.append("• High confidence prediction - strong evidence from immune profile")
        elif confidence >= 0.6:
            report.append("• Moderate confidence prediction - reasonable evidence from immune profile")
        else:
            report.append("• Lower confidence prediction - limited discriminative evidence")
            report.append("• Consider additional biomarkers or clinical factors")

        if prob_resp >= 0.5:
            report.append("• Patient's immune profile suggests potential benefit from ICI therapy")
            report.append("• Monitor for immune-related adverse events during treatment")
        else:
            report.append("• Patient's immune profile suggests limited benefit from ICI therapy")
            report.append("• Consider alternative treatment options or combination therapies")

        report.append("")

        # Disclaimer
        report.append("IMPORTANT NOTES:")
        report.append("-"*70)
        report.append("• This prediction is based on immune profile data and machine learning models")
        report.append("• Should be used as a decision support tool, not as sole basis for treatment")
        report.append("• Clinical judgment and additional diagnostic information are essential")
        report.append("• Individual patient factors may influence actual treatment response")
        report.append("")
        report.append("="*70)

        return "\n".join(report)

    def save_predictions(self, filepath, format='csv'):
        """
        Save batch predictions to file.

        Parameters:
        -----------
        filepath : str
            Path to save predictions
        format : str, default='csv'
            File format: 'csv', 'excel', or 'json'
        """
        if self.predictions is None:
            raise ValueError("No predictions to save. Run predict_batch first.")

        if format == 'csv':
            self.predictions.to_csv(filepath, index=False)
        elif format == 'excel':
            self.predictions.to_excel(filepath, index=False)
        elif format == 'json':
            self.predictions.to_json(filepath, orient='records', indent=2)
        else:
            raise ValueError(f"Unknown format: {format}")

        print(f"\nPredictions saved to: {filepath}")

    def get_high_confidence_predictions(self, confidence_threshold=0.8):
        """
        Get predictions with high confidence.

        Parameters:
        -----------
        confidence_threshold : float, default=0.8
            Minimum confidence threshold

        Returns:
        --------
        pd.DataFrame
            High confidence predictions
        """
        if self.predictions is None:
            raise ValueError("No predictions available. Run predict_batch first.")

        high_conf = self.predictions[
            self.predictions['confidence'] >= confidence_threshold
        ].copy()

        print(f"\n{len(high_conf)} patients with confidence >= {confidence_threshold}")
        return high_conf

    def get_borderline_predictions(self, lower_threshold=0.4, upper_threshold=0.6):
        """
        Get borderline predictions that may need additional review.

        Parameters:
        -----------
        lower_threshold : float, default=0.4
            Lower probability threshold
        upper_threshold : float, default=0.6
            Upper probability threshold

        Returns:
        --------
        pd.DataFrame
            Borderline predictions
        """
        if self.predictions is None:
            raise ValueError("No predictions available. Run predict_batch first.")

        borderline = self.predictions[
            (self.predictions['responder_probability'] >= lower_threshold) &
            (self.predictions['responder_probability'] <= upper_threshold)
        ].copy()

        print(f"\n{len(borderline)} patients with borderline predictions "
              f"({lower_threshold}-{upper_threshold} probability)")
        return borderline


if __name__ == "__main__":
    # Example usage
    print("ICI Predictor - Example Usage")
    print("="*60)

    # Create sample patient data
    np.random.seed(42)

    # Single patient
    patient_features = {
        'GeneExpr_PDL1': 2.5,
        'GeneExpr_PD1': 1.8,
        'GeneExpr_CTLA4': 1.2,
        'ImmuneCell_CD8_T': 0.25,
        'ImmuneCell_CD4_T': 0.30,
        'ImmuneCell_NK': 0.15,
        'Mutation_TMB': 12.5,
        'Cytokine_IL6': 35.2,
        'Cytokine_TNFa': 28.7
    }

    # Note: In real usage, you would load trained model and preprocessor
    print("\nExample patient features:")
    for feature, value in patient_features.items():
        print(f"  {feature}: {value}")

    print("\n[In actual use, load model and preprocessor, then make predictions]")
    print("predictor = ICIPredictor()")
    print("predictor.load_model('models/trained_model.pkl')")
    print("predictor.load_preprocessor('models/preprocessor.pkl')")
    print("result = predictor.predict_single_patient(patient_features, patient_id='P001')")
