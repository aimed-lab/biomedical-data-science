"""
Example Data Generator for ICI Efficacy Prediction

This module generates synthetic multi-omics data for testing and demonstration
purposes. It simulates realistic patterns found in cancer immunotherapy research.

Data types generated:
- Gene expression data (PD-1, PD-L1, CTLA-4, etc.)
- Immune cell composition
- Tumor mutation burden
- Cytokine profiles
- Patient outcomes (responder/non-responder)

Author: Claude AI Agent
Date: 2025-11-11
"""

import pandas as pd
import numpy as np
import os


class ICIExampleDataGenerator:
    """
    Generator for synthetic ICI efficacy prediction data.

    This class creates realistic synthetic data that mimics patterns
    observed in real cancer immunotherapy studies.
    """

    def __init__(self, n_samples=200, random_state=42):
        """
        Initialize the data generator.

        Parameters:
        -----------
        n_samples : int, default=200
            Number of patient samples to generate
        random_state : int, default=42
            Random seed for reproducibility
        """
        self.n_samples = n_samples
        self.random_state = random_state
        np.random.seed(random_state)

    def generate_gene_expression_data(self):
        """
        Generate synthetic gene expression data for immune checkpoint genes.

        Returns:
        --------
        pd.DataFrame
            Gene expression data (normalized counts or log2-transformed)
        """
        print(f"Generating gene expression data...")

        # Key immune checkpoint and related genes
        genes = [
            'PD1', 'PDL1', 'PDL2', 'CTLA4', 'LAG3', 'TIM3', 'TIGIT',
            'CD8A', 'CD4', 'IFNG', 'GZMB', 'PRF1', 'CXCL9', 'CXCL10',
            'CD274', 'PDCD1', 'FOXP3', 'IL2', 'IL10', 'TGFB1'
        ]

        # Generate expression values with realistic distributions
        # Higher expression for responders in key genes
        gene_expr_data = {}

        for gene in genes:
            # Base expression (log2-normalized)
            base_expr = np.random.normal(5, 2, self.n_samples)

            # Add some noise and variability
            gene_expr_data[gene] = np.clip(base_expr, 0, 15)

        gene_expr_df = pd.DataFrame(gene_expr_data)

        print(f"  Generated expression data for {len(genes)} genes")
        return gene_expr_df

    def generate_immune_cell_data(self):
        """
        Generate synthetic immune cell composition data.

        Returns:
        --------
        pd.DataFrame
            Immune cell proportions (fractions that sum to ~1)
        """
        print(f"Generating immune cell composition data...")

        # Major immune cell types in tumor microenvironment
        cell_types = [
            'CD8_T_cells',
            'CD4_T_cells',
            'Regulatory_T_cells',
            'NK_cells',
            'B_cells',
            'Macrophages_M1',
            'Macrophages_M2',
            'Dendritic_cells',
            'Neutrophils',
            'Monocytes'
        ]

        # Generate proportions using Dirichlet distribution for realistic composition
        alpha = np.array([2, 2, 0.5, 1, 1, 1.5, 1.5, 0.8, 1, 0.8])
        cell_proportions = np.random.dirichlet(alpha, self.n_samples)

        immune_cell_df = pd.DataFrame(cell_proportions, columns=cell_types)

        print(f"  Generated composition data for {len(cell_types)} cell types")
        return immune_cell_df

    def generate_mutation_data(self):
        """
        Generate synthetic tumor mutation data.

        Returns:
        --------
        pd.DataFrame
            Mutation-related features
        """
        print(f"Generating tumor mutation data...")

        mutation_data = {
            # Tumor mutation burden (mutations per megabase)
            'TMB': np.random.exponential(scale=8, size=self.n_samples),

            # Neoantigen load
            'Neoantigen_count': np.random.poisson(lam=50, size=self.n_samples),

            # Specific oncogenic mutations (binary: present/absent)
            'TP53_mutation': np.random.choice([0, 1], size=self.n_samples, p=[0.5, 0.5]),
            'KRAS_mutation': np.random.choice([0, 1], size=self.n_samples, p=[0.7, 0.3]),
            'EGFR_mutation': np.random.choice([0, 1], size=self.n_samples, p=[0.8, 0.2]),
            'BRAF_mutation': np.random.choice([0, 1], size=self.n_samples, p=[0.85, 0.15]),

            # Microsatellite instability
            'MSI_status': np.random.choice([0, 1], size=self.n_samples, p=[0.85, 0.15]),

            # DNA damage repair pathway alterations
            'DDR_deficiency': np.random.choice([0, 1], size=self.n_samples, p=[0.75, 0.25])
        }

        mutation_df = pd.DataFrame(mutation_data)

        # Clip TMB to realistic range
        mutation_df['TMB'] = np.clip(mutation_df['TMB'], 0, 100)

        print(f"  Generated {len(mutation_data)} mutation features")
        return mutation_df

    def generate_cytokine_data(self):
        """
        Generate synthetic cytokine profile data.

        Returns:
        --------
        pd.DataFrame
            Cytokine concentrations (pg/mL)
        """
        print(f"Generating cytokine profile data...")

        # Key cytokines in tumor microenvironment
        cytokines = {
            'IL6': np.random.lognormal(mean=3, sigma=1, size=self.n_samples),
            'IL10': np.random.lognormal(mean=2, sigma=0.8, size=self.n_samples),
            'TNF_alpha': np.random.lognormal(mean=3.5, sigma=0.9, size=self.n_samples),
            'IFN_gamma': np.random.lognormal(mean=2.5, sigma=1, size=self.n_samples),
            'IL2': np.random.lognormal(mean=1.5, sigma=0.7, size=self.n_samples),
            'IL12': np.random.lognormal(mean=1.8, sigma=0.8, size=self.n_samples),
            'TGF_beta': np.random.lognormal(mean=3.2, sigma=0.9, size=self.n_samples),
            'CXCL9': np.random.lognormal(mean=2.8, sigma=1, size=self.n_samples),
            'CCL5': np.random.lognormal(mean=2.5, sigma=0.9, size=self.n_samples)
        }

        cytokine_df = pd.DataFrame(cytokines)

        print(f"  Generated profiles for {len(cytokines)} cytokines")
        return cytokine_df

    def generate_outcome_labels(self, gene_expr_df, immune_cell_df,
                                mutation_df, cytokine_df):
        """
        Generate outcome labels (responder/non-responder) based on features.

        Creates labels with realistic correlations to the multi-omics data.

        Parameters:
        -----------
        gene_expr_df : pd.DataFrame
            Gene expression data
        immune_cell_df : pd.DataFrame
            Immune cell data
        mutation_df : pd.DataFrame
            Mutation data
        cytokine_df : pd.DataFrame
            Cytokine data

        Returns:
        --------
        np.array
            Binary labels (0=non-responder, 1=responder)
        """
        print(f"Generating outcome labels with realistic correlations...")

        # Create a risk score based on multiple factors
        # Higher score = more likely to respond

        risk_score = np.zeros(self.n_samples)

        # Gene expression contributions
        # High PD-L1, PD-1 expression associated with response
        risk_score += 0.15 * (gene_expr_df['PDL1'].values - gene_expr_df['PDL1'].mean()) / gene_expr_df['PDL1'].std()
        risk_score += 0.15 * (gene_expr_df['PD1'].values - gene_expr_df['PD1'].mean()) / gene_expr_df['PD1'].std()
        risk_score += 0.10 * (gene_expr_df['CD8A'].values - gene_expr_df['CD8A'].mean()) / gene_expr_df['CD8A'].std()
        risk_score += 0.08 * (gene_expr_df['IFNG'].values - gene_expr_df['IFNG'].mean()) / gene_expr_df['IFNG'].std()

        # Immune cell contributions
        # High CD8 T cells, low Tregs associated with response
        risk_score += 0.20 * (immune_cell_df['CD8_T_cells'].values - immune_cell_df['CD8_T_cells'].mean()) / immune_cell_df['CD8_T_cells'].std()
        risk_score -= 0.15 * (immune_cell_df['Regulatory_T_cells'].values - immune_cell_df['Regulatory_T_cells'].mean()) / immune_cell_df['Regulatory_T_cells'].std()
        risk_score += 0.10 * (immune_cell_df['NK_cells'].values - immune_cell_df['NK_cells'].mean()) / immune_cell_df['NK_cells'].std()

        # Mutation contributions
        # High TMB, MSI-high associated with response
        risk_score += 0.25 * (mutation_df['TMB'].values - mutation_df['TMB'].mean()) / mutation_df['TMB'].std()
        risk_score += 0.15 * mutation_df['MSI_status'].values
        risk_score += 0.10 * (mutation_df['Neoantigen_count'].values - mutation_df['Neoantigen_count'].mean()) / mutation_df['Neoantigen_count'].std()

        # Cytokine contributions
        # High IFN-gamma, low IL-10 associated with response
        risk_score += 0.12 * (cytokine_df['IFN_gamma'].values - cytokine_df['IFN_gamma'].mean()) / cytokine_df['IFN_gamma'].std()
        risk_score -= 0.10 * (cytokine_df['IL10'].values - cytokine_df['IL10'].mean()) / cytokine_df['IL10'].std()

        # Convert risk score to probability using logistic function
        probabilities = 1 / (1 + np.exp(-risk_score))

        # Add some randomness to make it realistic (not perfectly predictable)
        probabilities = 0.7 * probabilities + 0.3 * np.random.random(self.n_samples)

        # Generate labels with approximately 40% responders
        threshold = np.percentile(probabilities, 60)
        labels = (probabilities > threshold).astype(int)

        print(f"  Generated {sum(labels)} responders ({sum(labels)/len(labels)*100:.1f}%)")
        print(f"  Generated {len(labels)-sum(labels)} non-responders ({(len(labels)-sum(labels))/len(labels)*100:.1f}%)")

        return labels

    def generate_complete_dataset(self):
        """
        Generate complete multi-omics dataset with labels.

        Returns:
        --------
        dict
            Dictionary containing all data types and labels
        """
        print(f"\n{'='*60}")
        print(f"Generating complete ICI efficacy prediction dataset")
        print(f"Number of samples: {self.n_samples}")
        print(f"{'='*60}\n")

        # Generate all data types
        gene_expr_df = self.generate_gene_expression_data()
        immune_cell_df = self.generate_immune_cell_data()
        mutation_df = self.generate_mutation_data()
        cytokine_df = self.generate_cytokine_data()

        # Generate labels
        labels = self.generate_outcome_labels(
            gene_expr_df, immune_cell_df, mutation_df, cytokine_df
        )

        # Create patient IDs
        patient_ids = [f'Patient_{i:04d}' for i in range(self.n_samples)]

        print(f"\n{'='*60}")
        print(f"Dataset generation completed!")
        print(f"{'='*60}\n")

        return {
            'patient_ids': patient_ids,
            'gene_expression': gene_expr_df,
            'immune_cells': immune_cell_df,
            'mutations': mutation_df,
            'cytokines': cytokine_df,
            'labels': labels
        }

    def save_dataset(self, dataset, output_dir):
        """
        Save the generated dataset to files.

        Parameters:
        -----------
        dataset : dict
            Dataset dictionary from generate_complete_dataset()
        output_dir : str
            Directory to save the files
        """
        print(f"\nSaving dataset to: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)

        # Save each data type to separate CSV files
        dataset['gene_expression'].to_csv(
            f"{output_dir}/gene_expression.csv", index=False
        )
        print(f"  ✓ gene_expression.csv")

        dataset['immune_cells'].to_csv(
            f"{output_dir}/immune_cells.csv", index=False
        )
        print(f"  ✓ immune_cells.csv")

        dataset['mutations'].to_csv(
            f"{output_dir}/mutations.csv", index=False
        )
        print(f"  ✓ mutations.csv")

        dataset['cytokines'].to_csv(
            f"{output_dir}/cytokines.csv", index=False
        )
        print(f"  ✓ cytokines.csv")

        # Save labels with patient IDs
        labels_df = pd.DataFrame({
            'patient_id': dataset['patient_ids'],
            'response': dataset['labels'],
            'response_label': ['Responder' if l == 1 else 'Non-responder'
                              for l in dataset['labels']]
        })
        labels_df.to_csv(f"{output_dir}/labels.csv", index=False)
        print(f"  ✓ labels.csv")

        # Save metadata
        metadata = {
            'n_samples': len(dataset['labels']),
            'n_responders': int(sum(dataset['labels'])),
            'n_non_responders': int(len(dataset['labels']) - sum(dataset['labels'])),
            'n_gene_features': dataset['gene_expression'].shape[1],
            'n_immune_cell_features': dataset['immune_cells'].shape[1],
            'n_mutation_features': dataset['mutations'].shape[1],
            'n_cytokine_features': dataset['cytokines'].shape[1],
            'random_state': self.random_state
        }

        metadata_df = pd.DataFrame([metadata])
        metadata_df.to_csv(f"{output_dir}/metadata.csv", index=False)
        print(f"  ✓ metadata.csv")

        print(f"\nAll files saved successfully!")


def main():
    """Main function to generate example data."""
    print("ICI Efficacy Prediction - Example Data Generator")
    print("="*60)

    # Generate training data
    print("\n>>> Generating TRAINING dataset...")
    train_generator = ICIExampleDataGenerator(n_samples=200, random_state=42)
    train_dataset = train_generator.generate_complete_dataset()
    train_generator.save_dataset(train_dataset, 'data/training')

    # Generate test data
    print("\n>>> Generating TEST dataset...")
    test_generator = ICIExampleDataGenerator(n_samples=50, random_state=123)
    test_dataset = test_generator.generate_complete_dataset()
    test_generator.save_dataset(test_dataset, 'data/test')

    print("\n" + "="*60)
    print("All datasets generated successfully!")
    print("="*60)
    print("\nYou can now use these datasets to:")
    print("  1. Train models using the training data")
    print("  2. Evaluate models using the test data")
    print("  3. Experiment with different preprocessing and modeling approaches")


if __name__ == "__main__":
    main()
