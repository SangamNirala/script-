#!/usr/bin/env python3
"""
Disease Prediction Data Preprocessor
Converts symptom-disease dataset to binary feature vectors for ML training
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import pickle
import json
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DiseaseDataPreprocessor:
    def __init__(self):
        self.label_encoder = LabelEncoder()
        self.all_symptoms = set()
        self.symptom_to_index = {}
        self.disease_to_label = {}
        self.processed_data = None
        
    def load_raw_data(self, csv_path='dataset.csv'):
        """Load the raw dataset"""
        logger.info(f"Loading raw data from {csv_path}")
        df = pd.read_csv(csv_path)
        logger.info(f"Raw data shape: {df.shape}")
        logger.info(f"Number of unique diseases: {df['Disease'].nunique()}")
        return df
    
    def extract_all_symptoms(self, df):
        """Extract all unique symptoms from the dataset"""
        logger.info("Extracting all unique symptoms...")
        
        # Get all symptom columns (excluding Disease column)
        symptom_cols = [col for col in df.columns if col.startswith('Symptom_')]
        
        # Collect all symptoms
        for col in symptom_cols:
            symptoms_in_col = df[col].dropna().str.strip()
            # Filter out empty strings and add to set
            symptoms_in_col = symptoms_in_col[symptoms_in_col != '']
            self.all_symptoms.update(symptoms_in_col)
        
        # Remove any empty or None values
        self.all_symptoms.discard('')
        self.all_symptoms.discard(None)
        
        # Convert to sorted list for consistency
        self.all_symptoms = sorted(list(self.all_symptoms))
        
        # Create symptom to index mapping
        self.symptom_to_index = {symptom: idx for idx, symptom in enumerate(self.all_symptoms)}
        
        logger.info(f"Total unique symptoms found: {len(self.all_symptoms)}")
        return self.all_symptoms
    
    def create_binary_features(self, df):
        """Convert symptom data to binary feature vectors"""
        logger.info("Creating binary feature vectors...")
        
        num_samples = len(df)
        num_symptoms = len(self.all_symptoms)
        
        # Initialize binary feature matrix
        X = np.zeros((num_samples, num_symptoms), dtype=int)
        diseases = []
        
        symptom_cols = [col for col in df.columns if col.startswith('Symptom_')]
        
        for idx, row in df.iterrows():
            # Get disease label
            diseases.append(row['Disease'])
            
            # Process symptoms for this row
            for col in symptom_cols:
                symptom = row[col]
                if pd.notna(symptom) and symptom.strip() != '':
                    symptom = symptom.strip()
                    if symptom in self.symptom_to_index:
                        symptom_idx = self.symptom_to_index[symptom]
                        X[idx, symptom_idx] = 1
        
        logger.info(f"Binary feature matrix shape: {X.shape}")
        return X, diseases
    
    def encode_diseases(self, diseases):
        """Encode disease labels"""
        logger.info("Encoding disease labels...")
        
        y = self.label_encoder.fit_transform(diseases)
        self.disease_to_label = {disease: label for label, disease in enumerate(self.label_encoder.classes_)}
        
        logger.info(f"Number of disease classes: {len(self.label_encoder.classes_)}")
        return y
    
    def process_data(self, csv_path='dataset.csv'):
        """Main processing pipeline"""
        logger.info("=== Starting Data Preprocessing Pipeline ===")
        
        # Load data
        df = self.load_raw_data(csv_path)
        
        # Extract symptoms
        self.extract_all_symptoms(df)
        
        # Create binary features
        X, diseases = self.create_binary_features(df)
        
        # Encode diseases
        y = self.encode_diseases(diseases)
        
        # Store processed data
        self.processed_data = {
            'X': X,
            'y': y,
            'feature_names': self.all_symptoms,
            'target_names': list(self.label_encoder.classes_),
            'disease_to_label': self.disease_to_label,
            'symptom_to_index': self.symptom_to_index
        }
        
        logger.info("=== Data Preprocessing Complete ===")
        return self.processed_data
    
    def save_processed_data(self, output_dir='/app'):
        """Save processed data and metadata"""
        if self.processed_data is None:
            raise ValueError("No processed data to save. Run process_data() first.")
        
        logger.info(f"Saving processed data to {output_dir}")
        
        # Save feature matrix and labels
        np.save(f'{output_dir}/X_features.npy', self.processed_data['X'])
        np.save(f'{output_dir}/y_labels.npy', self.processed_data['y'])
        
        # Save feature names and symptom mapping
        with open(f'{output_dir}/symptom_names.pkl', 'wb') as f:
            pickle.dump(self.processed_data['feature_names'], f)
        
        # Save disease names and mappings
        with open(f'{output_dir}/disease_names.pkl', 'wb') as f:
            pickle.dump(self.processed_data['target_names'], f)
        
        with open(f'{output_dir}/disease_mapping.pkl', 'wb') as f:
            pickle.dump(self.disease_to_label, f)
        
        with open(f'{output_dir}/symptom_mapping.pkl', 'wb') as f:
            pickle.dump(self.symptom_to_index, f)
        
        # Save label encoder
        with open(f'{output_dir}/label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        # Save metadata
        metadata = {
            'num_samples': self.processed_data['X'].shape[0],
            'num_features': self.processed_data['X'].shape[1],
            'num_classes': len(self.processed_data['target_names']),
            'processing_date': datetime.now().isoformat(),
            'feature_names': self.processed_data['feature_names'],
            'target_names': self.processed_data['target_names']
        }
        
        with open(f'{output_dir}/preprocessing_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        logger.info("All processed data saved successfully!")
        return metadata
    
    def get_summary(self):
        """Get preprocessing summary"""
        if self.processed_data is None:
            return "No data processed yet."
        
        summary = f"""
=== Disease Prediction Dataset Summary ===
Samples: {self.processed_data['X'].shape[0]}
Symptoms (Features): {self.processed_data['X'].shape[1]}
Diseases (Classes): {len(self.processed_data['target_names'])}

Top 10 Diseases:
{self.processed_data['target_names'][:10]}

Sample Symptoms:
{self.processed_data['feature_names'][:15]}
...
        """
        return summary

if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = DiseaseDataPreprocessor()
    
    # Process the data
    processed_data = preprocessor.process_data('dataset.csv')
    
    # Save processed data
    metadata = preprocessor.save_processed_data()
    
    # Print summary
    print(preprocessor.get_summary())
    print(f"\nMetadata: {json.dumps(metadata, indent=2)}")