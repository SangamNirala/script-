#!/usr/bin/env python3
"""
Advanced Disease Prediction Model Training Pipeline
Comprehensive ML pipeline with XGBoost, hyperparameter tuning, and robust evaluation
"""

import numpy as np
import pandas as pd
import pickle
import json
import logging
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any

# ML Libraries
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, GridSearchCV, 
    RandomizedSearchCV, cross_val_score, cross_validate
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    average_precision_score, balanced_accuracy_score,
    top_k_accuracy_score
)
from sklearn.utils.class_weight import compute_class_weight
import xgboost as xgb
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DiseaseModelTrainer:
    """Advanced ML Training Pipeline for Disease Prediction"""
    
    def __init__(self, data_dir='/app', output_dir='/app/models'):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize containers
        self.X = None
        self.y = None
        self.symptom_names = None
        self.disease_names = None
        self.label_encoder = None
        
        # Training containers
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        
        # Model containers
        self.best_model = None
        self.training_history = {}
        self.evaluation_results = {}
        
        logger.info("=== Disease Model Trainer Initialized ===")
    
    def load_preprocessed_data(self) -> bool:
        """Load preprocessed data from Phase 1"""
        try:
            logger.info("Loading preprocessed data...")
            
            # Load feature matrix and labels
            self.X = np.load(self.data_dir / 'X_features.npy')
            self.y = np.load(self.data_dir / 'y_labels.npy')
            
            # Load metadata
            with open(self.data_dir / 'symptom_names.pkl', 'rb') as f:
                self.symptom_names = pickle.load(f)
            
            with open(self.data_dir / 'disease_names.pkl', 'rb') as f:
                self.disease_names = pickle.load(f)
                
            with open(self.data_dir / 'label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)
            
            logger.info(f"Data loaded successfully:")
            logger.info(f"  - Samples: {self.X.shape[0]}")
            logger.info(f"  - Features: {self.X.shape[1]}")
            logger.info(f"  - Classes: {len(self.disease_names)}")
            logger.info(f"  - Label range: {self.y.min()} to {self.y.max()}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return False
    
    def create_data_splits(self, test_size=0.2, val_size=0.2, random_state=42) -> bool:
        """Create stratified train/validation/test splits"""
        try:
            logger.info("Creating stratified data splits...")
            
            # First split: train+val vs test
            X_temp, self.X_test, y_temp, self.y_test = train_test_split(
                self.X, self.y,
                test_size=test_size,
                random_state=random_state,
                stratify=self.y
            )
            
            # Second split: train vs val
            val_size_adjusted = val_size / (1 - test_size)
            self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_size_adjusted,
                random_state=random_state,
                stratify=y_temp
            )
            
            logger.info(f"Data splits created:")
            logger.info(f"  - Training: {self.X_train.shape[0]} samples ({self.X_train.shape[0]/self.X.shape[0]*100:.1f}%)")
            logger.info(f"  - Validation: {self.X_val.shape[0]} samples ({self.X_val.shape[0]/self.X.shape[0]*100:.1f}%)")
            logger.info(f"  - Test: {self.X_test.shape[0]} samples ({self.X_test.shape[0]/self.X.shape[0]*100:.1f}%)")
            
            # Verify class distribution
            self._log_class_distribution()
            
            return True
            
        except Exception as e:
            logger.error(f"Error creating data splits: {e}")
            return False
    
    def _log_class_distribution(self):
        """Log class distributions across splits"""
        logger.info("Class distribution verification:")
        
        train_dist = np.bincount(self.y_train) / len(self.y_train) * 100
        val_dist = np.bincount(self.y_val) / len(self.y_val) * 100
        test_dist = np.bincount(self.y_test) / len(self.y_test) * 100
        
        # Check for class imbalance
        min_class_pct = train_dist.min()
        max_class_pct = train_dist.max()
        imbalance_ratio = max_class_pct / min_class_pct
        
        logger.info(f"  - Min class: {min_class_pct:.2f}%, Max class: {max_class_pct:.2f}%")
        logger.info(f"  - Imbalance ratio: {imbalance_ratio:.2f}:1")
        
        if imbalance_ratio > 5:
            logger.warning("High class imbalance detected! Consider using class weights.")
    
    def get_baseline_model_params(self, enable_early_stopping=True) -> Dict:
        """Get baseline XGBoost parameters optimized for medical data"""
        n_classes = len(self.disease_names)
        n_samples = self.X_train.shape[0]
        
        # Compute class weights for imbalanced data
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(self.y_train),
            y=self.y_train
        )
        
        baseline_params = {
            # Core parameters
            'objective': 'multi:softprob',
            'num_class': n_classes,
            'eval_metric': ['mlogloss', 'merror'],
            
            # Learning parameters
            'learning_rate': 0.1,
            'max_depth': 6,
            'min_child_weight': 3,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'colsample_bylevel': 0.8,
            
            # Regularization
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'gamma': 0.1,
            
            # Performance
            'n_estimators': 300,
            'random_state': 42,
            'n_jobs': -1,
            'verbosity': 1,
        }
        
        # Only add early stopping if enabled (not compatible with cross-validation)
        if enable_early_stopping:
            baseline_params['early_stopping_rounds'] = 50
        
        logger.info(f"Baseline model parameters configured for {n_classes} classes")
        return baseline_params
    
    def define_hyperparameter_search_space(self, light_mode=False) -> Dict:
        """Define comprehensive hyperparameter search space"""
        if light_mode:
            # Lighter search space for faster training
            param_grid = {
                'learning_rate': [0.05, 0.1, 0.15],
                'max_depth': [4, 6, 8],
                'min_child_weight': [1, 3, 5],
                'subsample': [0.8, 0.9, 1.0],
                'colsample_bytree': [0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.1, 0.5],
                'reg_lambda': [0.5, 1.0, 2.0],
                'gamma': [0, 0.1, 0.5],
                'n_estimators': [100, 200, 300],  # Reduced max
            }
        else:
            # Full search space
            param_grid = {
                'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
                'max_depth': [4, 5, 6, 7, 8, 9],
                'min_child_weight': [1, 2, 3, 4, 5],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bylevel': [0.6, 0.7, 0.8, 0.9, 1.0],
                'reg_alpha': [0, 0.01, 0.1, 0.5, 1.0],
                'reg_lambda': [0.1, 0.5, 1.0, 2.0, 5.0],
                'gamma': [0, 0.01, 0.1, 0.5, 1.0],
                'n_estimators': [200, 300, 500, 700, 1000],
            }
        
        # Calculate total combinations
        total_combinations = 1
        for key, values in param_grid.items():
            total_combinations *= len(values)
            
        logger.info(f"Hyperparameter search space ({'LIGHT' if light_mode else 'FULL'}): {total_combinations:,} total combinations")
        
        return param_grid
    
    def train_baseline_model(self) -> xgb.XGBClassifier:
        """Train baseline model for comparison"""
        logger.info("=== Training Baseline Model ===")
        start_time = time.time()
        
        baseline_params = self.get_baseline_model_params(enable_early_stopping=True)
        
        # Create model
        baseline_model = xgb.XGBClassifier(**baseline_params)
        
        # Train with validation monitoring
        baseline_model.fit(
            self.X_train, self.y_train,
            eval_set=[(self.X_train, self.y_train), (self.X_val, self.y_val)],
            verbose=False
        )
        
        # Evaluate baseline
        train_score = baseline_model.score(self.X_train, self.y_train)
        val_score = baseline_model.score(self.X_val, self.y_val)
        
        training_time = time.time() - start_time
        
        logger.info(f"Baseline model trained in {training_time:.2f} seconds")
        logger.info(f"  - Training accuracy: {train_score:.4f}")
        logger.info(f"  - Validation accuracy: {val_score:.4f}")
        logger.info(f"  - Best iteration: {baseline_model.best_iteration}")
        
        # Store baseline results
        self.training_history['baseline'] = {
            'train_accuracy': train_score,
            'val_accuracy': val_score,
            'training_time': training_time,
            'best_iteration': baseline_model.best_iteration
        }
        
        return baseline_model
    
    def perform_hyperparameter_tuning(self, search_method='randomized', n_iter=100, cv_folds=5, light_mode=False) -> xgb.XGBClassifier:
        """Perform comprehensive hyperparameter tuning"""
        logger.info(f"=== Starting {search_method.title()} Hyperparameter Search ===")
        logger.info(f"Cross-validation: {cv_folds}-fold")
        
        start_time = time.time()
        
        # Get base parameters WITHOUT early stopping (incompatible with CV)
        base_params = self.get_baseline_model_params(enable_early_stopping=False)
        base_model = xgb.XGBClassifier(**base_params)
        
        # Get search space
        param_grid = self.define_hyperparameter_search_space(light_mode=light_mode)
        
        # Configure cross-validation
        cv_strategy = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42
        )
        
        # Choose search method
        if search_method.lower() == 'grid':
            logger.info("Using GridSearchCV (exhaustive search)")
            search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                scoring='accuracy',
                cv=cv_strategy,
                n_jobs=-1,
                verbose=2,
                error_score='raise'
            )
        else:
            logger.info(f"Using RandomizedSearchCV ({n_iter} iterations)")
            search = RandomizedSearchCV(
                estimator=base_model,
                param_distributions=param_grid,
                n_iter=n_iter,
                scoring='accuracy',
                cv=cv_strategy,
                n_jobs=-1,
                random_state=42,
                verbose=2,
                error_score='raise'
            )
        
        # Perform search
        logger.info("Starting hyperparameter search... This may take 1-2 hours")
        search.fit(self.X_train, self.y_train)
        
        search_time = time.time() - start_time
        
        # Log results
        logger.info(f"Hyperparameter search completed in {search_time/3600:.2f} hours")
        logger.info(f"Best cross-validation score: {search.best_score_:.4f}")
        logger.info(f"Best parameters: {search.best_params_}")
        
        # Store tuning results
        self.training_history['hyperparameter_tuning'] = {
            'method': search_method,
            'best_score': search.best_score_,
            'best_params': search.best_params_,
            'search_time': search_time,
            'cv_folds': cv_folds,
            'n_iter': n_iter if search_method == 'randomized' else 'all'
        }
        
        return search.best_estimator_
    
    def perform_cross_validation(self, model: xgb.XGBClassifier, cv_folds=10) -> Dict:
        """Perform comprehensive cross-validation evaluation"""
        logger.info(f"=== Performing {cv_folds}-Fold Cross-Validation ===")
        start_time = time.time()
        
        # Define scoring metrics for medical applications
        scoring_metrics = {
            'accuracy': 'accuracy',
            'balanced_accuracy': 'balanced_accuracy',
            'precision_macro': 'precision_macro',
            'recall_macro': 'recall_macro',
            'f1_macro': 'f1_macro',
            'f1_weighted': 'f1_weighted',
            'roc_auc_ovr': 'roc_auc_ovr',  # One-vs-Rest for multiclass
        }
        
        # Configure cross-validation
        cv_strategy = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=42
        )
        
        # Perform cross-validation
        cv_results = cross_validate(
            model, self.X_train, self.y_train,
            cv=cv_strategy,
            scoring=scoring_metrics,
            n_jobs=-1,
            verbose=1,
            return_train_score=True
        )
        
        cv_time = time.time() - start_time
        
        # Calculate statistics
        cv_stats = {}
        for metric in scoring_metrics.keys():
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            cv_stats[metric] = {
                'test_mean': np.mean(test_scores),
                'test_std': np.std(test_scores),
                'test_min': np.min(test_scores),
                'test_max': np.max(test_scores),
                'train_mean': np.mean(train_scores),
                'train_std': np.std(train_scores),
                'overfitting': np.mean(train_scores) - np.mean(test_scores)
            }
        
        # Log results
        logger.info(f"Cross-validation completed in {cv_time:.2f} seconds")
        logger.info("Cross-validation results:")
        
        for metric, stats in cv_stats.items():
            logger.info(f"  {metric.upper()}:")
            logger.info(f"    Test: {stats['test_mean']:.4f} ± {stats['test_std']:.4f}")
            logger.info(f"    Train: {stats['train_mean']:.4f} ± {stats['train_std']:.4f}")
            logger.info(f"    Overfitting: {stats['overfitting']:.4f}")
        
        # Store CV results
        self.training_history['cross_validation'] = {
            'cv_folds': cv_folds,
            'cv_time': cv_time,
            'metrics': cv_stats,
            'raw_results': cv_results
        }
        
        return cv_stats
    
    def evaluate_model_comprehensive(self, model: xgb.XGBClassifier) -> Dict:
        """Comprehensive model evaluation on all splits"""
        logger.info("=== Comprehensive Model Evaluation ===")
        
        evaluation_results = {}
        
        # Evaluate on all splits
        splits = {
            'train': (self.X_train, self.y_train),
            'validation': (self.X_val, self.y_val),
            'test': (self.X_test, self.y_test)
        }
        
        for split_name, (X, y_true) in splits.items():
            logger.info(f"Evaluating on {split_name} set...")
            
            # Get predictions
            y_pred = model.predict(X)
            y_pred_proba = model.predict_proba(X)
            
            # Calculate metrics
            metrics = {
                'accuracy': accuracy_score(y_true, y_pred),
                'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
                'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
                'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
                'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
                'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            }
            
            # Top-k accuracy for medical applications
            for k in [3, 5]:
                if len(self.disease_names) >= k:
                    top_k_acc = top_k_accuracy_score(y_true, y_pred_proba, k=k)
                    metrics[f'top_{k}_accuracy'] = top_k_acc
            
            # ROC AUC for multiclass
            try:
                roc_auc = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='macro')
                metrics['roc_auc_macro'] = roc_auc
            except ValueError:
                logger.warning(f"Could not calculate ROC AUC for {split_name} set")
            
            evaluation_results[split_name] = metrics
            
            # Log key metrics
            logger.info(f"  {split_name.upper()} Results:")
            logger.info(f"    Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"    Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
            logger.info(f"    F1 (Macro): {metrics['f1_macro']:.4f}")
            logger.info(f"    F1 (Weighted): {metrics['f1_weighted']:.4f}")
            if 'top_3_accuracy' in metrics:
                logger.info(f"    Top-3 Accuracy: {metrics['top_3_accuracy']:.4f}")
            if 'top_5_accuracy' in metrics:
                logger.info(f"    Top-5 Accuracy: {metrics['top_5_accuracy']:.4f}")
        
        # Generate classification report for test set
        test_report = classification_report(
            self.y_test, model.predict(self.X_test),
            target_names=[str(name) for name in self.disease_names],
            output_dict=True,
            zero_division=0
        )
        
        evaluation_results['classification_report'] = test_report
        
        # Generate confusion matrix for test set
        test_cm = confusion_matrix(self.y_test, model.predict(self.X_test))
        evaluation_results['confusion_matrix'] = test_cm.tolist()
        
        # Feature importance analysis
        feature_importance = model.feature_importances_
        feature_importance_dict = {
            symptom: float(importance) 
            for symptom, importance in zip(self.symptom_names, feature_importance)
        }
        
        # Sort by importance
        sorted_features = sorted(
            feature_importance_dict.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        evaluation_results['feature_importance'] = {
            'raw': feature_importance_dict,
            'sorted': sorted_features[:20]  # Top 20 features
        }
        
        logger.info("Top 10 most important symptoms:")
        for symptom, importance in sorted_features[:10]:
            logger.info(f"  {symptom}: {importance:.4f}")
        
        self.evaluation_results = evaluation_results
        return evaluation_results
    
    def save_model_and_results(self, model: xgb.XGBClassifier, model_name='disease_prediction_model'):
        """Save trained model and all results"""
        logger.info("=== Saving Model and Results ===")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_dir = self.output_dir / f"{model_name}_{timestamp}"
        model_dir.mkdir(exist_ok=True)
        
        # Save the model
        model_path = model_dir / 'model.joblib'
        joblib.dump(model, model_path)
        logger.info(f"Model saved to: {model_path}")
        
        # Save model in XGBoost native format for faster loading
        xgb_model_path = model_dir / 'model.xgb'
        model.save_model(xgb_model_path)
        logger.info(f"XGBoost model saved to: {xgb_model_path}")
        
        # Save metadata
        metadata = {
            'model_name': model_name,
            'timestamp': timestamp,
            'training_date': datetime.now().isoformat(),
            'model_type': 'XGBClassifier',
            'n_features': len(self.symptom_names),
            'n_classes': len(self.disease_names),
            'symptom_names': self.symptom_names,
            'disease_names': [str(name) for name in self.disease_names],
            'data_shape': {
                'train': self.X_train.shape,
                'validation': self.X_val.shape,
                'test': self.X_test.shape
            }
        }
        
        with open(model_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save training history
        with open(model_dir / 'training_history.json', 'w') as f:
            json.dump(self.training_history, f, indent=2, default=str)
        
        # Save evaluation results
        with open(model_dir / 'evaluation_results.json', 'w') as f:
            json.dump(self.evaluation_results, f, indent=2, default=str)
        
        # Save supporting files for deployment
        joblib.dump(self.symptom_names, model_dir / 'symptom_names.pkl')
        joblib.dump(self.disease_names, model_dir / 'disease_names.pkl')
        joblib.dump(self.label_encoder, model_dir / 'label_encoder.pkl')
        
        # Create a simple model interface for easy loading
        model_interface = {
            'model_path': str(model_path),
            'xgb_model_path': str(xgb_model_path),
            'symptom_names_path': str(model_dir / 'symptom_names.pkl'),
            'disease_names_path': str(model_dir / 'disease_names.pkl'),
            'label_encoder_path': str(model_dir / 'label_encoder.pkl'),
            'metadata_path': str(model_dir / 'metadata.json')
        }
        
        with open(model_dir / 'model_interface.json', 'w') as f:
            json.dump(model_interface, f, indent=2)
        
        # Save to main app directory for easy access
        main_model_path = self.data_dir / 'trained_disease_model.joblib'
        joblib.dump(model, main_model_path)
        
        # Copy essential files to main directory
        import shutil
        shutil.copy(model_dir / 'symptom_names.pkl', self.data_dir / 'trained_symptom_names.pkl')
        shutil.copy(model_dir / 'disease_names.pkl', self.data_dir / 'trained_disease_names.pkl')
        shutil.copy(model_dir / 'label_encoder.pkl', self.data_dir / 'trained_label_encoder.pkl')
        shutil.copy(model_dir / 'metadata.json', self.data_dir / 'trained_model_metadata.json')
        
        logger.info(f"All files saved to: {model_dir}")
        logger.info(f"Main model also saved to: {main_model_path}")
        
        return str(model_dir)
    
    def run_complete_training_pipeline(self, 
                                     hyperparameter_tuning=True,
                                     search_method='randomized',
                                     n_iter=50,
                                     cv_folds=5,
                                     save_model=True,
                                     light_mode=True):
        """Run the complete ML training pipeline"""
        logger.info("🚀 STARTING COMPLETE ML TRAINING PIPELINE 🚀")
        pipeline_start_time = time.time()
        
        try:
            # Step 1: Load data
            if not self.load_preprocessed_data():
                raise Exception("Failed to load preprocessed data")
            
            # Step 2: Create data splits
            if not self.create_data_splits():
                raise Exception("Failed to create data splits")
            
            # Step 3: Train baseline model
            baseline_model = self.train_baseline_model()
            
            # Step 4: Hyperparameter tuning (optional)
            if hyperparameter_tuning:
                logger.info("Hyperparameter tuning enabled - this will take 1-2 hours")
                tuned_model = self.perform_hyperparameter_tuning(
                    search_method=search_method,
                    n_iter=n_iter,
                    cv_folds=cv_folds,
                    light_mode=light_mode
                )
                self.best_model = tuned_model
            else:
                logger.info("Using baseline model (hyperparameter tuning disabled)")
                self.best_model = baseline_model
            
            # Step 5: Cross-validation evaluation
            cv_results = self.perform_cross_validation(self.best_model, cv_folds=cv_folds)
            
            # Step 6: Comprehensive evaluation
            evaluation_results = self.evaluate_model_comprehensive(self.best_model)
            
            # Step 7: Save model and results
            if save_model:
                model_dir = self.save_model_and_results(self.best_model)
            
            # Final summary
            total_time = time.time() - pipeline_start_time
            logger.info("🎉 === TRAINING PIPELINE COMPLETED SUCCESSFULLY === 🎉")
            logger.info(f"Total training time: {total_time/3600:.2f} hours")
            logger.info(f"Final test accuracy: {evaluation_results['test']['accuracy']:.4f}")
            logger.info(f"Final test F1 (macro): {evaluation_results['test']['f1_macro']:.4f}")
            
            if 'top_3_accuracy' in evaluation_results['test']:
                logger.info(f"Top-3 accuracy: {evaluation_results['test']['top_3_accuracy']:.4f}")
            
            return {
                'success': True,
                'model': self.best_model,
                'training_time': total_time,
                'evaluation_results': evaluation_results,
                'model_directory': model_dir if save_model else None
            }
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                'success': False,
                'error': str(e),
                'training_time': time.time() - pipeline_start_time
            }

def main():
    """Main execution function"""
    # Initialize trainer
    trainer = DiseaseModelTrainer()
    
    # Run complete training pipeline
    results = trainer.run_complete_training_pipeline(
        hyperparameter_tuning=True,  # Enable for best performance
        search_method='randomized',  # Faster than grid search
        n_iter=50,  # Reduced for faster training, increase for better results
        cv_folds=5,  # Good balance of accuracy and speed
        save_model=True
    )
    
    if results['success']:
        print("\n" + "="*60)
        print("🎉 TRAINING COMPLETED SUCCESSFULLY! 🎉")
        print("="*60)
        print(f"Training time: {results['training_time']/3600:.2f} hours")
        print(f"Model saved and ready for deployment!")
        print("="*60)
    else:
        print("\n" + "="*60)
        print("❌ TRAINING FAILED!")
        print("="*60)
        print(f"Error: {results['error']}")
        print("="*60)

if __name__ == "__main__":
    main()