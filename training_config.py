#!/usr/bin/env python3
"""
Training Configuration for Disease Prediction Model
Centralized configuration for easy customization of training parameters
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

@dataclass
class TrainingConfig:
    """Configuration class for disease model training"""
    
    # Data configuration
    data_dir: str = '/app'
    output_dir: str = '/app/models'
    test_size: float = 0.2
    val_size: float = 0.2
    random_state: int = 42
    
    # Model configuration
    model_type: str = 'xgboost'  # Currently only XGBoost supported
    
    # Hyperparameter tuning configuration
    enable_hyperparameter_tuning: bool = True
    search_method: str = 'randomized'  # 'randomized' or 'grid'
    n_iter: int = 100  # For randomized search
    tuning_cv_folds: int = 5
    tuning_scoring: str = 'accuracy'
    
    # Cross-validation configuration
    final_cv_folds: int = 10
    cv_scoring_metrics: List[str] = None
    
    # Training configuration
    enable_early_stopping: bool = True
    early_stopping_rounds: int = 50
    verbose_training: bool = True
    
    # Model saving configuration
    save_model: bool = True
    save_intermediate_results: bool = True
    model_name: str = 'disease_prediction_model'
    
    # Performance configuration
    n_jobs: int = -1  # Use all available cores
    
    # XGBoost specific parameters
    xgb_base_params: Dict = None
    xgb_param_grid: Dict = None
    
    def __post_init__(self):
        """Initialize default values that depend on other parameters"""
        if self.cv_scoring_metrics is None:
            self.cv_scoring_metrics = [
                'accuracy',
                'balanced_accuracy', 
                'precision_macro',
                'recall_macro',
                'f1_macro',
                'f1_weighted',
                'roc_auc_ovr'
            ]
        
        if self.xgb_base_params is None:
            self.xgb_base_params = {
                'objective': 'multi:softprob',
                'eval_metric': ['mlogloss', 'merror'],
                'learning_rate': 0.1,
                'max_depth': 6,
                'min_child_weight': 3,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'colsample_bylevel': 0.8,
                'reg_alpha': 0.1,
                'reg_lambda': 1.0,
                'gamma': 0.1,
                'n_estimators': 300,
                'random_state': self.random_state,
                'n_jobs': self.n_jobs,
                'verbosity': 1,
                'early_stopping_rounds': self.early_stopping_rounds if self.enable_early_stopping else None,
            }
        
        if self.xgb_param_grid is None:
            self.xgb_param_grid = {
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
    
    def get_quick_config(self) -> 'TrainingConfig':
        """Get configuration optimized for quick training (testing purposes)"""
        quick_config = TrainingConfig()
        quick_config.enable_hyperparameter_tuning = True
        quick_config.search_method = 'randomized'
        quick_config.n_iter = 20  # Reduced for speed
        quick_config.tuning_cv_folds = 3  # Reduced for speed
        quick_config.final_cv_folds = 5  # Reduced for speed
        quick_config.xgb_base_params['n_estimators'] = 100  # Reduced for speed
        quick_config.xgb_base_params['early_stopping_rounds'] = 20
        return quick_config
    
    def get_production_config(self) -> 'TrainingConfig':
        """Get configuration optimized for production quality model"""
        prod_config = TrainingConfig()
        prod_config.enable_hyperparameter_tuning = True
        prod_config.search_method = 'randomized'
        prod_config.n_iter = 150  # More thorough search
        prod_config.tuning_cv_folds = 5
        prod_config.final_cv_folds = 10
        prod_config.xgb_base_params['n_estimators'] = 500  # More trees
        prod_config.xgb_base_params['early_stopping_rounds'] = 50
        return prod_config
    
    def get_comprehensive_config(self) -> 'TrainingConfig':
        """Get configuration for most comprehensive training (2-3 hours)"""
        comp_config = TrainingConfig()
        comp_config.enable_hyperparameter_tuning = True
        comp_config.search_method = 'randomized'
        comp_config.n_iter = 200  # Very thorough search
        comp_config.tuning_cv_folds = 5
        comp_config.final_cv_folds = 10
        comp_config.xgb_base_params['n_estimators'] = 1000  # Many trees
        comp_config.xgb_base_params['early_stopping_rounds'] = 100
        return comp_config
    
    def log_config(self):
        """Log current configuration"""
        logger = logging.getLogger(__name__)
        logger.info("=== Training Configuration ===")
        logger.info(f"Hyperparameter tuning: {self.enable_hyperparameter_tuning}")
        if self.enable_hyperparameter_tuning:
            logger.info(f"  Search method: {self.search_method}")
            logger.info(f"  Iterations: {self.n_iter}")
            logger.info(f"  CV folds: {self.tuning_cv_folds}")
        logger.info(f"Final CV folds: {self.final_cv_folds}")
        logger.info(f"XGBoost n_estimators: {self.xgb_base_params['n_estimators']}")
        logger.info(f"Early stopping: {self.enable_early_stopping}")
        logger.info("=" * 30)

# Predefined configurations
QUICK_CONFIG = TrainingConfig().get_quick_config()
PRODUCTION_CONFIG = TrainingConfig().get_production_config() 
COMPREHENSIVE_CONFIG = TrainingConfig().get_comprehensive_config()

# Default configuration
DEFAULT_CONFIG = PRODUCTION_CONFIG