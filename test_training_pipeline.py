#!/usr/bin/env python3
"""
Quick test of the training pipeline to ensure everything works
before launching the full 2-3 hour training process
"""

import sys
import logging
from disease_model_trainer import DiseaseModelTrainer
from training_config import QUICK_CONFIG

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_data_loading():
    """Test data loading functionality"""
    logger.info("=== Testing Data Loading ===")
    trainer = DiseaseModelTrainer()
    
    if not trainer.load_preprocessed_data():
        logger.error("❌ Data loading failed!")
        return False
    
    logger.info("✅ Data loading successful")
    logger.info(f"Data shape: {trainer.X.shape}")
    logger.info(f"Number of classes: {len(trainer.disease_names)}")
    return True

def test_data_splits():
    """Test data splitting functionality"""
    logger.info("=== Testing Data Splits ===")
    trainer = DiseaseModelTrainer()
    
    if not trainer.load_preprocessed_data():
        return False
    
    if not trainer.create_data_splits():
        logger.error("❌ Data splitting failed!")
        return False
    
    logger.info("✅ Data splitting successful")
    return True

def test_baseline_model():
    """Test baseline model training"""
    logger.info("=== Testing Baseline Model ===")
    trainer = DiseaseModelTrainer()
    
    if not trainer.load_preprocessed_data():
        return False
    
    if not trainer.create_data_splits():
        return False
    
    try:
        baseline_model = trainer.train_baseline_model()
        logger.info("✅ Baseline model training successful")
        
        # Quick evaluation
        train_acc = baseline_model.score(trainer.X_train, trainer.y_train)
        val_acc = baseline_model.score(trainer.X_val, trainer.y_val)
        test_acc = baseline_model.score(trainer.X_test, trainer.y_test)
        
        logger.info(f"Quick evaluation:")
        logger.info(f"  Train accuracy: {train_acc:.4f}")
        logger.info(f"  Validation accuracy: {val_acc:.4f}")
        logger.info(f"  Test accuracy: {test_acc:.4f}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Baseline model training failed: {e}")
        return False

def test_quick_training():
    """Test quick training pipeline"""
    logger.info("=== Testing Quick Training Pipeline ===")
    trainer = DiseaseModelTrainer()
    
    # Configure for very quick training
    QUICK_CONFIG.n_iter = 5  # Very few iterations
    QUICK_CONFIG.tuning_cv_folds = 2  # Minimal CV
    QUICK_CONFIG.final_cv_folds = 3
    QUICK_CONFIG.xgb_base_params['n_estimators'] = 50  # Few trees
    
    try:
        results = trainer.run_complete_training_pipeline(
            hyperparameter_tuning=True,
            search_method='randomized',
            n_iter=5,
            cv_folds=3,
            save_model=False  # Don't save for test
        )
        
        if results['success']:
            logger.info("✅ Quick training pipeline successful")
            logger.info(f"Test accuracy: {results['evaluation_results']['test']['accuracy']:.4f}")
            return True
        else:
            logger.error(f"❌ Quick training pipeline failed: {results['error']}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Quick training pipeline failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def main():
    """Run all tests"""
    logger.info("🧪 STARTING TRAINING PIPELINE TESTS 🧪")
    
    tests = [
        ("Data Loading", test_data_loading),
        ("Data Splits", test_data_splits), 
        ("Baseline Model", test_baseline_model),
        ("Quick Training", test_quick_training)
    ]
    
    results = {}
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running: {test_name}")
        logger.info('='*50)
        
        try:
            results[test_name] = test_func()
        except Exception as e:
            logger.error(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    logger.info(f"\n{'='*50}")
    logger.info("🧪 TEST RESULTS SUMMARY")
    logger.info('='*50)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        logger.info(f"{test_name}: {status}")
        if not passed:
            all_passed = False
    
    logger.info('='*50)
    if all_passed:
        logger.info("🎉 ALL TESTS PASSED! Ready for full training pipeline! 🎉")
        return True
    else:
        logger.error("❌ Some tests failed. Please fix issues before full training.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)