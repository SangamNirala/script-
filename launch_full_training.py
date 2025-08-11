#!/usr/bin/env python3
"""
Launch Full Production Training Pipeline
2-3 Hour comprehensive training process for disease prediction model
"""

import logging
import time
from disease_model_trainer import DiseaseModelTrainer
from training_config import COMPREHENSIVE_CONFIG

# Configure logging for production training
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/production_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Launch comprehensive production training"""
    logger.info("🚀 LAUNCHING COMPREHENSIVE PRODUCTION TRAINING 🚀")
    logger.info("Estimated time: 2-3 hours")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Initialize trainer
    trainer = DiseaseModelTrainer()
    
    # Configure for comprehensive training
    config = COMPREHENSIVE_CONFIG
    config.log_config()
    
    # Run complete training pipeline with comprehensive settings
    results = trainer.run_complete_training_pipeline(
        hyperparameter_tuning=True,
        search_method='randomized',
        n_iter=200,  # Comprehensive search
        cv_folds=10,  # Robust cross-validation
        save_model=True
    )
    
    total_time = time.time() - start_time
    
    if results['success']:
        logger.info("\n" + "="*60)
        logger.info("🎉 COMPREHENSIVE TRAINING COMPLETED SUCCESSFULLY! 🎉")
        logger.info("="*60)
        logger.info(f"Total training time: {total_time/3600:.2f} hours")
        logger.info(f"Final test accuracy: {results['evaluation_results']['test']['accuracy']:.4f}")
        logger.info(f"Final test F1 (macro): {results['evaluation_results']['test']['f1_macro']:.4f}")
        
        if 'top_3_accuracy' in results['evaluation_results']['test']:
            logger.info(f"Top-3 accuracy: {results['evaluation_results']['test']['top_3_accuracy']:.4f}")
            
        if 'top_5_accuracy' in results['evaluation_results']['test']:
            logger.info(f"Top-5 accuracy: {results['evaluation_results']['test']['top_5_accuracy']:.4f}")
        
        logger.info(f"Model directory: {results['model_directory']}")
        logger.info("=" * 60)
        logger.info("🎯 DISEASE PREDICTION MODEL READY FOR DEPLOYMENT! 🎯")
        logger.info("=" * 60)
        
        # Save final status
        with open('/app/training_status.txt', 'w') as f:
            f.write("TRAINING_COMPLETED_SUCCESSFULLY\n")
            f.write(f"TRAINING_TIME: {total_time/3600:.2f} hours\n")
            f.write(f"TEST_ACCURACY: {results['evaluation_results']['test']['accuracy']:.4f}\n")
            f.write(f"MODEL_DIRECTORY: {results['model_directory']}\n")
        
        return True
        
    else:
        logger.error("\n" + "="*60)
        logger.error("❌ COMPREHENSIVE TRAINING FAILED!")
        logger.error("="*60)
        logger.error(f"Error: {results['error']}")
        logger.error(f"Training time before failure: {total_time/3600:.2f} hours")
        logger.error("="*60)
        
        # Save error status
        with open('/app/training_status.txt', 'w') as f:
            f.write("TRAINING_FAILED\n")
            f.write(f"ERROR: {results['error']}\n")
            f.write(f"TIME_BEFORE_FAILURE: {total_time/3600:.2f} hours\n")
        
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)