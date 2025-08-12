#!/usr/bin/env python3
"""
Launch Light Production Training Pipeline
Optimized 1-2 hour training process with balanced performance and resource usage
"""

import logging
import time
from disease_model_trainer import DiseaseModelTrainer

# Configure logging for light training
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/light_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Launch light production training optimized for current environment"""
    logger.info("🚀 LAUNCHING LIGHT PRODUCTION TRAINING 🚀")
    logger.info("Optimized for: 1-2 hours completion time")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    # Initialize trainer
    trainer = DiseaseModelTrainer()
    
    # Log optimized configuration
    logger.info("Light Training Configuration:")
    logger.info("  - Hyperparameter iterations: 50 (vs 200)")
    logger.info("  - Cross-validation folds: 5 (vs 10)")
    logger.info("  - Max n_estimators: 300 (vs 1000)")
    logger.info("  - Reduced search space for efficiency")
    logger.info("  - Expected total fits: 250 (50 × 5)")
    logger.info("=" * 60)
    
    # Run training pipeline with optimized settings
    results = trainer.run_complete_training_pipeline(
        hyperparameter_tuning=True,
        search_method='randomized',
        n_iter=50,        # Reduced from 200
        cv_folds=5,       # Reduced from 10
        save_model=True
    )
    
    total_time = time.time() - start_time
    
    if results['success']:
        logger.info("\n" + "="*60)
        logger.info("🎉 LIGHT TRAINING COMPLETED SUCCESSFULLY! 🎉")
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
        logger.info("🎯 DISEASE PREDICTION MODEL READY FOR WEB APP! 🎯")
        logger.info("=" * 60)
        
        # Save final status
        with open('/app/training_status.txt', 'w') as f:
            f.write("LIGHT_TRAINING_COMPLETED_SUCCESSFULLY\n")
            f.write(f"TRAINING_TIME: {total_time/3600:.2f} hours\n")
            f.write(f"TEST_ACCURACY: {results['evaluation_results']['test']['accuracy']:.4f}\n")
            f.write(f"F1_MACRO: {results['evaluation_results']['test']['f1_macro']:.4f}\n")
            f.write(f"MODEL_DIRECTORY: {results['model_directory']}\n")
            f.write(f"HYPERPARAMETER_ITERATIONS: 50\n")
            f.write(f"CV_FOLDS: 5\n")
        
        return True
        
    else:
        logger.error("\n" + "="*60)
        logger.error("❌ LIGHT TRAINING FAILED!")
        logger.error("="*60)
        logger.error(f"Error: {results['error']}")
        logger.error(f"Training time before failure: {total_time/3600:.2f} hours")
        logger.error("="*60)
        
        # Save error status
        with open('/app/training_status.txt', 'w') as f:
            f.write("LIGHT_TRAINING_FAILED\n")
            f.write(f"ERROR: {results['error']}\n")
            f.write(f"TIME_BEFORE_FAILURE: {total_time/3600:.2f} hours\n")
        
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)