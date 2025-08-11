#!/usr/bin/env python3
"""
Training Progress Monitor
Real-time monitoring of the 2-3 hour training process
"""

import os
import time
import subprocess
from datetime import datetime, timedelta

def get_training_status():
    """Check if training is still running"""
    try:
        result = subprocess.run(
            ['pgrep', '-f', 'launch_full_training.py'],
            capture_output=True,
            text=True
        )
        return len(result.stdout.strip()) > 0
    except:
        return False

def get_log_tail(log_file, n_lines=20):
    """Get last n lines from log file"""
    try:
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                lines = f.readlines()
                return ''.join(lines[-n_lines:])
        return "Log file not found"
    except Exception as e:
        return f"Error reading log: {e}"

def get_training_progress():
    """Extract training progress from logs"""
    log_content = get_log_tail('/app/production_training.log', 50)
    
    progress_info = {
        'phase': 'Unknown',
        'current_step': 'Unknown',
        'accuracy': 'Unknown',
        'elapsed_time': 'Unknown'
    }
    
    lines = log_content.split('\n')
    
    for line in reversed(lines):
        if 'Starting Randomized Hyperparameter Search' in line:
            progress_info['phase'] = 'Hyperparameter Tuning'
        elif 'Performing' in line and 'Cross-Validation' in line:
            progress_info['phase'] = 'Cross-Validation'
        elif 'Comprehensive Model Evaluation' in line:
            progress_info['phase'] = 'Model Evaluation'
        elif 'Saving Model and Results' in line:
            progress_info['phase'] = 'Saving Model'
        elif 'Training Baseline Model' in line:
            progress_info['phase'] = 'Baseline Training'
        elif 'accuracy:' in line.lower():
            # Extract accuracy
            parts = line.split(':')
            if len(parts) > 1:
                try:
                    acc_str = parts[-1].strip()
                    if acc_str.replace('.', '').isdigit():
                        progress_info['accuracy'] = acc_str
                except:
                    pass
    
    return progress_info

def format_time_elapsed(start_time):
    """Format elapsed time since start"""
    if os.path.exists('/app/production_training.log'):
        elapsed = time.time() - os.path.getctime('/app/production_training.log')
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return "00:00:00"

def main():
    """Main monitoring loop"""
    print("🔍 Disease Prediction Model Training Monitor")
    print("=" * 60)
    
    if not get_training_status():
        print("❌ No training process found!")
        if os.path.exists('/app/training_status.txt'):
            with open('/app/training_status.txt', 'r') as f:
                print("Final Status:")
                print(f.read())
        return
    
    print("✅ Training process is running!")
    print("📊 Real-time progress monitoring...")
    print("=" * 60)
    
    while get_training_status():
        # Clear screen (works in most terminals)
        os.system('clear' if os.name == 'posix' else 'cls')
        
        print("🔍 Disease Prediction Model Training Monitor")
        print("=" * 60)
        
        # Get progress info
        progress = get_training_progress()
        elapsed = format_time_elapsed(time.time())
        
        print(f"📊 Current Phase: {progress['phase']}")
        print(f"⏱️  Elapsed Time: {elapsed}")
        print(f"🎯 Latest Accuracy: {progress['accuracy']}")
        print(f"📈 Status: Training in progress...")
        
        print("\n" + "=" * 60)
        print("📋 Recent Log Output:")
        print("-" * 60)
        
        # Show recent log output
        recent_logs = get_log_tail('/app/production_training.log', 10)
        print(recent_logs)
        
        print("=" * 60)
        print("⏳ Refreshing in 30 seconds... (Ctrl+C to exit)")
        
        try:
            time.sleep(30)
        except KeyboardInterrupt:
            print("\n👋 Monitoring stopped by user")
            break
    
    # Training completed
    print("\n🎉 Training process has completed!")
    
    if os.path.exists('/app/training_status.txt'):
        print("\n📋 Final Status:")
        print("=" * 40)
        with open('/app/training_status.txt', 'r') as f:
            print(f.read())
    
    print("=" * 60)

if __name__ == "__main__":
    main()