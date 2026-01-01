"""
Quick script to check previous training results and start new 40-epoch training
"""

import os
import glob
from pathlib import Path

def find_previous_training():
    """Find previous 40-epoch training results"""
    
    print("=" * 80)
    print("CHECKING FOR PREVIOUS 40-EPOCH TRAINING")
    print("=" * 80)
    
    # Look for training directories
    runs_dir = r"c:\Users\PC\Desktop\yolo\runs\detect"
    
    if not os.path.exists(runs_dir):
        print(f"\n⚠ No runs directory found at: {runs_dir}")
        print("  This suggests no previous training has been completed.")
        return None
    
    # List all training directories
    train_dirs = glob.glob(os.path.join(runs_dir, "train*"))
    
    if not train_dirs:
        print(f"\n⚠ No training directories found in: {runs_dir}")
        print("  Only validation results exist.")
        return None
    
    print(f"\n✓ Found {len(train_dirs)} training run(s):\n")
    
    for train_dir in train_dirs:
        dir_name = os.path.basename(train_dir)
        print(f"  📁 {dir_name}")
        
        # Check for weights
        weights_dir = os.path.join(train_dir, "weights")
        if os.path.exists(weights_dir):
            best_pt = os.path.join(weights_dir, "best.pt")
            last_pt = os.path.join(weights_dir, "last.pt")
            
            if os.path.exists(best_pt):
                size_mb = os.path.getsize(best_pt) / (1024 * 1024)
                print(f"     ✓ best.pt ({size_mb:.1f} MB)")
            if os.path.exists(last_pt):
                size_mb = os.path.getsize(last_pt) / (1024 * 1024)
                print(f"     ✓ last.pt ({size_mb:.1f} MB)")
        
        # Check for results
        results_csv = os.path.join(train_dir, "results.csv")
        if os.path.exists(results_csv):
            print(f"     ✓ results.csv exists")
            
            # Try to read and display metrics
            try:
                with open(results_csv, 'r') as f:
                    lines = f.readlines()
                    if len(lines) > 1:
                        epochs = len(lines) - 1  # Subtract header
                        print(f"     ✓ Trained for {epochs} epochs")
            except:
                pass
        
        print()
    
    return train_dirs


def start_new_training():
    """Start the new 40-epoch training"""
    
    print("=" * 80)
    print("STARTING NEW 40-EPOCH TRAINING")
    print("=" * 80)
    
    print("\n🚀 This will train a YOLOv8n model with different parameters:")
    print("  - Different batch size (8 instead of 16)")
    print("  - Lower learning rate (0.005)")
    print("  - More aggressive augmentation")
    print("  - Different random seed")
    
    print("\n⏱ Estimated training time: 1-3 hours (depending on CPU)")
    print("💾 Model will be saved to: runs/detect/train_40ep_v2/")
    
    response = input("\n▶ Press Enter to start training (or Ctrl+C to cancel): ")
    
    print("\n" + "=" * 80)
    print("STARTING TRAINING...")
    print("=" * 80 + "\n")
    
    # Import and run training
    try:
        from train_40_epochs_v2 import train_40_epochs_variant
        results = train_40_epochs_variant()
        return results
    except ImportError as e:
        print(f"❌ Error: {e}")
        print("\nMake sure train_40_epochs_v2.py is in the same directory.")
        return None
    except Exception as e:
        print(f"❌ Training error: {e}")
        return None


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print("YOLO TRAINING - 40 EPOCH COMPARISON")
    print("=" * 80 + "\n")
    
    # Step 1: Check previous training
    previous_training = find_previous_training()
    
    if not previous_training:
        print("\n📝 NOTE: No previous training found.")
        print("   This will be your first 40-epoch training.")
    
    # Step 2: Start new training
    print("\n")
    try:
        start_new_training()
    except KeyboardInterrupt:
        print("\n\n❌ Training cancelled by user.")
