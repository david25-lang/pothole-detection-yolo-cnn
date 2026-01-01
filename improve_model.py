"""
Script to improve pothole detection performance
Provides training strategies and configuration for better results
"""

from ultralytics import YOLO
import yaml

def create_improved_training_config():
    """Create an improved training configuration"""
    
    print("=" * 70)
    print("IMPROVING POTHOLE DETECTION MODEL")
    print("=" * 70)
    
    print("\n📊 CURRENT MODEL PERFORMANCE:")
    print("  Overall mAP50: 79.55%")
    print("  - Open Manhole: 92.64% ✓")
    print("  - Cracks: 81.20% ✓")
    print("  - Pothole: 64.81% ⚠️  (needs improvement)")
    
    print("\n💡 IMPROVEMENT STRATEGIES:")
    print("\n1. TRAIN FOR MORE EPOCHS")
    print("   Current: 40 epochs")
    print("   Recommended: 100-150 epochs")
    print("   Command:")
    print('   yolo train model=yolov8n.pt data="pothole_dataset_yolo/data.yaml" epochs=150 imgsz=640 batch=16 patience=50')
    
    print("\n2. USE LARGER MODEL")
    print("   Current: YOLOv8n (nano - fastest, least accurate)")
    print("   Better options:")
    print("   - YOLOv8s (small): More accurate, still fast")
    print("   - YOLOv8m (medium): Much better accuracy")
    print("   - YOLOv8l (large): Best accuracy")
    print("   Command for medium model:")
    print('   yolo train model=yolov8m.pt data="pothole_dataset_yolo/data.yaml" epochs=100 imgsz=640 batch=8')
    
    print("\n3. INCREASE IMAGE SIZE")
    print("   Current: 416x416")
    print("   Recommended: 640x640 or 800x800")
    print("   Larger images = better detection of small objects")
    print("   Command:")
    print('   yolo train model=yolov8n.pt data="pothole_dataset_yolo/data.yaml" epochs=100 imgsz=640')
    
    print("\n4. ADVANCED AUGMENTATION")
    print("   Add more data augmentation for better generalization")
    print("   Command:")
    print('   yolo train model=yolov8n.pt data="pothole_dataset_yolo/data.yaml" epochs=100 \\')
    print('         hsv_h=0.015 hsv_s=0.7 hsv_v=0.4 degrees=10 translate=0.2 scale=0.5 \\')
    print('         flipud=0.5 fliplr=0.5 mosaic=1.0')
    
    print("\n5. CLASS WEIGHTS (for imbalanced classes)")
    print("   Focus more on underperforming classes")
    print("   This requires custom configuration")
    
    print("\n6. ENSEMBLE MODELS")
    print("   Combine multiple models for better accuracy")
    
    print("\n" + "=" * 70)
    print("RECOMMENDED TRAINING COMMAND FOR BEST RESULTS")
    print("=" * 70)
    
    print("\n🚀 Option 1: Balanced (Good accuracy, reasonable speed)")
    cmd1 = 'yolo train model=yolov8s.pt data="c:\\Users\\PC\\Desktop\\yolo\\pothole_dataset_yolo\\data.yaml" epochs=150 imgsz=640 batch=16 patience=50 save=True'
    print(f"\n{cmd1}")
    
    print("\n🚀 Option 2: Best accuracy (Slower but more accurate)")
    cmd2 = 'yolo train model=yolov8m.pt data="c:\\Users\\PC\\Desktop\\yolo\\pothole_dataset_yolo\\data.yaml" epochs=150 imgsz=800 batch=8 patience=50 save=True'
    print(f"\n{cmd2}")
    
    print("\n🚀 Option 3: Quick improvement (Just more epochs with current model)")
    cmd3 = 'yolo train model="C:\\Users\\PC\\runs\\detect\\train2\\weights\\best.pt" data="c:\\Users\\PC\\Desktop\\yolo\\pothole_dataset_yolo\\data.yaml" epochs=100 imgsz=416 batch=16 resume=True'
    print(f"\n{cmd3}")
    
    print("\n" + "=" * 70)
    
    return cmd1, cmd2, cmd3


def analyze_training_results():
    """Analyze what can be improved based on current results"""
    
    print("\n" + "=" * 70)
    print("TRAINING ANALYSIS & RECOMMENDATIONS")
    print("=" * 70)
    
    print("\n📈 OBSERVATIONS FROM YOUR TRAINING:")
    print("  1. Best mAP50 was at epoch 29 (79.56%)")
    print("     Current epoch 40: 78.40%")
    print("     → Model may have started overfitting slightly")
    print("     → Early stopping worked well")
    
    print("\n  2. Pothole detection is weakest (64.81%)")
    print("     Possible reasons:")
    print("     - Fewer pothole examples in training data")
    print("     - Potholes vary more in appearance")
    print("     - Need more diverse pothole images")
    
    print("\n  3. Loss values are still decreasing")
    print("     → Model could benefit from more training")
    
    print("\n💡 ACTIONABLE IMPROVEMENTS:")
    print("\n  🎯 IMMEDIATE IMPROVEMENTS (No retraining needed):")
    print("     1. Adjust confidence threshold")
    print("        - Lower to 0.20 for pothole detection")
    print("        - Test different thresholds per class")
    print("\n     2. Use test-time augmentation")
    print("        - Helps improve detection on difficult images")
    
    print("\n  🎯 SHORT-TERM IMPROVEMENTS (Resume training):")
    print("     1. Continue training for 60 more epochs")
    print("        - Resume from current best weights")
    print("        - Use lower learning rate")
    
    print("\n  🎯 LONG-TERM IMPROVEMENTS (Full retraining):")
    print("     1. Use YOLOv8s or YOLOv8m model")
    print("     2. Train for 150 epochs")
    print("     3. Increase image size to 640 or 800")
    print("     4. Add more pothole training images if possible")
    
    print("\n" + "=" * 70)


def create_advanced_config_file():
    """Create custom YAML config with optimized settings"""
    
    config = {
        'task': 'detect',
        'mode': 'train',
        'model': 'yolov8s.pt',
        'data': 'c:\\Users\\PC\\Desktop\\yolo\\pothole_dataset_yolo\\data.yaml',
        'epochs': 150,
        'patience': 50,
        'batch': 16,
        'imgsz': 640,
        'save': True,
        'save_period': 10,
        'cache': False,
        'device': 'cpu',
        'workers': 8,
        'project': 'runs/detect',
        'name': 'pothole_improved',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'auto',
        'verbose': True,
        'seed': 0,
        'deterministic': True,
        'single_cls': False,
        'rect': False,
        'cos_lr': False,
        'close_mosaic': 10,
        'resume': False,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.0,
        'val': True,
        'split': 'val',
        'save_json': False,
        'save_hybrid': False,
        'conf': None,
        'iou': 0.7,
        'max_det': 300,
        'half': False,
        'dnn': False,
        'plots': True,
        # Hyperparameters
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'pose': 12.0,
        'kobj': 1.0,
        'label_smoothing': 0.0,
        'nbs': 64,
        'hsv_h': 0.015,
        'hsv_s': 0.7,
        'hsv_v': 0.4,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'shear': 0.0,
        'perspective': 0.0,
        'flipud': 0.0,
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
    }
    
    config_path = r"c:\Users\PC\Desktop\yolo\improved_training_config.yaml"
    
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\n✓ Advanced config file created: {config_path}")
    print(f"\nTo train with this config:")
    print(f'  yolo train cfg="{config_path}"')
    
    return config_path


def main():
    """Main function"""
    
    # Show improvement strategies
    cmd1, cmd2, cmd3 = create_improved_training_config()
    
    # Analyze current results
    analyze_training_results()
    
    # Ask user what they want to do
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\n1. Copy one of the training commands above and run it")
    print("2. Or create an advanced config file for fine-tuning")
    print("3. Monitor training with: tensorboard --logdir runs/detect")
    
    choice = input("\nCreate advanced config file? (y/n): ").strip().lower()
    
    if choice == 'y':
        create_advanced_config_file()
    
    print("\n✅ Done! Use the commands above to improve your model.")


if __name__ == "__main__":
    main()
