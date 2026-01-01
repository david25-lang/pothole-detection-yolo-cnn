"""
Train a different 40-epoch model with different hyperparameters
This uses different settings compared to the previous 40-epoch training
"""

from ultralytics import YOLO
import yaml

def train_40_epochs_variant():
    """
    Train YOLO model for 40 epochs with different hyperparameters
    Variation from previous training:
    - Different learning rate schedule
    - More aggressive augmentation
    - Different batch size
    - Different optimizer settings
    """
    
    print("=" * 80)
    print("TRAINING 40 EPOCH MODEL - VARIANT 2")
    print("=" * 80)
    
    print("\n📋 TRAINING CONFIGURATION:")
    print("  Model: YOLOv8n (nano)")
    print("  Epochs: 40")
    print("  Image Size: 640x640")
    print("  Batch Size: 8 (different from before)")
    print("  Learning Rate: 0.005 (lower than default)")
    print("  Augmentation: More aggressive")
    print("  Optimizer: SGD")
    
    # Different hyperparameters than previous training
    config = {
        'task': 'detect',
        'mode': 'train',
        'model': 'yolov8n.pt',  # Using nano model
        'data': r'c:\Users\PC\Desktop\yolo\pothole_dataset_yolo\data.yaml',
        'epochs': 40,
        'patience': 20,  # More patience
        'batch': 8,  # Smaller batch size
        'imgsz': 640,
        'save': True,
        'save_period': 10,
        'cache': False,
        'device': 'cpu',
        'workers': 4,
        'project': 'runs/detect',
        'name': 'train_40ep_v2',
        'exist_ok': True,
        'pretrained': True,
        'optimizer': 'SGD',  # Different optimizer
        'verbose': True,
        'seed': 42,  # Different seed
        'deterministic': True,
        'single_cls': False,
        'rect': False,
        'cos_lr': True,  # Cosine learning rate schedule
        'close_mosaic': 5,
        'resume': False,
        'amp': True,
        'fraction': 1.0,
        'profile': False,
        'overlap_mask': True,
        'mask_ratio': 4,
        'dropout': 0.1,  # Added dropout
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
        # Different hyperparameters
        'lr0': 0.005,  # Lower initial learning rate
        'lrf': 0.001,  # Lower final learning rate
        'momentum': 0.95,  # Higher momentum
        'weight_decay': 0.001,  # Higher weight decay
        'warmup_epochs': 5.0,  # More warmup
        'warmup_momentum': 0.5,
        'warmup_bias_lr': 0.05,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        'pose': 12.0,
        'kobj': 1.0,
        'label_smoothing': 0.05,  # Added label smoothing
        'nbs': 64,
        # More aggressive augmentation
        'hsv_h': 0.02,  # More hue variation
        'hsv_s': 0.8,  # More saturation variation
        'hsv_v': 0.5,  # More brightness variation
        'degrees': 15.0,  # More rotation
        'translate': 0.2,  # More translation
        'scale': 0.7,  # More scaling
        'shear': 2.0,  # Added shear
        'perspective': 0.0005,  # Added perspective
        'flipud': 0.2,  # Added vertical flip
        'fliplr': 0.5,
        'mosaic': 1.0,
        'mixup': 0.1,  # Added mixup
        'copy_paste': 0.05,  # Added copy-paste augmentation
    }
    
    # Save config for reference
    config_path = r"c:\Users\PC\Desktop\yolo\train_40ep_v2_config.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\n✓ Configuration saved to: {config_path}")
    
    print("\n🚀 Starting training...")
    print("=" * 80)
    
    try:
        # Initialize model
        model = YOLO('yolov8n.pt')
        
        # Train with custom configuration
        results = model.train(
            data=config['data'],
            epochs=config['epochs'],
            imgsz=config['imgsz'],
            batch=config['batch'],
            patience=config['patience'],
            save=config['save'],
            save_period=config['save_period'],
            cache=config['cache'],
            device=config['device'],
            workers=config['workers'],
            project=config['project'],
            name=config['name'],
            exist_ok=config['exist_ok'],
            pretrained=config['pretrained'],
            optimizer=config['optimizer'],
            verbose=config['verbose'],
            seed=config['seed'],
            deterministic=config['deterministic'],
            single_cls=config['single_cls'],
            rect=config['rect'],
            cos_lr=config['cos_lr'],
            close_mosaic=config['close_mosaic'],
            resume=config['resume'],
            amp=config['amp'],
            fraction=config['fraction'],
            profile=config['profile'],
            dropout=config['dropout'],
            val=config['val'],
            plots=config['plots'],
            # Hyperparameters
            lr0=config['lr0'],
            lrf=config['lrf'],
            momentum=config['momentum'],
            weight_decay=config['weight_decay'],
            warmup_epochs=config['warmup_epochs'],
            warmup_momentum=config['warmup_momentum'],
            warmup_bias_lr=config['warmup_bias_lr'],
            box=config['box'],
            cls=config['cls'],
            dfl=config['dfl'],
            label_smoothing=config['label_smoothing'],
            hsv_h=config['hsv_h'],
            hsv_s=config['hsv_s'],
            hsv_v=config['hsv_v'],
            degrees=config['degrees'],
            translate=config['translate'],
            scale=config['scale'],
            shear=config['shear'],
            perspective=config['perspective'],
            flipud=config['flipud'],
            fliplr=config['fliplr'],
            mosaic=config['mosaic'],
            mixup=config['mixup'],
            copy_paste=config['copy_paste']
        )
        
        print("\n" + "=" * 80)
        print("✅ TRAINING COMPLETED!")
        print("=" * 80)
        
        # Print results summary
        print("\n📊 TRAINING SUMMARY:")
        print(f"  Best Model: runs/detect/train_40ep_v2/weights/best.pt")
        print(f"  Last Model: runs/detect/train_40ep_v2/weights/last.pt")
        
        # Try to get metrics if available
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print(f"\n📈 FINAL METRICS:")
            if 'metrics/mAP50(B)' in metrics:
                print(f"  mAP50: {metrics['metrics/mAP50(B)']:.2f}%")
            if 'metrics/precision(B)' in metrics:
                print(f"  Precision: {metrics['metrics/precision(B)']:.2f}%")
            if 'metrics/recall(B)' in metrics:
                print(f"  Recall: {metrics['metrics/recall(B)']:.2f}%")
        
        print("\n🔍 To validate the model, run:")
        print('  python validate_model.py --model "runs/detect/train_40ep_v2/weights/best.pt"')
        
        print("\n📸 To test on images, run:")
        print('  python test_on_images.py --model "runs/detect/train_40ep_v2/weights/best.pt"')
        
        return results
        
    except Exception as e:
        print(f"\n❌ Training failed with error: {str(e)}")
        print("\nPossible solutions:")
        print("  1. Make sure ultralytics is installed: pip install ultralytics")
        print("  2. Check that data.yaml path is correct")
        print("  3. Ensure you have enough disk space")
        print("  4. Try reducing batch size if out of memory")
        return None


def compare_with_previous_training():
    """Display comparison between training runs"""
    
    print("\n" + "=" * 80)
    print("COMPARISON WITH PREVIOUS 40-EPOCH TRAINING")
    print("=" * 80)
    
    print("\n📊 DIFFERENCES IN THIS TRAINING:")
    print("\nVersion 1 (Previous):")
    print("  - Batch Size: 16")
    print("  - Learning Rate: 0.01 (default)")
    print("  - Optimizer: Auto")
    print("  - Augmentation: Standard")
    print("  - Dropout: 0.0")
    print("  - Seed: 0")
    
    print("\nVersion 2 (Current):")
    print("  - Batch Size: 8 (smaller, more updates)")
    print("  - Learning Rate: 0.005 (lower, more stable)")
    print("  - Optimizer: SGD (explicit)")
    print("  - Augmentation: More aggressive")
    print("  - Dropout: 0.1 (regularization)")
    print("  - Seed: 42 (different random state)")
    print("  - Cosine LR: Enabled")
    print("  - Mixup: 0.1")
    print("  - Copy-Paste: 0.05")
    print("  - Label Smoothing: 0.05")
    
    print("\n💡 EXPECTED DIFFERENCES:")
    print("  ✓ May generalize better due to more augmentation")
    print("  ✓ Training may be more stable with lower LR")
    print("  ✓ Different results due to different seed")
    print("  ⚠ May train slightly slower due to smaller batch")
    
    print("=" * 80)


if __name__ == "__main__":
    print("\n🤖 YOLOv8 Pothole Detection - 40 Epoch Training (Variant 2)\n")
    
    # Show comparison first
    compare_with_previous_training()
    
    # Ask for confirmation
    print("\n" + "=" * 80)
    response = input("\n🚀 Start training? This will take some time. (y/n): ").strip().lower()
    
    if response == 'y':
        results = train_40_epochs_variant()
        if results:
            print("\n✅ All done! Check the results in runs/detect/train_40ep_v2/")
    else:
        print("\n❌ Training cancelled.")
        print("\nTo train later, run: python train_40_epochs_v2.py")
