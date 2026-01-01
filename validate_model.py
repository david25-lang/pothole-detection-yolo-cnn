from ultralytics import YOLO
import os
from pathlib import Path
import pandas as pd
import cv2

def validate_and_test_model():
    """Comprehensive validation and testing of the trained YOLO model"""
    
    print("=" * 70)
    print("YOLO MODEL VALIDATION & TESTING - POTHOLE DETECTION")
    print("=" * 70)
    
    # Paths
    model_path = r"C:\Users\PC\runs\detect\train2\weights\best.pt"
    data_yaml = r"c:\Users\PC\Desktop\yolo\pothole_dataset_yolo\data.yaml"
    test_images_dir = r"c:\Users\PC\Desktop\yolo\pothole_dataset_yolo\val\images"
    results_dir = r"C:\Users\PC\runs\detect\train2"
    
    print(f"\n📁 Model location: {model_path}")
    print(f"📁 Dataset config: {data_yaml}")
    print(f"📁 Training results: {results_dir}")
    
    # ============================================================
    # 1. LOAD TRAINING HISTORY
    # ============================================================
    print("\n" + "=" * 70)
    print("1. TRAINING HISTORY ANALYSIS")
    print("=" * 70)
    
    results_csv = os.path.join(results_dir, "results.csv")
    if os.path.exists(results_csv):
        df = pd.read_csv(results_csv)
        df.columns = df.columns.str.strip()
        
        print(f"\n✓ Training completed: {len(df)} epochs")
        print(f"\n📊 FINAL EPOCH METRICS (Epoch {len(df)}):")
        
        last_epoch = df.iloc[-1]
        
        # Box metrics
        if 'metrics/precision(B)' in df.columns:
            print(f"  Precision : {last_epoch['metrics/precision(B)']:.4f}")
        if 'metrics/recall(B)' in df.columns:
            print(f"  Recall    : {last_epoch['metrics/recall(B)']:.4f}")
        if 'metrics/mAP50(B)' in df.columns:
            print(f"  mAP50     : {last_epoch['metrics/mAP50(B)']:.4f}")
        if 'metrics/mAP50-95(B)' in df.columns:
            print(f"  mAP50-95  : {last_epoch['metrics/mAP50-95(B)']:.4f}")
        
        # Loss metrics
        print(f"\n📉 LOSS VALUES:")
        if 'train/box_loss' in df.columns:
            print(f"  Box Loss  : {last_epoch['train/box_loss']:.4f}")
        if 'train/cls_loss' in df.columns:
            print(f"  Class Loss: {last_epoch['train/cls_loss']:.4f}")
        if 'train/dfl_loss' in df.columns:
            print(f"  DFL Loss  : {last_epoch['train/dfl_loss']:.4f}")
        
        # Best metrics
        print(f"\n🏆 BEST PERFORMANCE:")
        if 'metrics/mAP50(B)' in df.columns:
            best_map50 = df['metrics/mAP50(B)'].max()
            best_epoch = df['metrics/mAP50(B)'].idxmax() + 1
            print(f"  Best mAP50: {best_map50:.4f} (Epoch {best_epoch})")
        
        print(f"\n📈 Training artifacts saved at:")
        print(f"  - Confusion Matrix: {results_dir}\\confusion_matrix.png")
        print(f"  - P-R Curve: {results_dir}\\BoxPR_curve.png")
        print(f"  - Results Plot: {results_dir}\\results.png")
    else:
        print("⚠ Training history not found")
    
    # ============================================================
    # 2. LOAD AND VALIDATE MODEL
    # ============================================================
    print("\n" + "=" * 70)
    print("2. MODEL VALIDATION ON VALIDATION SET")
    print("=" * 70)
    
    print(f"\n⏳ Loading model from: {model_path}")
    model = YOLO(model_path)
    
    print(f"✓ Model loaded successfully")
    print(f"  Model type: {model.task}")
    print(f"  Classes: {model.names}")
    
    print(f"\n⏳ Running validation on validation set...")
    metrics = model.val(
        data=data_yaml,
        imgsz=416,
        batch=16,
        conf=0.001,  # Low confidence to see all predictions
        iou=0.5,
        verbose=False
    )
    
    print("\n📊 VALIDATION METRICS:")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    
    # Per-class metrics
    print("\n📊 PER-CLASS PERFORMANCE:")
    class_names = ['pothole', 'cracks', 'open_manhole']
    
    if hasattr(metrics.box, 'ap50') and len(metrics.box.ap50) > 0:
        for i, name in enumerate(class_names):
            if i < len(metrics.box.ap50):
                print(f"  {name:15s}: AP50 = {metrics.box.ap50[i]:.4f}")
    
    if hasattr(metrics.box, 'mp') and hasattr(metrics.box, 'mr'):
        print(f"\n  Overall Precision: {metrics.box.mp:.4f}")
        print(f"  Overall Recall   : {metrics.box.mr:.4f}")
    
    # ============================================================
    # 3. PREDICTION ON SAMPLE IMAGES
    # ============================================================
    print("\n" + "=" * 70)
    print("3. TESTING ON SAMPLE VALIDATION IMAGES")
    print("=" * 70)
    
    # Get sample images
    test_images = list(Path(test_images_dir).glob("*.jpg"))[:15]  # Test on 15 images
    
    if not test_images:
        print("✗ No test images found")
    else:
        print(f"\n🔍 Running predictions on {len(test_images)} sample images...")
        
        # Run predictions
        results = model.predict(
            source=test_images,
            imgsz=416,
            conf=0.25,  # Confidence threshold
            iou=0.45,   # NMS IoU threshold
            save=True,  # Save results
            project=r"c:\Users\PC\Desktop\yolo\runs\detect",
            name="validation_test",
            exist_ok=True,
            verbose=False
        )
        
        print(f"✓ Predictions completed")
        print(f"  Results saved to: c:\\Users\\PC\\Desktop\\yolo\\runs\\detect\\validation_test")
        
        # Summary of detections
        print("\n📋 DETECTION SUMMARY:")
        total_detections = 0
        class_counts = {name: 0 for name in class_names}
        images_with_detections = 0
        
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                images_with_detections += 1
                total_detections += len(boxes)
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if cls_id < len(class_names):
                        class_counts[class_names[cls_id]] += 1
        
        print(f"  Images tested: {len(test_images)}")
        print(f"  Images with detections: {images_with_detections}")
        print(f"  Total detections: {total_detections}")
        print(f"  Average detections per image: {total_detections/len(test_images):.2f}")
        
        print(f"\n  Detections by class:")
        for name, count in class_counts.items():
            percentage = (count / total_detections * 100) if total_detections > 0 else 0
            print(f"    {name:15s}: {count:3d} ({percentage:.1f}%)")
        
        # Show some example predictions
        print(f"\n  Example predictions with high confidence:")
        for i, result in enumerate(results[:5]):
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                img_name = Path(result.path).name
                best_conf = boxes.conf.max().item() if len(boxes.conf) > 0 else 0
                best_cls = int(boxes.cls[boxes.conf.argmax()].item()) if len(boxes) > 0 else 0
                print(f"    {img_name:20s}: {class_names[best_cls]:15s} (conf: {best_conf:.3f})")
    
    # ============================================================
    # 4. INFERENCE SPEED TEST
    # ============================================================
    print("\n" + "=" * 70)
    print("4. INFERENCE SPEED BENCHMARK")
    print("=" * 70)
    
    if test_images:
        print(f"\n⏱️  Running speed test...")
        
        # Warm-up
        _ = model.predict(test_images[0], verbose=False)
        
        # Speed test
        import time
        test_img = test_images[0]
        iterations = 20
        
        start = time.time()
        for _ in range(iterations):
            _ = model.predict(test_img, imgsz=416, verbose=False)
        end = time.time()
        
        avg_time = (end - start) / iterations
        fps = 1 / avg_time
        
        print(f"\n⚡ SPEED METRICS:")
        print(f"  Average inference time: {avg_time*1000:.2f} ms")
        print(f"  FPS: {fps:.2f}")
        print(f"  Model size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
    
    # ============================================================
    # 5. MODEL CONFIDENCE ANALYSIS
    # ============================================================
    print("\n" + "=" * 70)
    print("5. CONFIDENCE THRESHOLD ANALYSIS")
    print("=" * 70)
    
    print("\n🎯 Testing different confidence thresholds:")
    
    test_sample = test_images[:5] if test_images else []
    conf_thresholds = [0.1, 0.25, 0.5, 0.75]
    
    for conf in conf_thresholds:
        results = model.predict(test_sample, imgsz=416, conf=conf, verbose=False)
        total_dets = sum([len(r.boxes) if r.boxes is not None else 0 for r in results])
        avg_dets = total_dets / len(test_sample) if test_sample else 0
        print(f"  Conf={conf:.2f}: {total_dets:3d} detections ({avg_dets:.1f} per image)")
    
    # ============================================================
    # FINAL SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("✅ VALIDATION & TESTING COMPLETE!")
    print("=" * 70)
    
    print("\n📊 MODEL SUMMARY:")
    print(f"  Training epochs: 40")
    print(f"  Model: YOLOv8n (Nano)")
    print(f"  Image size: 416x416")
    print(f"  Classes: {len(class_names)}")
    print(f"  Final mAP50: {metrics.box.map50:.4f}")
    print(f"  Inference speed: {fps:.1f} FPS" if test_images else "")
    
    print("\n📁 ALL RESULTS LOCATIONS:")
    print(f"  Training results: {results_dir}")
    print(f"  Validation test: c:\\Users\\PC\\Desktop\\yolo\\runs\\detect\\validation_test")
    print(f"  Model weights: {model_path}")
    
    print("\n💡 NEXT STEPS:")
    print("  1. Review confusion matrix: Check misclassifications")
    print("  2. Analyze P-R curves: Understand precision-recall trade-offs")
    print("  3. Test on real images:")
    print(f'     yolo predict model="{model_path}" source="your_images/" conf=0.25')
    print("  4. If accuracy is low, consider:")
    print("     - Training more epochs (100-150)")
    print("     - Using larger model (yolov8m.pt or yolov8l.pt)")
    print("     - Adjusting confidence threshold")
    print("\n")


if __name__ == "__main__":
    try:
        validate_and_test_model()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
