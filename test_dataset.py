from ultralytics import YOLO
import os
from pathlib import Path
import cv2

def validate_and_test_model():
    """Validate and test the trained YOLO model"""
    
    print("=" * 70)
    print("YOLO MODEL VALIDATION & TESTING")
    print("=" * 70)
    
    # Paths
    model_path = r"runs\detect\train\weights\best.pt"  # Best model from training
    data_yaml = r"pothole_dataset_yolo\data.yaml"
    test_images_dir = r"pothole_dataset_yolo\val\images"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"\n✗ Model not found at: {model_path}")
        print("Looking for alternative paths...")
        
        # Check alternative locations
        alt_paths = [
            r"runs\detect\train2\weights\best.pt",
            r"runs\detect\train3\weights\best.pt",
            r"best.pt",
            r"weights\best.pt"
        ]
        
        for alt in alt_paths:
            if os.path.exists(alt):
                model_path = alt
                print(f"✓ Found model at: {model_path}")
                break
        else:
            print("\n✗ Cannot find trained model. Please provide the correct path.")
            return
    
    print(f"\n✓ Loading model from: {model_path}")
    
    # Load the trained model
    model = YOLO(model_path)
    
    # ============================================================
    # 1. VALIDATION ON VALIDATION SET
    # ============================================================
    print("\n" + "=" * 70)
    print("1. VALIDATION ON VALIDATION SET")
    print("=" * 70)
    
    metrics = model.val(data=data_yaml, imgsz=416, batch=16, conf=0.25, iou=0.5)
    
    print("\n📊 VALIDATION METRICS:")
    print(f"  mAP50     : {metrics.box.map50:.4f}")
    print(f"  mAP50-95  : {metrics.box.map:.4f}")
    print(f"  Precision : {metrics.box.mp:.4f}")
    print(f"  Recall    : {metrics.box.mr:.4f}")
    
    # Per-class metrics
    print("\n📊 PER-CLASS METRICS:")
    class_names = ['pothole', 'cracks', 'open_manhole']
    for i, name in enumerate(class_names):
        if i < len(metrics.box.maps):
            print(f"  {name:15s}: mAP50 = {metrics.box.maps[i]:.4f}")
    
    # ============================================================
    # 2. PREDICTION ON TEST IMAGES
    # ============================================================
    print("\n" + "=" * 70)
    print("2. PREDICTION ON SAMPLE IMAGES")
    print("=" * 70)
    
    # Get sample images
    test_images = list(Path(test_images_dir).glob("*.jpg"))[:10]  # Test on 10 images
    
    if not test_images:
        print("✗ No test images found")
    else:
        print(f"\n🔍 Running predictions on {len(test_images)} sample images...")
        
        # Run predictions
        results = model.predict(
            source=test_images,
            imgsz=416,
            conf=0.25,  # Confidence threshold
            iou=0.5,    # NMS IoU threshold
            save=True,  # Save results
            project="runs/detect",
            name="test_predictions",
            exist_ok=True
        )
        
        print(f"✓ Predictions saved to: runs/detect/test_predictions")
        
        # Summary of detections
        print("\n📋 DETECTION SUMMARY:")
        total_detections = 0
        class_counts = {name: 0 for name in class_names}
        
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                total_detections += len(boxes)
                for box in boxes:
                    cls_id = int(box.cls[0])
                    if cls_id < len(class_names):
                        class_counts[class_names[cls_id]] += 1
        
        print(f"  Total detections: {total_detections}")
        for name, count in class_counts.items():
            print(f"    {name:15s}: {count} detected")
    
    # ============================================================
    # 3. INFERENCE SPEED TEST
    # ============================================================
    print("\n" + "=" * 70)
    print("3. INFERENCE SPEED TEST")
    print("=" * 70)
    
    if test_images:
        # Warm-up
        _ = model.predict(test_images[0], verbose=False)
        
        # Speed test
        import time
        test_img = test_images[0]
        iterations = 10
        
        start = time.time()
        for _ in range(iterations):
            _ = model.predict(test_img, verbose=False)
        end = time.time()
        
        avg_time = (end - start) / iterations
        fps = 1 / avg_time
        
        print(f"\n⚡ SPEED METRICS:")
        print(f"  Average inference time: {avg_time*1000:.2f} ms")
        print(f"  FPS: {fps:.2f}")
    
    # ============================================================
    # 4. MODEL INFORMATION
    # ============================================================
    print("\n" + "=" * 70)
    print("4. MODEL INFORMATION")
    print("=" * 70)
    print(f"\n  Model: {model_path}")
    print(f"  Classes: {model.names}")
    print(f"  Number of classes: {len(model.names)}")
    
    # ============================================================
    # SUMMARY
    # ============================================================
    print("\n" + "=" * 70)
    print("✅ VALIDATION & TESTING COMPLETE!")
    print("=" * 70)
    print("\n📁 Results saved in:")
    print("  - Validation: runs/detect/val")
    print("  - Predictions: runs/detect/test_predictions")
    print("\n💡 To test on your own images:")
    print(f'  yolo predict model="{model_path}" source="path/to/your/images" conf=0.25')
    print("\n")


if __name__ == "__main__":
    validate_and_test_model()