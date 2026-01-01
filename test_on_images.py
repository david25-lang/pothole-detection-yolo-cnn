from ultralytics import YOLO
import cv2
import os
from pathlib import Path
import numpy as np

def test_model_on_images(image_source, save_dir="predictions"):
    """
    Test trained YOLO model on custom images
    
    Args:
        image_source: Path to image file, folder, or URL
        save_dir: Directory to save predictions
    """
    
    print("=" * 70)
    print("YOLO POTHOLE DETECTION - INFERENCE ON CUSTOM IMAGES")
    print("=" * 70)
    
    # Model path
    model_path = r"C:\Users\PC\runs\detect\train2\weights\best.pt"
    
    # Load model
    print(f"\n⏳ Loading model...")
    model = YOLO(model_path)
    print(f"✓ Model loaded: {model_path}")
    print(f"  Classes: {model.names}")
    
    # Check if source exists
    if os.path.isfile(image_source):
        print(f"\n📷 Testing on single image: {image_source}")
        image_list = [image_source]
    elif os.path.isdir(image_source):
        # Get all images in directory
        image_list = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_list.extend(Path(image_source).glob(ext))
        print(f"\n📁 Testing on {len(image_list)} images from: {image_source}")
    else:
        print(f"\n⚠️ Source not found: {image_source}")
        print("Please provide a valid image file or folder path")
        return
    
    if not image_list:
        print("❌ No images found in the source directory")
        return
    
    # Run predictions
    print(f"\n🔍 Running predictions...")
    print(f"  Confidence threshold: 0.25")
    print(f"  Image size: 416")
    
    results = model.predict(
        source=image_list,
        imgsz=416,
        conf=0.25,
        iou=0.45,
        save=True,
        project=r"c:\Users\PC\Desktop\yolo\runs\detect",
        name=save_dir,
        exist_ok=True,
        show_labels=True,
        show_conf=True,
        line_width=2
    )
    
    # Analyze results
    print(f"\n✓ Predictions complete!")
    
    class_names = ['pothole', 'cracks', 'open_manhole']
    class_counts = {name: 0 for name in class_names}
    images_with_detections = 0
    total_detections = 0
    high_conf_detections = []
    
    for i, result in enumerate(results):
        boxes = result.boxes
        img_name = Path(result.path).name
        
        if boxes is not None and len(boxes) > 0:
            images_with_detections += 1
            img_detections = len(boxes)
            total_detections += img_detections
            
            # Count by class
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id < len(class_names):
                    class_counts[class_names[cls_id]] += 1
                    
                    # Track high confidence detections
                    if conf > 0.7:
                        high_conf_detections.append({
                            'image': img_name,
                            'class': class_names[cls_id],
                            'confidence': conf
                        })
    
    # Print summary
    print(f"\n📊 DETECTION SUMMARY:")
    print(f"  Total images processed: {len(image_list)}")
    print(f"  Images with detections: {images_with_detections}")
    print(f"  Total defects found: {total_detections}")
    
    if total_detections > 0:
        print(f"\n  Detections by class:")
        for name, count in class_counts.items():
            percentage = (count / total_detections * 100)
            print(f"    {name:15s}: {count:3d} ({percentage:.1f}%)")
        
        print(f"\n  High confidence detections (>70%):")
        for det in high_conf_detections[:10]:  # Show first 10
            print(f"    {det['image']:30s} - {det['class']:15s} ({det['confidence']:.3f})")
    else:
        print(f"\n  ⚠️ No defects detected in the images")
        print(f"  Try lowering the confidence threshold (e.g., conf=0.15)")
    
    print(f"\n📁 Results saved to: c:\\Users\\PC\\Desktop\\yolo\\runs\\detect\\{save_dir}")
    print(f"  - Annotated images with bounding boxes")
    print(f"  - Detection labels and confidence scores")
    
    print("\n✅ Inference complete!")


def test_with_different_thresholds(image_path):
    """Test image with different confidence thresholds to optimize detection"""
    
    print("=" * 70)
    print("CONFIDENCE THRESHOLD OPTIMIZATION")
    print("=" * 70)
    
    model_path = r"C:\Users\PC\runs\detect\train2\weights\best.pt"
    model = YOLO(model_path)
    
    thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    
    print(f"\n🎯 Testing image: {image_path}")
    print(f"   Trying different confidence thresholds...\n")
    
    for conf in thresholds:
        results = model.predict(image_path, imgsz=416, conf=conf, verbose=False)
        
        if results[0].boxes is not None:
            num_detections = len(results[0].boxes)
            print(f"  Conf={conf:.2f}: {num_detections:2d} detections")
            
            if num_detections > 0 and num_detections < 20:
                # Show what was detected
                class_names = ['pothole', 'cracks', 'open_manhole']
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    print(f"           - {class_names[cls_id]:15s} ({confidence:.3f})")
        else:
            print(f"  Conf={conf:.2f}:  0 detections")
    
    print(f"\n💡 Recommended: Use conf=0.25 for balanced results")
    print(f"   - Lower (0.15-0.20) for more detections (may have false positives)")
    print(f"   - Higher (0.4-0.5) for only high-confidence detections")


def main():
    """Main menu for testing"""
    
    print("\n" + "=" * 70)
    print("YOLO POTHOLE DETECTION - TESTING MENU")
    print("=" * 70)
    print("\n1. Test on validation images (sample)")
    print("2. Test on custom image/folder")
    print("3. Optimize confidence threshold")
    print("4. Quick test on single image")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        # Test on validation set sample
        val_images = r"c:\Users\PC\Desktop\yolo\pothole_dataset_yolo\val\images"
        print(f"\nTesting on validation images...")
        test_model_on_images(val_images, save_dir="val_predictions")
        
    elif choice == "2":
        # Custom path
        path = input("\nEnter image file or folder path: ").strip().strip('"')
        if os.path.exists(path):
            test_model_on_images(path, save_dir="custom_predictions")
        else:
            print(f"❌ Path not found: {path}")
    
    elif choice == "3":
        # Threshold optimization
        path = input("\nEnter image path for testing: ").strip().strip('"')
        if os.path.exists(path):
            test_with_different_thresholds(path)
        else:
            print(f"❌ Path not found: {path}")
    
    elif choice == "4":
        # Quick test
        print("\n🚀 Quick test on first validation image...")
        val_images = Path(r"c:\Users\PC\Desktop\yolo\pothole_dataset_yolo\val\images")
        first_image = list(val_images.glob("*.jpg"))[0]
        test_model_on_images(str(first_image), save_dir="quick_test")
    
    else:
        print("Invalid choice")


if __name__ == "__main__":
    import sys
    
    # Check if path provided as command line argument
    if len(sys.argv) > 1:
        source_path = sys.argv[1]
        test_model_on_images(source_path, save_dir="predictions")
    else:
        main()
