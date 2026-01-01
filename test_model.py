from ultralytics import YOLO

print("=" * 70)
print("TESTING TRAINED YOLO MODEL - POTHOLE DETECTION")
print("=" * 70)

# Load the trained model
model_path = 'runs/detect/train_40ep_v2/weights/best.pt'
print(f"\nLoading model: {model_path}")
model = YOLO(model_path)

print(f"✓ Model loaded successfully")
print(f"  Classes: {model.names}")

# Run validation on the validation set
print(f"\n⏳ Running validation on validation set...")
metrics = model.val(
    data='pothole_dataset_yolo/data.yaml',
    imgsz=640,
    batch=8,
    conf=0.25,
    iou=0.5,
    verbose=True
)

print("\n" + "=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)
print(f"\nPrecision: {metrics.box.mp:.4f}")
print(f"Recall:    {metrics.box.mr:.4f}")
print(f"mAP50:     {metrics.box.map50:.4f}")
print(f"mAP50-95:  {metrics.box.map:.4f}")

print("\n✓ Validation complete!")
print(f"Results saved to: runs/detect/validation_test/")
