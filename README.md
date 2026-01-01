# Pothole Detection - YOLO & CNN Models

Deep learning project for detecting road defects (potholes, cracks, and open manholes) using YOLOv8 and custom CNN models.

## 🚀 Project Overview

This project implements and compares two approaches for road defect detection:
1. **YOLOv8** - Object detection model for locating defects
2. **Custom CNN** - Multi-label classification model

## 📊 Dataset

- **Total Images**: 2,716
  - Training: 2,236 images
  - Validation: 480 images
- **Classes**: 
  - Pothole
  - Cracks
  - Open Manhole

## 🏆 Model Performance

### YOLOv8n (31 epochs)
- **mAP50**: 80.66%
- **mAP50-95**: 35.60%
- **Precision**: 82.47%
- **Recall**: 77.20%

### Custom CNN (20 epochs)
- **Overall Accuracy**: 88.54%
- **Pothole**: 83.13% accuracy, 76.11% F1-score
- **Cracks**: 90.21% accuracy, 84.07% F1-score
- **Open Manhole**: 92.29% accuracy, 88.03% F1-score

## 🛠️ Installation

```bash
pip install ultralytics opencv-python torch torchvision scikit-learn matplotlib tqdm
```

## 📁 Project Structure

```
yolo/
├── train_40ep_v2_config.yaml      # YOLOv8 training config
├── train_cnn_model.py             # CNN training script
├── resume_cnn_training.py         # Resume CNN training
├── test_cnn_model.py              # CNN testing & evaluation
├── validate_model.py              # YOLO validation
├── test_on_images.py              # YOLO inference
├── pothole_dataset_yolo/          # Dataset (YOLO format)
│   ├── data.yaml
│   ├── train/
│   └── val/
└── runs/                          # Training outputs
    ├── detect/                    # YOLO results
    └── cnn_detect/                # CNN results
```

## 🎯 Usage

### YOLOv8 Training
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(data='pothole_dataset_yolo/data.yaml', epochs=40)
```

### CNN Training
```bash
python train_cnn_model.py
```

### Resume Training
```bash
python resume_cnn_training.py
```

### Testing
```bash
python test_cnn_model.py
```

## 🔧 Configuration

### YOLOv8 Settings
- Model: YOLOv8n (nano)
- Batch size: 8
- Image size: 640x640
- Optimizer: SGD
- Augmentations: Mosaic, Mixup, HSV, Flips

### CNN Settings
- Image size: 224x224
- Batch size: 8
- Epochs: 20
- Optimizer: Adam
- Architecture: 5 Conv layers + 2 FC layers

## 📈 Training Details

### YOLOv8
- Trained for 31 epochs (early stopping)
- Best checkpoint saved at epoch with highest mAP
- Training time: ~24 hours (CPU)

### CNN
- Trained for 20 epochs
- Learning rate: 0.001 with ReduceLROnPlateau
- Training time: ~2 hours (CPU)

## 📊 Results

All training results, metrics, and visualizations are saved in the `runs/` directory:
- Training curves
- Confusion matrices
- Sample predictions
- Model checkpoints

## 🤝 Contributing

Feel free to open issues or submit pull requests!

## 📝 License

MIT License

## 👨‍💻 Author

Built with ❤️ for road safety improvement
