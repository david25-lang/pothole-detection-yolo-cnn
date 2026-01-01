import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
import glob
from datetime import datetime

# Custom Dataset
class PotholeDataset(Dataset):
    def __init__(self, img_dir, label_dir, transform=None, img_size=224):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_size = img_size
        self.images = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
        
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, os.path.splitext(img_name)[0] + '.txt')
        
        # Read image
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.img_size, self.img_size))
        
        # Read labels
        label = torch.zeros(3)
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    class_id = int(line.split()[0])
                    label[class_id] = 1
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_name

# CNN Model Architecture (same as training)
class PotholeCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(PotholeCNN, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        self.conv5 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def find_best_model():
    """Find the best model from all training runs"""
    train_dirs = glob.glob('runs/cnn_detect/train_*')
    if not train_dirs:
        return None, None
    
    print(f"Found {len(train_dirs)} training directories")
    
    # Try all directories, prioritizing non-resume ones first
    non_resume_dirs = [d for d in train_dirs if 'resume' not in d]
    
    # Check non-resume directories first
    for dir_list in [non_resume_dirs, train_dirs]:
        for train_dir in sorted(dir_list, key=os.path.getmtime, reverse=True):
            best_model_path = os.path.join(train_dir, 'best_model.pth')
            if os.path.exists(best_model_path):
                return best_model_path, train_dir
            
            final_model_path = os.path.join(train_dir, 'final_model.pth')
            if os.path.exists(final_model_path):
                return final_model_path, train_dir
    
    return None, None

def test_model(model, dataloader, device, class_names):
    """Test the model and return detailed metrics"""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_img_names = []
    
    print("\nTesting model on validation set...")
    with torch.no_grad():
        for images, labels, img_names in tqdm(dataloader, desc='Testing'):
            images = images.to(device)
            outputs = model(images)
            
            all_probs.append(outputs.cpu().numpy())
            preds = (outputs > 0.5).float()
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())
            all_img_names.extend(img_names)
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)
    
    return all_preds, all_labels, all_probs, all_img_names

def calculate_metrics(preds, labels, class_names):
    """Calculate detailed metrics per class"""
    results = {}
    
    for i, class_name in enumerate(class_names):
        pred_class = preds[:, i]
        true_class = labels[:, i]
        
        # Calculate metrics
        tp = np.sum((pred_class == 1) & (true_class == 1))
        tn = np.sum((pred_class == 0) & (true_class == 0))
        fp = np.sum((pred_class == 1) & (true_class == 0))
        fn = np.sum((pred_class == 0) & (true_class == 1))
        
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        results[class_name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }
    
    # Overall accuracy
    overall_accuracy = (preds == labels).mean()
    results['overall'] = {'accuracy': overall_accuracy}
    
    return results

def plot_confusion_matrices(preds, labels, class_names, save_path):
    """Plot confusion matrices for each class"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (ax, class_name) in enumerate(zip(axes, class_names)):
        pred_class = preds[:, i]
        true_class = labels[:, i]
        
        # Calculate confusion matrix
        tp = np.sum((pred_class == 1) & (true_class == 1))
        tn = np.sum((pred_class == 0) & (true_class == 0))
        fp = np.sum((pred_class == 1) & (true_class == 0))
        fn = np.sum((pred_class == 0) & (true_class == 1))
        
        cm = np.array([[tn, fp], [fn, tp]])
        
        # Plot
        im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
        ax.set_title(f'{class_name}', fontsize=14, fontweight='bold')
        
        # Add text annotations
        for row in range(2):
            for col in range(2):
                text = ax.text(col, row, cm[row, col],
                             ha="center", va="center", color="black", fontsize=16)
        
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Predicted 0', 'Predicted 1'])
        ax.set_yticklabels(['True 0', 'True 1'])
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrices saved to {save_path}")

def visualize_predictions(model, dataset, device, class_names, num_samples=9, save_path='test_predictions.png'):
    """Visualize predictions on sample images"""
    model.eval()
    
    # Get random samples
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    axes = axes.ravel()
    
    with torch.no_grad():
        for idx, sample_idx in enumerate(indices):
            if idx >= 9:
                break
                
            image, label, img_name = dataset[sample_idx]
            
            # Load original image for display
            img_path = os.path.join(dataset.img_dir, img_name)
            original_image = cv2.imread(img_path)
            original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            
            # Predict
            image_tensor = image.unsqueeze(0).to(device)
            output = model(image_tensor)
            pred = (output > 0.5).float().cpu().numpy()[0]
            prob = output.cpu().numpy()[0]
            
            # Display image
            axes[idx].imshow(original_image)
            axes[idx].axis('off')
            
            # Create title with predictions
            true_classes = [class_names[i] for i in range(len(label)) if label[i] == 1]
            pred_classes = [f"{class_names[i]} ({prob[i]:.2f})" for i in range(len(pred)) if pred[i] == 1]
            
            title = f"True: {', '.join(true_classes) if true_classes else 'None'}\n"
            title += f"Pred: {', '.join(pred_classes) if pred_classes else 'None'}"
            
            # Color based on correctness
            color = 'green' if np.array_equal(pred, label.numpy()) else 'red'
            axes[idx].set_title(title, fontsize=10, color=color, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Prediction visualizations saved to {save_path}")

def main():
    # Find best model
    model_path, model_dir = find_best_model()
    
    if not model_path:
        print("No trained model found! Please run training first.")
        return
    
    print(f"Found trained model: {model_path}")
    print(f"Training directory: {model_dir}")
    
    # Configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    class_names = ['Pothole', 'Cracks', 'Open Manhole']
    
    # Load model
    print("\nLoading model...")
    model = PotholeCNN(num_classes=3).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Model loaded from epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Previous validation accuracy: {checkpoint.get('val_accuracy', 0):.4f}")
    
    # Create test dataset
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_dataset = PotholeDataset(
        img_dir='pothole_dataset_yolo/val/images',
        label_dir='pothole_dataset_yolo/val/labels',
        transform=val_transform,
        img_size=224
    )
    
    print(f"\nTest samples: {len(test_dataset)}")
    
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    # Test model
    preds, labels, probs, img_names = test_model(model, test_loader, device, class_names)
    
    # Calculate metrics
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    
    metrics = calculate_metrics(preds, labels, class_names)
    
    for class_name in class_names:
        m = metrics[class_name]
        print(f"\n{class_name}:")
        print(f"  Accuracy:  {m['accuracy']:.4f}")
        print(f"  Precision: {m['precision']:.4f}")
        print(f"  Recall:    {m['recall']:.4f}")
        print(f"  F1-Score:  {m['f1_score']:.4f}")
        print(f"  TP: {m['tp']}, TN: {m['tn']}, FP: {m['fp']}, FN: {m['fn']}")
    
    print(f"\nOverall Accuracy: {metrics['overall']['accuracy']:.4f}")
    print("="*60)
    
    # Create results directory
    results_dir = os.path.join(model_dir, 'test_results')
    os.makedirs(results_dir, exist_ok=True)
    
    # Save metrics
    with open(os.path.join(results_dir, 'test_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to {results_dir}/test_metrics.json")
    
    # Plot confusion matrices
    plot_confusion_matrices(preds, labels, class_names, 
                           os.path.join(results_dir, 'confusion_matrices.png'))
    
    # Visualize predictions
    visualize_predictions(model, test_dataset, device, class_names, num_samples=9,
                         save_path=os.path.join(results_dir, 'sample_predictions.png'))
    
    # Find and display some correct and incorrect predictions
    correct_mask = np.all(preds == labels, axis=1)
    num_correct = np.sum(correct_mask)
    num_incorrect = len(correct_mask) - num_correct
    
    print(f"\nCorrect predictions: {num_correct}/{len(preds)} ({num_correct/len(preds)*100:.2f}%)")
    print(f"Incorrect predictions: {num_incorrect}/{len(preds)} ({num_incorrect/len(preds)*100:.2f}%)")
    
    print(f"\nAll results saved to: {results_dir}")

if __name__ == '__main__':
    main()
