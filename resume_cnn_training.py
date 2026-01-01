import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from datetime import datetime
import glob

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

# CNN Model Architecture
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

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    for images, labels, _ in tqdm(dataloader, desc='Training'):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
    
    return running_loss / len(dataloader)

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels, _ in tqdm(dataloader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            preds = (outputs > 0.5).float()
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    accuracy = (all_preds == all_labels).mean()
    
    return running_loss / len(dataloader), accuracy, all_preds, all_labels

def plot_training_history(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history['val_accuracy'], label='Validation Accuracy', color='green')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Training history plot saved to {save_path}")

def find_latest_checkpoint():
    """Find the most recent training directory"""
    train_dirs = glob.glob('runs/cnn_detect/train_*')
    if not train_dirs:
        return None
    latest_dir = max(train_dirs, key=os.path.getmtime)
    return latest_dir

def main():
    # Find latest checkpoint
    latest_dir = find_latest_checkpoint()
    if not latest_dir:
        print("No previous training found! Run train_cnn_model.py first.")
        return
    
    print(f"Found previous training: {latest_dir}")
    
    # Load previous checkpoint
    checkpoint_path = os.path.join(latest_dir, 'final_model.pth')
    if not os.path.exists(checkpoint_path):
        checkpoint_path = os.path.join(latest_dir, 'best_model.pth')
    
    if not os.path.exists(checkpoint_path):
        print("No checkpoint found!")
        return
    
    print(f"Loading checkpoint: {checkpoint_path}")
    
    # Configuration
    config = {
        'img_size': 224,
        'batch_size': 8,
        'num_epochs': 20,
        'learning_rate': 0.0005,  # Lower LR for fine-tuning
        'weight_decay': 1e-4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_classes': 3,
        'save_dir': 'runs/cnn_detect'
    }
    
    print(f"Using device: {config['device']}")
    print(f"Configuration: {json.dumps(config, indent=2)}")
    
    # Create save directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_dir = os.path.join(config['save_dir'], f'train_{timestamp}_resume')
    os.makedirs(save_dir, exist_ok=True)
    
    # Save config
    with open(os.path.join(save_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = PotholeDataset(
        img_dir='pothole_dataset_yolo/train/images',
        label_dir='pothole_dataset_yolo/train/labels',
        transform=train_transform,
        img_size=config['img_size']
    )
    
    val_dataset = PotholeDataset(
        img_dir='pothole_dataset_yolo/val/images',
        label_dir='pothole_dataset_yolo/val/labels',
        transform=val_transform,
        img_size=config['img_size']
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create dataloaders
    use_pin_memory = config['device'] == 'cuda'
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                            shuffle=True, num_workers=2, pin_memory=use_pin_memory)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                          shuffle=False, num_workers=2, pin_memory=use_pin_memory)
    
    # Initialize model
    device = torch.device(config['device'])
    model = PotholeCNN(num_classes=config['num_classes']).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    start_epoch = checkpoint.get('epoch', 0) + 1
    
    print(f"Resumed from epoch {start_epoch}")
    print(f"Previous validation accuracy: {checkpoint.get('val_accuracy', 0):.4f}")
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], 
                          weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=5)
    
    # Training history
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': []
    }
    
    best_val_loss = float('inf')
    best_accuracy = 0.0
    
    print("\nContinuing training for 20 more epochs...\n")
    
    # Training loop
    for epoch in range(config['num_epochs']):
        actual_epoch = start_epoch + epoch
        print(f"Epoch [{actual_epoch}/{start_epoch + config['num_epochs'] - 1}]")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate
        val_loss, val_accuracy, val_preds, val_labels = validate_epoch(
            model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Save history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_accuracy)
        
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        print(f"Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': actual_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
            }, os.path.join(save_dir, 'best_model.pth'))
            print("✓ Best model saved!")
        
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
        
        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            torch.save({
                'epoch': actual_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_accuracy': val_accuracy,
            }, os.path.join(save_dir, f'checkpoint_epoch_{actual_epoch}.pth'))
        
        print("-" * 60)
    
    # Save final model
    torch.save({
        'epoch': start_epoch + config['num_epochs'] - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'val_accuracy': val_accuracy,
    }, os.path.join(save_dir, 'final_model.pth'))
    
    # Save training history
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training history
    plot_training_history(history, os.path.join(save_dir, 'training_history.png'))
    
    print(f"\nTraining completed!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Models saved to: {save_dir}")
    
    # Final evaluation
    print("\nFinal evaluation on validation set:")
    class_names = ['Pothole', 'Cracks', 'Open Manhole']
    for i, class_name in enumerate(class_names):
        class_acc = (val_preds[:, i] == val_labels[:, i]).mean()
        print(f"{class_name}: {class_acc:.4f}")

if __name__ == '__main__':
    main()
