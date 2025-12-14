"""
Phase 1 Task 1.2: Data Preprocessing Pipeline
Deep Learning OEL Project - PCB Defect Detection

This script implements a comprehensive preprocessing pipeline including:
- Custom Dataset class
- Image resizing and normalization
- Data augmentation strategies
- Train/Validation/Test splitting
- Data loaders with proper batching
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
from pathlib import Path
import glob
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# Configuration
CONFIG = {
    'base_path': r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\PCB_DATASET",
    'image_size': 224,  # Resize to 224x224 for memory efficiency
    'batch_size': 32,  # Increased for better batch statistics
    'num_workers': 0,  # Set to 0 for Windows
    'train_ratio': 0.70,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
    'seed': 42
}

CATEGORIES = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']

# Set random seeds for reproducibility
torch.manual_seed(CONFIG['seed'])
np.random.seed(CONFIG['seed'])

class PCBDefectDataset(Dataset):
    """
    Custom Dataset class for PCB Defect Detection
    
    Handles loading images, applying transformations, and returning labels.
    Each image is labeled by its category folder.
    """
    
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths (list): List of paths to images
            labels (list): List of corresponding labels (integers)
            transform (callable, optional): Optional transform to be applied
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Get label
        label = self.labels[idx]
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_image_paths_and_labels(base_path, categories):
    """
    Collect all image paths and their corresponding labels
    
    Args:
        base_path: Root directory of dataset
        categories: List of category names
    
    Returns:
        image_paths: List of image file paths
        labels: List of integer labels
    """
    image_paths = []
    labels = []
    
    for label_idx, category in enumerate(categories):
        category_path = os.path.join(base_path, 'images', category)
        images = glob.glob(os.path.join(category_path, '*.jpg'))
        
        image_paths.extend(images)
        labels.extend([label_idx] * len(images))
    
    return image_paths, labels

def create_transforms(image_size, augment=True):
    """
    Create transformation pipelines for training and validation/test
    
    Args:
        image_size: Target size for images
        augment: Whether to apply augmentation (True for training)
    
    Returns:
        transform: Composed transformation pipeline
    """
    if augment:
        # Training transformations with augmentation
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/Test transformations (no augmentation)
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    return transform

def create_data_splits(image_paths, labels, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Split data into train, validation, and test sets
    
    Args:
        image_paths: List of image paths
        labels: List of labels
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        seed: Random seed for reproducibility
    
    Returns:
        Dictionary containing splits
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # First split: separate test set
    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths, labels, test_size=test_ratio, random_state=seed, stratify=labels
    )
    
    # Second split: separate train and validation
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels, test_size=val_size_adjusted, 
        random_state=seed, stratify=train_val_labels
    )
    
    return {
        'train': (train_paths, train_labels),
        'val': (val_paths, val_labels),
        'test': (test_paths, test_labels)
    }

def create_dataloaders(config):
    """
    Create DataLoaders for training, validation, and testing
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Dictionary containing DataLoaders and class information
    """
    print("="*80)
    print("CREATING DATA LOADERS")
    print("="*80)
    
    # Get all image paths and labels
    print("\n[1/4] Collecting image paths and labels...")
    image_paths, labels = get_image_paths_and_labels(config['base_path'], CATEGORIES)
    print(f"✓ Found {len(image_paths)} images across {len(CATEGORIES)} categories")
    
    # Create data splits
    print("\n[2/4] Splitting data into train/val/test sets...")
    splits = create_data_splits(
        image_paths, labels, 
        config['train_ratio'], 
        config['val_ratio'], 
        config['test_ratio'],
        config['seed']
    )
    
    train_paths, train_labels = splits['train']
    val_paths, val_labels = splits['val']
    test_paths, test_labels = splits['test']
    
    print(f"✓ Train set: {len(train_paths)} images ({len(train_paths)/len(image_paths)*100:.1f}%)")
    print(f"✓ Val set:   {len(val_paths)} images ({len(val_paths)/len(image_paths)*100:.1f}%)")
    print(f"✓ Test set:  {len(test_paths)} images ({len(test_paths)/len(image_paths)*100:.1f}%)")
    
    # Create transforms
    print("\n[3/4] Creating transformation pipelines...")
    train_transform = create_transforms(config['image_size'], augment=True)
    val_test_transform = create_transforms(config['image_size'], augment=False)
    print("✓ Training transforms: Augmentation enabled")
    print("✓ Val/Test transforms: Only resize and normalize")
    
    # Create datasets
    print("\n[4/4] Creating PyTorch datasets and dataloaders...")
    train_dataset = PCBDefectDataset(train_paths, train_labels, train_transform)
    val_dataset = PCBDefectDataset(val_paths, val_labels, val_test_transform)
    test_dataset = PCBDefectDataset(test_paths, test_labels, val_test_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    print(f"✓ Created DataLoaders with batch size: {config['batch_size']}")
    print(f"✓ Number of batches - Train: {len(train_loader)}, Val: {len(val_loader)}, Test: {len(test_loader)}")
    
    print("\n" + "="*80)
    
    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'num_classes': len(CATEGORIES),
        'class_names': CATEGORIES,
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset)
    }

def visualize_augmentations(config, num_samples=5):
    """
    Visualize the effect of data augmentation
    
    Args:
        config: Configuration dictionary
        num_samples: Number of augmented versions to show
    """
    print("\nCreating augmentation visualization...")
    
    # Get a sample image
    image_paths, labels = get_image_paths_and_labels(config['base_path'], CATEGORIES)
    sample_path = image_paths[0]
    
    # Load original image
    original = cv2.imread(sample_path)
    original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    
    # Create transform
    transform = create_transforms(config['image_size'], augment=True)
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    # Show original
    original_resized = cv2.resize(original, (config['image_size'], config['image_size']))
    axes[0].imshow(original_resized)
    axes[0].set_title('Original Image', fontweight='bold')
    axes[0].axis('off')
    
    # Show augmented versions
    for i in range(1, 6):
        augmented = transform(original)
        # Denormalize for visualization
        augmented = augmented.numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        augmented = std * augmented + mean
        augmented = np.clip(augmented, 0, 1)
        
        axes[i].imshow(augmented)
        axes[i].set_title(f'Augmented {i}', fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    output_dir = r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\visualizations"
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, '07_data_augmentation.png'), dpi=300, bbox_inches='tight')
    print(f"✓ Saved augmentation visualization")
    plt.close()

if __name__ == "__main__":
    # Create dataloaders
    data_info = create_dataloaders(CONFIG)
    
    # Visualize augmentations
    visualize_augmentations(CONFIG)
    
    # Test loading a batch
    print("\nTesting data loading...")
    train_loader = data_info['train_loader']
    images, labels = next(iter(train_loader))
    print(f"✓ Successfully loaded batch:")
    print(f"  - Images shape: {images.shape}")
    print(f"  - Labels shape: {labels.shape}")
    print(f"  - Image value range: [{images.min():.3f}, {images.max():.3f}]")
    
    print("\n" + "="*80)
    print("PREPROCESSING PIPELINE READY!")
    print("="*80)
