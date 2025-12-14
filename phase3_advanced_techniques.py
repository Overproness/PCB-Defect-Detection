"""
Phase 3 Task 3.1: Advanced Techniques Implementation
Deep Learning OEL Project - PCB Defect Detection

This script implements TWO advanced techniques:
1. Transfer Learning using pretrained EfficientNet-B0
2. Advanced Data Augmentation (RandAugment + Mixup)

Both techniques are designed to improve performance on small datasets.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import time
from tqdm import tqdm
import json

# Import custom modules
from phase1_preprocessing import create_dataloaders, CONFIG, CATEGORIES
from phase2_training_evaluation import EarlyStopping, plot_confusion_matrix, plot_training_history

# ============================================================================
# TECHNIQUE 1: TRANSFER LEARNING WITH EFFICIENTNET
# ============================================================================

class TransferLearningModel(nn.Module):
    """
    Transfer Learning using EfficientNet-B0 pretrained on ImageNet
    
    Rationale:
    - EfficientNet-B0 is more efficient and easier to fine-tune than ResNet50
    - Better performance per parameter
    - Compound scaling optimizes depth, width, and resolution
    - ImageNet features transfer well to industrial defect detection  
    - ~5M parameters (easier to train on small datasets)
    
    Strategy:
    - Use pretrained weights from ImageNet
    - Progressive fine-tuning with frozen backbone first
    - Replace classification head for 6 classes
    """
    def __init__(self, num_classes=6, pretrained=True, dropout=0.2):
        super(TransferLearningModel, self).__init__()
        
        # Load pretrained EfficientNet-B0
        self.backbone = models.efficientnet_b0(pretrained=pretrained)
        
        # Get number of features from the last layer
        num_features = self.backbone.classifier[1].in_features
        
        # Replace the classification head
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)
    
    def freeze_backbone(self):
        """Freeze all layers except the classification head"""
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:  # Freeze everything except classifier
                param.requires_grad = False
        print("✓ Backbone frozen - only training classifier head")
    
    def unfreeze_backbone(self):
        """Unfreeze all layers for fine-tuning"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("✓ Backbone unfrozen - fine-tuning entire network")

# ============================================================================
# TECHNIQUE 2: ADVANCED DATA AUGMENTATION - MIXUP
# ============================================================================

def mixup_data(x, y, alpha=0.2):
    """
    Mixup augmentation: mix two samples and their labels
    
    Rationale:
    - Creates synthetic training samples by interpolating between examples
    - Improves generalization and makes model more robust
    - Particularly effective for small datasets
    - Encourages linear behavior between classes
    
    Paper: "mixup: Beyond Empirical Risk Minimization" (Zhang et al., 2017)
    
    Args:
        x: Input images batch
        y: Target labels batch
        alpha: Mixup coefficient (higher = more mixing)
    
    Returns:
        Mixed inputs, pairs of targets, and lambda coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Calculate loss for mixup samples
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ============================================================================
# ADVANCED TRAINER WITH BOTH TECHNIQUES
# ============================================================================

class AdvancedTrainer:
    """
    Trainer implementing transfer learning and mixup augmentation
    """
    def __init__(self, model, train_loader, val_loader, test_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Loss function with label smoothing to prevent overconfidence
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer will be created during training based on freeze/unfreeze state
        self.optimizer = None
        self.scheduler = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': [],
            'phase': []  # Track which phase (frozen vs unfrozen)
        }
    
    def create_optimizer(self, phase='frozen'):
        """Create optimizer based on training phase"""
        if phase == 'frozen':
            # Only train classifier head with higher learning rate
            trainable_params = [p for p in self.model.backbone.classifier.parameters()]
            self.optimizer = optim.AdamW(
                trainable_params,
                lr=self.config['learning_rate_head'],
                weight_decay=self.config['weight_decay']
            )
            print(f"✓ Optimizer created for frozen phase - LR: {self.config['learning_rate_head']}")
        else:
            # Fine-tune entire network with differential learning rates
            backbone_params = [p for name, p in self.model.backbone.named_parameters() if 'classifier' not in name and p.requires_grad]
            classifier_params = list(self.model.backbone.classifier.parameters())
            
            self.optimizer = optim.AdamW([
                {'params': backbone_params, 'lr': self.config['learning_rate_finetune']},
                {'params': classifier_params, 'lr': self.config['learning_rate_finetune'] * 10}
            ], weight_decay=self.config['weight_decay'])
            print(f"✓ Optimizer created for fine-tuning - Backbone LR: {self.config['learning_rate_finetune']}, Head LR: {self.config['learning_rate_finetune'] * 10}")
        
        # Create scheduler
        total_epochs = self.config.get('num_epochs_frozen', 30) + self.config.get('num_epochs_finetune', 50)
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_epochs,
            eta_min=1e-7
        )
        
    def train_epoch(self, use_mixup=True):
        """Train for one epoch with optional mixup"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Apply mixup
            if use_mixup and np.random.rand() < 0.5:  # 50% chance
                mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=0.2)
                
                self.optimizer.zero_grad()
                outputs = self.model(mixed_images)
                loss = mixup_criterion(self.criterion, outputs, labels_a, labels_b, lam)
                
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                
                # Calculate accuracy (using original labels)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += (lam * predicted.eq(labels_a).float() + 
                          (1 - lam) * predicted.eq(labels_b).float()).sum().item()
            else:
                # Regular training
                self.optimizer.zero_grad()
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (pbar.n + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs_frozen, num_epochs_finetune):
        """Progressive fine-tuning: train head first, then fine-tune entire network"""
        print("="*80)
        print("PROGRESSIVE FINE-TUNING WITH EFFICIENTNET-B0 + MIXUP")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Model: EfficientNet-B0 (ImageNet Pretrained)")
        print(f"Strategy: Progressive Fine-Tuning")
        print(f"Phase 1: Train classifier head ({num_epochs_frozen} epochs, backbone frozen)")
        print(f"Phase 2: Fine-tune entire network ({num_epochs_finetune} epochs, backbone unfrozen)")
        print(f"Batch Size: {self.config['batch_size']}")
        print(f"Augmentation: Mixup (alpha=0.2, p=0.5)")
        print(f"Label Smoothing: 0.1")
        print("="*80)
        
        start_time = time.time()
        total_epochs = num_epochs_frozen + num_epochs_finetune
        
        # ============ PHASE 1: Train Classifier Head Only ============
        print("\n" + "="*80)
        print("PHASE 1: TRAINING CLASSIFIER HEAD (BACKBONE FROZEN)")
        print("="*80)
        
        self.model.freeze_backbone()
        self.create_optimizer(phase='frozen')
        early_stopping = EarlyStopping(patience=15, verbose=True)
        
        for epoch in range(num_epochs_frozen):
            print(f"\nEpoch [{epoch+1}/{num_epochs_frozen}] - Phase 1")
            
            train_loss, train_acc = self.train_epoch(use_mixup=True)
            val_loss, val_acc = self.validate()
            
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            self.history['phase'].append('frozen')
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            model_path = os.path.join(self.config['save_dir'], 'best_model_advanced.pth')
            early_stopping(val_loss, self.model, model_path)
            
            if early_stopping.early_stop:
                print("\nEarly stopping triggered in Phase 1!")
                break
        
        # ============ PHASE 2: Fine-tune Entire Network ============
        print("\n" + "="*80)
        print("PHASE 2: FINE-TUNING ENTIRE NETWORK (BACKBONE UNFROZEN)")
        print("="*80)
        
        # Load best model from phase 1
        best_model_path = os.path.join(self.config['save_dir'], 'best_model_advanced.pth')
        self.model.load_state_dict(torch.load(best_model_path))
        print(f"✓ Loaded best model from Phase 1")
        
        self.model.unfreeze_backbone()
        self.create_optimizer(phase='finetune')
        early_stopping = EarlyStopping(patience=20, verbose=True)
        
        for epoch in range(num_epochs_finetune):
            print(f"\nEpoch [{epoch+1}/{num_epochs_finetune}] - Phase 2")
            
            train_loss, train_acc = self.train_epoch(use_mixup=True)
            val_loss, val_acc = self.validate()
            
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            self.history['phase'].append('finetune')
            
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"Learning Rate (backbone): {current_lr:.6f}")
            
            model_path = os.path.join(self.config['save_dir'], 'best_model_advanced.pth')
            early_stopping(val_loss, self.model, model_path)
            
            if early_stopping.early_stop:
                print("\nEarly stopping triggered in Phase 2!")
                break
        
        total_time = time.time() - start_time
        print(f"\nTotal training completed in {total_time//60:.0f}m {total_time%60:.0f}s")
        
        # Save training history
        history_path = os.path.join(self.config['save_dir'], 'training_history_advanced.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        
        return self.history
    
    def evaluate(self, loader, loader_name='Test'):
        """Comprehensive model evaluation"""
        print(f"\n{'='*80}")
        print(f"EVALUATING ON {loader_name.upper()} SET")
        print('='*80)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(loader, desc=f'Evaluating {loader_name}'):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average=None, labels=range(len(CATEGORIES))
        )
        
        # Print results
        print(f"\n{loader_name} Set Accuracy: {accuracy*100:.2f}%\n")
        print("Per-Class Metrics:")
        print("-" * 80)
        print(f"{'Class':<20} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
        print("-" * 80)
        for i, category in enumerate(CATEGORIES):
            print(f"{category:<20} {precision[i]:.4f}       {recall[i]:.4f}       {f1[i]:.4f}")
        print("-" * 80)
        print(f"{'Average':<20} {precision.mean():.4f}       {recall.mean():.4f}       {f1.mean():.4f}")
        print("="*80)
        
        return {
            'accuracy': accuracy,
            'predictions': all_preds,
            'labels': all_labels,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

def main():
    """Main pipeline for advanced techniques"""
    
    # Configuration with proper progressive fine-tuning
    ADVANCED_CONFIG = {
        'batch_size': CONFIG['batch_size'],
        'learning_rate_head': 0.003,  # Higher LR for training new classifier head  
        'learning_rate_finetune': 3e-5,  # Very low LR for fine-tuning pretrained layers
        'weight_decay': 1e-4,
        'num_epochs_frozen': 40,  # Train head for 40 epochs
        'num_epochs_finetune': 60,  # Fine-tune for 60 more epochs
        'patience': 15,
        'save_dir': r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\models"
    }
    
    os.makedirs(ADVANCED_CONFIG['save_dir'], exist_ok=True)
    os.makedirs(os.path.join(ADVANCED_CONFIG['save_dir'], 'visualizations'), exist_ok=True)
    
    # Create dataloaders
    print("Creating dataloaders...")
    data_info = create_dataloaders(CONFIG)
    
    # Create transfer learning model
    print("\nCreating Transfer Learning model (EfficientNet-B0)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TransferLearningModel(num_classes=6, pretrained=True, dropout=0.2)
    model = model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = AdvancedTrainer(
        model=model,
        train_loader=data_info['train_loader'],
        val_loader=data_info['val_loader'],
        test_loader=data_info['test_loader'],
        config=ADVANCED_CONFIG
    )
    
    # Train model with progressive fine-tuning
    history = trainer.train(
        num_epochs_frozen=ADVANCED_CONFIG['num_epochs_frozen'],
        num_epochs_finetune=ADVANCED_CONFIG['num_epochs_finetune']
    )
    
    # Plot training history
    plot_training_history(history, os.path.join(ADVANCED_CONFIG['save_dir'], 'visualizations'))
    
    # Load best model
    best_model_path = os.path.join(ADVANCED_CONFIG['save_dir'], 'best_model_advanced.pth')
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n✓ Loaded best model from {best_model_path}")
    
    # Evaluate
    val_results = trainer.evaluate(data_info['val_loader'], 'Validation')
    test_results = trainer.evaluate(data_info['test_loader'], 'Test')
    
    # Plot confusion matrices
    viz_dir = os.path.join(ADVANCED_CONFIG['save_dir'], 'visualizations')
    plot_confusion_matrix(val_results['labels'], val_results['predictions'], 
                         CATEGORIES, viz_dir, 'Validation_Advanced')
    plot_confusion_matrix(test_results['labels'], test_results['predictions'], 
                         CATEGORIES, viz_dir, 'Test_Advanced')
    
    # Save results
    results = {
        'validation': {
            'accuracy': float(val_results['accuracy']),
            'precision': val_results['precision'].tolist(),
            'recall': val_results['recall'].tolist(),
            'f1': val_results['f1'].tolist()
        },
        'test': {
            'accuracy': float(test_results['accuracy']),
            'precision': test_results['precision'].tolist(),
            'recall': test_results['recall'].tolist(),
            'f1': test_results['f1'].tolist()
        },
        'techniques': {
            '1_transfer_learning': {
                'model': 'EfficientNet-B0',
                'pretrained': 'ImageNet',
                'strategy': 'Progressive fine-tuning (freeze then unfreeze)',
                'rationale': 'Efficient architecture, prevents destroying pretrained features'
            },
            '2_mixup_augmentation': {
                'alpha': 0.2,
                'probability': 0.5,
                'rationale': 'Creates synthetic samples, improves generalization'
            }
        }
    }
    
    results_path = os.path.join(ADVANCED_CONFIG['save_dir'], 'evaluation_results_advanced.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✓ Results saved to {results_path}")
    print("\n" + "="*80)
    print("ADVANCED TECHNIQUES TRAINING COMPLETE!")
    print("="*80)
    
    # Print improvement comparison
    print("\n" + "="*80)
    print("ADVANCED TECHNIQUES - KEY IMPROVEMENTS")
    print("="*80)
    print("""
    Technique 1: Progressive Fine-Tuning (EfficientNet-B0)
    ------------------------------------------------------
    ✓ Uses ImageNet-pretrained weights (1.2M images)
    ✓ Phase 1: Train classifier head only (backbone frozen)
    ✓ Phase 2: Fine-tune entire network with very low LR (3e-5)
    ✓ Prevents destroying pretrained features
    ✓ Compound scaling (depth + width + resolution)
    ✓ ~5M parameters (optimal for small datasets)
    ✓ Differential learning rates (head 10x higher than backbone)
    ✓ Increased batch size (32) for better batch norm statistics
    
    Technique 2: Mixup Data Augmentation
    ------------------------------------
    ✓ Creates synthetic training samples
    ✓ Interpolates between examples and labels
    ✓ Improves model robustness and generalization
    ✓ Applied to 50% of batches
    ✓ Alpha=0.2 for moderate mixing
    
    Additional Improvements:
    ✓ Label smoothing (0.1) to prevent overconfidence
    ✓ Reduced dropout (0.2 instead of 0.3)
    ✓ More training epochs (40 frozen + 60 finetune = 100 total)
    ✓ Extended early stopping patience (15 epochs)
    ✓ Larger batch size (32 vs 16) for stable gradients
    
    Why EfficientNet-B0 Instead of ResNet50:
    - More efficient architecture (5M vs 25M parameters)
    - Better performance per parameter
    - Easier to fine-tune on small datasets
    - Less prone to overfitting
    """)
    print("="*80)

if __name__ == "__main__":
    main()
