"""
Phase 2 Task 2.2 & 2.3: Training Strategy and Model Evaluation
Deep Learning OEL Project - PCB Defect Detection

This script implements:
- Complete training loop from scratch
- Loss function and optimizer selection
- Learning rate scheduling
- Early stopping mechanism
- Real-time training visualization
- Comprehensive model evaluation
- Confusion matrix and error analysis
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import time
from tqdm import tqdm
import json

# Import custom modules
from phase1_preprocessing import create_dataloaders, CONFIG, CATEGORIES
from phase2_architecture import create_model

class EarlyStopping:
    """
    Early Stopping to prevent overfitting
    
    Monitors validation loss and stops training when it stops improving
    """
    def __init__(self, patience=7, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        
    def __call__(self, val_loss, model, path):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, path)
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0
            
    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        torch.save(model.state_dict(), path)
        self.val_loss_min = val_loss

class Trainer:
    """
    Complete training pipeline for PCB Defect Classification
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
        
        # Loss function (CrossEntropyLoss for multi-class classification)
        self.criterion = nn.CrossEntropyLoss()
        
        # Optimizer (Adam with weight decay for regularization)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Learning rate scheduler (reduce LR when validation loss plateaus)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-6
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config['patience'],
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training')
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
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
    
    def train(self, num_epochs):
        """Complete training loop"""
        print("="*80)
        print("STARTING TRAINING")
        print("="*80)
        print(f"Device: {self.device}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Batch size: {self.config['batch_size']}")
        print(f"Learning rate: {self.config['learning_rate']}")
        print(f"Weight decay: {self.config['weight_decay']}")
        print("="*80)
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            print(f"\nEpoch [{epoch+1}/{num_epochs}]")
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate()
            
            # Update learning rate
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Print statistics
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Early stopping
            model_path = os.path.join(self.config['save_dir'], 'best_model.pth')
            self.early_stopping(val_loss, self.model, model_path)
            
            if self.early_stopping.early_stop:
                print("\nEarly stopping triggered!")
                break
        
        # Training complete
        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time//60:.0f}m {total_time%60:.0f}s")
        
        # Save training history
        history_path = os.path.join(self.config['save_dir'], 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        
        return self.history
    
    def evaluate(self, loader, loader_name='Test'):
        """
        Comprehensive model evaluation
        
        Returns:
            Dictionary containing all evaluation metrics
        """
        print(f"\n{'='*80}")
        print(f"EVALUATING ON {loader_name.upper()} SET")
        print('='*80)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in tqdm(loader, desc=f'Evaluating {loader_name}'):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average=None, labels=range(len(CATEGORIES))
        )
        
        # Per-class metrics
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
            'probabilities': all_probs,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

def plot_training_history(history, save_dir):
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Learning rate plot
    axes[1, 0].plot(epochs, history['learning_rates'], 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(alpha=0.3)
    
    # Overfitting analysis
    gap = np.array(history['train_acc']) - np.array(history['val_acc'])
    axes[1, 1].plot(epochs, gap, 'purple', linewidth=2)
    axes[1, 1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Train Acc - Val Acc (%)', fontsize=12)
    axes[1, 1].set_title('Overfitting Analysis', fontsize=14, fontweight='bold')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved training curves")
    plt.close()

def plot_confusion_matrix(labels, predictions, class_names, save_dir, dataset_name='Test'):
    """Plot confusion matrix"""
    cm = confusion_matrix(labels, predictions)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {dataset_name} Set', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'confusion_matrix_{dataset_name.lower()}.png'), 
                dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix for {dataset_name} set")
    plt.close()

def main():
    """Main training and evaluation pipeline"""
    
    # Configuration
    TRAIN_CONFIG = {
        'batch_size': CONFIG['batch_size'],
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'num_epochs': 50,
        'patience': 10,
        'save_dir': r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\models"
    }
    
    os.makedirs(TRAIN_CONFIG['save_dir'], exist_ok=True)
    os.makedirs(os.path.join(TRAIN_CONFIG['save_dir'], 'visualizations'), exist_ok=True)
    
    # Create dataloaders
    print("Creating dataloaders...")
    data_info = create_dataloaders(CONFIG)
    
    # Create model
    print("\nCreating model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(num_classes=6, device=device)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=data_info['train_loader'],
        val_loader=data_info['val_loader'],
        test_loader=data_info['test_loader'],
        config=TRAIN_CONFIG
    )
    
    # Train model
    history = trainer.train(TRAIN_CONFIG['num_epochs'])
    
    # Plot training history
    plot_training_history(history, os.path.join(TRAIN_CONFIG['save_dir'], 'visualizations'))
    
    # Load best model
    best_model_path = os.path.join(TRAIN_CONFIG['save_dir'], 'best_model.pth')
    model.load_state_dict(torch.load(best_model_path))
    print(f"\n✓ Loaded best model from {best_model_path}")
    
    # Evaluate on validation and test sets
    val_results = trainer.evaluate(data_info['val_loader'], 'Validation')
    test_results = trainer.evaluate(data_info['test_loader'], 'Test')
    
    # Plot confusion matrices
    viz_dir = os.path.join(TRAIN_CONFIG['save_dir'], 'visualizations')
    plot_confusion_matrix(val_results['labels'], val_results['predictions'], 
                         CATEGORIES, viz_dir, 'Validation')
    plot_confusion_matrix(test_results['labels'], test_results['predictions'], 
                         CATEGORIES, viz_dir, 'Test')
    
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
        }
    }
    
    results_path = os.path.join(TRAIN_CONFIG['save_dir'], 'evaluation_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"\n✓ Results saved to {results_path}")
    print("\n" + "="*80)
    print("TRAINING AND EVALUATION COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()
