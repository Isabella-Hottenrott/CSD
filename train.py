import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
import matplotlib.pyplot as plt
import time
import os

from dataset import TriplePointDataset, collate_fn
from model import UNetLite
from loss import focal_loss


# === CONFIGURATION ===
CONFIG = {
    # Data
    'data_root': 'data',
    'sigma': 2.0,           # Gaussian sigma for heatmap targets
    
    # Training
    'epochs': 30,
    'batch_size': 16,        # Reduce if out of memory
    'learning_rate': 1e-3,
    'weight_decay': 1e-4,   # L2 regularization
    
    # Output
    'save_path': 'best_model.pt',
}


def train_one_epoch(model, loader, optimizer, device):
    """Train for one epoch, return average loss."""
    model.train()
    total_loss = 0
    
    for images, heatmaps, _ in loader:
        images = images.to(device)
        heatmaps = heatmaps.to(device)
        
        # Forward pass
        pred = model(images)
        loss = focal_loss(pred, heatmaps)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def validate(model, loader, device):
    """Validate model, return average loss."""
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for images, heatmaps, _ in loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            
            pred = model(images)
            loss = focal_loss(pred, heatmaps)
            
            total_loss += loss.item()
    
    return total_loss / len(loader)


def main():
    print("=" * 50)
    print("Triple Point Detection Training")
    print("=" * 50)
    
    # --- Device ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # --- Data ---
    print(f"\nLoading data from '{CONFIG['data_root']}'...")
    
    train_dataset = TriplePointDataset(
        CONFIG['data_root'], 'train', sigma=CONFIG['sigma']
    )
    test_dataset = TriplePointDataset(
        CONFIG['data_root'], 'test', sigma=CONFIG['sigma']
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=True, 
        collate_fn=collate_fn,
        num_workers=4
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=CONFIG['batch_size'], 
        shuffle=False, 
        collate_fn=collate_fn
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    # --- Model ---
    print(f"\nCreating model...")
    model = UNetLite().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")
    
    # --- Optimizer ---
    optimizer = Adam(
        model.parameters(), 
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # --- Training Loop ---
    print(f"\nStarting training for {CONFIG['epochs']} epochs...")
    print("-" * 50)
    
    train_losses = []
    test_losses = []
    best_loss = float('inf')
    
    start_time = time.time()
    
    for epoch in range(1, CONFIG['epochs'] + 1):
        epoch_start = time.time()
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        train_losses.append(train_loss)
        
        # Validate
        test_loss = validate(model, test_loader, device)
        test_losses.append(test_loss)
        
        epoch_time = time.time() - epoch_start
        
        # Save best model
        if test_loss < best_loss:
            best_loss = test_loss
            torch.save(model.state_dict(), CONFIG['save_path'])
            marker = " ← saved"
        else:
            marker = ""
        
        # Print progress
        print(f"Epoch {epoch:3d}/{CONFIG['epochs']} | "
              f"Train: {train_loss:.4f} | "
              f"Test: {test_loss:.4f} | "
              f"Time: {epoch_time:.1f}s{marker}")
    
    total_time = time.time() - start_time
    print("-" * 50)
    print(f"Training complete in {total_time/60:.1f} minutes")
    print(f"Best test loss: {best_loss:.4f}")
    print(f"Model saved to: {CONFIG['save_path']}")
    
    # --- Plot Training Curve ---
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Focal Loss')
    plt.title('Training Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('training_curve.png', dpi=100)
    plt.close()
    print(f"Training curve saved to: training_curve.png")

