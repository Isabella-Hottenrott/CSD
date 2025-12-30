import torch
import torch.nn as nn
import torch.nn.functional as F


def focal_loss(pred, target, gamma=2.0, beta=4.0):
    """
    Focal loss for heatmap regression (CenterNet-style).
    
    This loss has two parts:
    1. Positive loss: for pixels where target = 1 (triple point centers)
       - Penalizes when prediction is low
       - Weight: (1 - pred)^gamma — focuses on hard positives
       
    2. Negative loss: for pixels where target < 1 (background)
       - Penalizes when prediction is high (false positives)
       - Weight: (1 - target)^beta — reduces penalty near peaks
       - Weight: pred^gamma — ignores easy negatives
    
    Args:
        pred: [B, 1, H, W] predicted heatmap logits (before sigmoid)
        target: [B, 1, H, W] target heatmap (Gaussian peaks, values in [0,1])
        gamma: Focusing parameter for hard examples (default: 2.0)
        beta: Penalty reduction for near-peak pixels (default: 4.0)
        
    Returns:
        Scalar loss value
    """
    # Apply sigmoid to get probabilities
    pred = torch.sigmoid(pred)
    
    # Clamp for numerical stability
    pred = torch.clamp(pred, min=1e-6, max=1 - 1e-6)
    
    # Positive samples: target == 1 (peak centers)
    pos_mask = target.eq(1).float()
    
    # Negative samples: target < 1 (everything else)
    neg_mask = target.lt(1).float()
    
    # Positive loss: -((1 - pred)^gamma) * log(pred)
    # High penalty when pred is low at peak locations
    pos_loss = -torch.pow(1 - pred, gamma) * torch.log(pred) * pos_mask
    
    # Negative loss: -((1 - target)^beta) * (pred^gamma) * log(1 - pred)
    # - (1 - target)^beta: reduces penalty near peaks (where target is high but not 1)
    # - pred^gamma: reduces penalty for easy negatives (where pred is already low)
    neg_weight = torch.pow(1 - target, beta)
    neg_loss = -neg_weight * torch.pow(pred, gamma) * torch.log(1 - pred) * neg_mask
    
    # Normalize by number of positive pixels
    num_pos = pos_mask.sum()
    
    if num_pos == 0:
        # No positive samples in batch — only compute negative loss
        loss = neg_loss.sum()
    else:
        loss = (pos_loss.sum() + neg_loss.sum()) / num_pos
    
    return loss


class FocalLoss(nn.Module):
    """
    Focal loss as a PyTorch module (alternative interface).
    
    Usage:
        criterion = FocalLoss(gamma=2.0, beta=4.0)
        loss = criterion(pred, target)
    """
    
    def __init__(self, gamma=2.0, beta=4.0):
        super().__init__()
        self.gamma = gamma
        self.beta = beta
    
    def forward(self, pred, target):
        return focal_loss(pred, target, self.gamma, self.beta)
