import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image
import json
import os


class TriplePointDataset(Dataset):
    """
    Dataset for loading CSD images and triple point labels.
    
    For each sample, returns:
        - image: [1, H, W] float tensor, normalized to [0, 1]
        - heatmap: [1, H, W] float tensor, Gaussian peaks at triple points
        - points: [N, 2] float tensor, (x, y) pixel coordinates
    
    The heatmap is the training target. The model learns to predict
    this heatmap, and we extract triple points by finding peaks.
    """
    
    def __init__(self, root, split='train', sigma=2.0):
        """
        Args:
            root: Root data directory (contains train/test subdirs)
            split: 'train' or 'test'
            sigma: Gaussian standard deviation for heatmap targets (pixels)
                   Larger sigma = bigger blobs = easier to learn but less precise
                   Smaller sigma = tighter blobs = harder to learn but more precise
        """
        self.image_dir = os.path.join(root, split, 'images')
        self.label_dir = os.path.join(root, split, 'labels')
        self.sigma = sigma
        
        # Get list of samples by finding all JSON files
        self.samples = sorted([
            f.replace('.json', '') 
            for f in os.listdir(self.label_dir) 
            if f.endswith('.json')
        ])
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {self.label_dir}")
        
        print(f"TriplePointDataset: Loaded {len(self.samples)} samples from '{split}'")
    
    def __len__(self):
        """Return total number of samples."""
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Load one sample.
        
        Args:
            idx: Sample index
            
        Returns:
            image: [1, H, W] tensor
            heatmap: [1, H, W] tensor
            points: [N, 2] tensor
        """
        name = self.samples[idx]
        
        # --- Load image ---
        img_path = os.path.join(self.image_dir, f"{name}.png")
        img = Image.open(img_path).convert('L')  # Convert to grayscale
        img = np.array(img, dtype=np.float32)
        H, W = img.shape
        
        # Normalize to [0, 1]
        img = img / 255.0
        
        # Convert to tensor [1, H, W]
        img_tensor = torch.from_numpy(img).unsqueeze(0)
        
        # --- Load labels ---
        label_path = os.path.join(self.label_dir, f"{name}.json")
        with open(label_path, 'r') as f:
            labels = json.load(f)
        
        # Extract points as [N, 2] tensor
        if len(labels['triple_points']) > 0:
            points = torch.tensor(
                [[p['x'], p['y']] for p in labels['triple_points']],
                dtype=torch.float32
            )
        else:
            points = torch.zeros((0, 2), dtype=torch.float32)
        
        # --- Build target heatmap ---
        heatmap = self._build_heatmap(points, H, W)
        
        return img_tensor, heatmap, points
    
    def _build_heatmap(self, points, H, W):
        """
        Create target heatmap with Gaussian blobs at each triple point.
        
        We use max-blending (not sum) so overlapping Gaussians don't
        create values > 1. This keeps the target in [0, 1] range.
        
        Args:
            points: [N, 2] tensor of (x, y) coordinates
            H, W: Image dimensions
            
        Returns:
            [1, H, W] tensor with values in [0, 1]
        """
        heatmap = torch.zeros(1, H, W, dtype=torch.float32)
        
        if len(points) == 0:
            return heatmap
        
        # Create coordinate grids
        # Y is rows (0 to H-1), X is columns (0 to W-1)
        Y, X = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing='ij'
        )
        
        # Add Gaussian for each point
        for i in range(len(points)):
            x, y = points[i]
            
            # Gaussian: exp(-((X-x)^2 + (Y-y)^2) / (2*sigma^2))
            gaussian = torch.exp(-((X - x)**2 + (Y - y)**2) / (2 * self.sigma**2))
            
            # Max blend (not sum) to keep values in [0, 1]
            heatmap[0] = torch.maximum(heatmap[0], gaussian)
        
        return heatmap


def collate_fn(batch):
    """
    Custom collate function for DataLoader.
    
    Needed because each sample has a different number of triple points,
    so we can't stack the 'points' tensors into a single tensor.
    
    Args:
        batch: List of (image, heatmap, points) tuples
        
    Returns:
        images: [B, 1, H, W] tensor (stacked)
        heatmaps: [B, 1, H, W] tensor (stacked)
        points_list: List of [N_i, 2] tensors (variable length)
    """
    images = torch.stack([item[0] for item in batch])
    heatmaps = torch.stack([item[1] for item in batch])
    points_list = [item[2] for item in batch]  # Keep as list
    
    return images, heatmaps, points_list
