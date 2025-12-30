import torch
import numpy as np
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
import argparse
import matplotlib.pyplot as plt

from dataset import TriplePointDataset, collate_fn
from model import UNetLite, extract_peaks


def match_points(pred_points, gt_points, tolerance):
    """
    Match predicted points to ground truth using Hungarian algorithm.
    
    Args:
        pred_points: List of (x, y, score) tuples
        gt_points: Tensor of shape [N, 2] with (x, y) coordinates
        tolerance: Maximum distance (pixels) for a valid match
        
    Returns:
        tp: Number of true positives (correct detections)
        fp: Number of false positives (false alarms)
        fn: Number of false negatives (missed detections)
    """
    # Handle edge cases
    n_pred = len(pred_points)
    n_gt = len(gt_points)
    
    if n_pred == 0 and n_gt == 0:
        return 0, 0, 0
    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0
    
    # Build cost matrix (Euclidean distance)
    pred_arr = np.array([[p[0], p[1]] for p in pred_points])
    gt_arr = gt_points.numpy() if isinstance(gt_points, torch.Tensor) else np.array(gt_points)
    
    # Cost matrix: [n_pred, n_gt]
    cost = np.zeros((n_pred, n_gt))
    for i in range(n_pred):
        for j in range(n_gt):
            cost[i, j] = np.sqrt((pred_arr[i, 0] - gt_arr[j, 0])**2 + 
                                  (pred_arr[i, 1] - gt_arr[j, 1])**2)
    
    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(cost)
    
    # Count matches within tolerance
    tp = 0
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < tolerance:
            tp += 1
    
    fp = n_pred - tp
    fn = n_gt - tp
    
    return tp, fp, fn


def evaluate(model_path, data_root, split='test', threshold=0.1, tolerance=5.0, device='cpu'):
    """

    Args:
        model_path: Path to saved model weights
        data_root: Root data directory
        split: 'train' or 'test'
        threshold: Detection threshold for heatmap peaks
        tolerance: Pixel tolerance for matching (default: 5 pixels)
        device: 'cpu' or 'cuda'
        
    Returns:
        dict with precision, recall, f1, and per-sample stats
    """
    # Load model
    model = UNetLite()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Load data
    dataset = TriplePointDataset(data_root, split, sigma=4.0)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
    
    # Accumulate stats
    total_tp = 0
    total_fp = 0
    total_fn = 0
    
    per_sample_stats = []
    
    print(f"Evaluating on {len(dataset)} samples...")
    print(f"Threshold: {threshold}, Tolerance: {tolerance}px")
    print("-" * 50)
    
    with torch.no_grad():
        for i, (images, heatmaps, gt_points_list) in enumerate(loader):
            images = images.to(device)
            
            # Predict
            pred_heatmap = torch.sigmoid(model(images))
            
            # Extract peaks
            pred_points = extract_peaks(
                pred_heatmap[0, 0], 
                threshold=threshold, 
                nms_radius=15
            )
            
            # Ground truth
            gt_points = gt_points_list[0]
            
            # Match and count
            tp, fp, fn = match_points(pred_points, gt_points, tolerance)
            
            total_tp += tp
            total_fp += fp
            total_fn += fn
            
            # Per-sample stats
            n_pred = len(pred_points)
            n_gt = len(gt_points)
            
            per_sample_stats.append({
                'sample': i,
                'n_pred': n_pred,
                'n_gt': n_gt,
                'tp': tp,
                'fp': fp,
                'fn': fn
            })
            
            print(f"  Sample {i+1}: pred={n_pred}, gt={n_gt}, TP={tp}, FP={fp}, FN={fn}")
    
    # Compute overall metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    print("-" * 50)
    print(f"Total: TP={total_tp}, FP={total_fp}, FN={total_fn}")
    print(f"\nPrecision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    
    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': total_tp,
        'fp': total_fp,
        'fn': total_fn,
        'per_sample': per_sample_stats
    }


def visualize_evaluation(model_path, data_root, split='test', threshold=0.3, n_samples=4, device='cpu'):
    """
    Visualize predictions vs ground truth for a few samples.
    """
    # Load model
    model = UNetLite()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # Load data
    dataset = TriplePointDataset(data_root, split, sigma=4.0)
    
    n_samples = min(n_samples, len(dataset))
    fig, axes = plt.subplots(n_samples, 3, figsize=(15, 5 * n_samples))
    
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    with torch.no_grad():
        for i in range(n_samples):
            image, heatmap, gt_points = dataset[i]
            
            # Predict
            pred_heatmap = torch.sigmoid(model(image.unsqueeze(0).to(device)))
            pred_points = extract_peaks(pred_heatmap[0, 0], threshold=threshold)
            
            # Plot image with ground truth
            axes[i, 0].imshow(image[0].numpy(), cmap='gray')
            for x, y in gt_points:
                axes[i, 0].plot(x, y, 'go', markersize=10, markerfacecolor='none', markeredgewidth=2)
            axes[i, 0].set_title(f'Ground Truth ({len(gt_points)} points)')
            axes[i, 0].axis('off')
            
            # Plot predicted heatmap
            axes[i, 1].imshow(pred_heatmap[0, 0].cpu().numpy(), cmap='hot')
            axes[i, 1].set_title('Predicted Heatmap')
            axes[i, 1].axis('off')
            
            # Plot image with predictions
            axes[i, 2].imshow(image[0].numpy(), cmap='gray')
            for x, y, score in pred_points:
                axes[i, 2].plot(x, y, 'r+', markersize=10, markeredgewidth=2)
            axes[i, 2].set_title(f'Predictions ({len(pred_points)} points)')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('evaluation_samples.png', dpi=100)
    plt.close()
    print(f"\nVisualization saved to: evaluation_samples.png")


def main():
    parser = argparse.ArgumentParser(description='Evaluate triple point detection model')
    parser.add_argument('--model', type=str, default='best_model.pt', help='Path to model weights')
    parser.add_argument('--data', type=str, default='data', help='Data root directory')
    parser.add_argument('--split', type=str, default='test', help='Dataset split to evaluate')
    parser.add_argument('--threshold', type=float, default=0.3, help='Detection threshold')
    parser.add_argument('--tolerance', type=float, default=5.0, help='Matching tolerance in pixels')
    parser.add_argument('--visualize', action='store_true', help='Generate visualization')
    args = parser.parse_args()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("=" * 50)
    print("Triple Point Detection Evaluation")
    print("=" * 50)
    print(f"\nModel: {args.model}")
    print(f"Device: {device}")
    print()
    
    # Run evaluation
    results = evaluate(
        model_path=args.model,
        data_root=args.data,
        split=args.split,
        threshold=args.threshold,
        tolerance=args.tolerance,
        device=device
    )
    
    # Visualize if requested
    if args.visualize:
        visualize_evaluation(
            model_path=args.model,
            data_root=args.data,
            split=args.split,
            threshold=args.threshold,
            device=device
        )


if __name__ == "__main__":
    main()