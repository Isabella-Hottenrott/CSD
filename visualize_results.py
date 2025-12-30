# visualize_results.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from dataset import TriplePointDataset
from model import UNetLite, extract_peaks
from scipy.optimize import linear_sum_assignment
import os

# Create output directory
os.makedirs('visualizations', exist_ok=True)

# Load model
model = UNetLite()
model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
model.eval()

# Load dataset
dataset = TriplePointDataset('data', 'test', sigma=2.0)
print(f"Loaded {len(dataset)} test samples")


def match_points(pred_points, gt_points, tolerance=5.0):
    """Match predictions to ground truth, return TP, FP, FN indices"""
    if len(pred_points) == 0:
        return [], [], list(range(len(gt_points)))
    if len(gt_points) == 0:
        return [], list(range(len(pred_points))), []
    
    pred_arr = np.array([[p[0], p[1]] for p in pred_points])
    gt_arr = gt_points.numpy() if torch.is_tensor(gt_points) else np.array(gt_points)
    
    cost = np.zeros((len(pred_arr), len(gt_arr)))
    for i in range(len(pred_arr)):
        for j in range(len(gt_arr)):
            cost[i, j] = np.sqrt((pred_arr[i, 0] - gt_arr[j, 0])**2 + 
                                  (pred_arr[i, 1] - gt_arr[j, 1])**2)
    
    row_ind, col_ind = linear_sum_assignment(cost)
    
    tp_pred, tp_gt = [], []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] < tolerance:
            tp_pred.append(r)
            tp_gt.append(c)
    
    fp = [i for i in range(len(pred_arr)) if i not in tp_pred]
    fn = [i for i in range(len(gt_arr)) if i not in tp_gt]
    
    return tp_gt, fp, fn


# =============================================================================
# 1. SAMPLE PREDICTIONS GRID (3x3)
# =============================================================================
print("Creating sample predictions grid...")
fig, axes = plt.subplots(3, 3, figsize=(15, 15))
axes = axes.flatten()

for idx in range(9):
    image, target, gt_points = dataset[idx]
    
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0)))
    
    pred_points = extract_peaks(pred[0, 0], threshold=0.2, nms_radius=8)
    tp_gt, fp, fn = match_points(pred_points, gt_points)
    
    axes[idx].imshow(image[0], cmap='gray')
    
    # Plot GT points
    for i, (x, y) in enumerate(gt_points):
        if i in tp_gt:
            axes[idx].plot(x, y, 'go', markersize=10, markerfacecolor='none', markeredgewidth=2)
        else:
            axes[idx].plot(x, y, 'ro', markersize=10, markerfacecolor='none', markeredgewidth=2)
    
    # Plot predictions
    for i, (x, y, score) in enumerate(pred_points):
        if i in fp:
            axes[idx].plot(x, y, 'rx', markersize=8, markeredgewidth=2)
    
    axes[idx].set_title(f'Sample {idx+1}: TP={len(tp_gt)}, FP={len(fp)}, FN={len(fn)}')
    axes[idx].axis('off')

plt.suptitle('Sample Predictions\nGreen=TP, Red circle=FN, Red X=FP', fontsize=14)
plt.tight_layout()
plt.savefig('visualizations/sample_predictions.png', dpi=150)
plt.close()
print("Saved sample_predictions.png")


# =============================================================================
# 2. PIPELINE VISUALIZATION
# =============================================================================
print("Creating pipeline visualization...")
image, target, gt_points = dataset[0]

with torch.no_grad():
    pred = torch.sigmoid(model(image.unsqueeze(0)))

pred_points = extract_peaks(pred[0, 0], threshold=0.2, nms_radius=8)

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# Input image
axes[0].imshow(image[0], cmap='gray')
axes[0].set_title('1. Input CSD', fontsize=12)
axes[0].axis('off')

# Target heatmap
axes[1].imshow(target[0], cmap='hot')
axes[1].set_title('2. Target Heatmap', fontsize=12)
axes[1].axis('off')

# Predicted heatmap
axes[2].imshow(pred[0, 0], cmap='hot')
axes[2].set_title('3. Predicted Heatmap', fontsize=12)
axes[2].axis('off')

# Final output
axes[3].imshow(image[0], cmap='gray')
for x, y in gt_points:
    axes[3].plot(x, y, 'go', markersize=12, markerfacecolor='none', markeredgewidth=2, label='GT')
for x, y, score in pred_points:
    axes[3].plot(x, y, 'r+', markersize=10, markeredgewidth=2, label='Pred')
axes[3].set_title('4. Detected Points\n(Green=GT, Red=Pred)', fontsize=12)
axes[3].axis('off')

plt.suptitle('Triple Point Detection Pipeline', fontsize=14)
plt.tight_layout()
plt.savefig('visualizations/pipeline.png', dpi=150)
plt.close()
print("Saved pipeline.png")


# =============================================================================
# 3. THRESHOLD SWEEP (Precision/Recall/F1 vs Threshold)
# =============================================================================
print("Creating threshold sweep plot...")
thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
precisions, recalls, f1s = [], [], []

for thresh in thresholds:
    total_tp, total_fp, total_fn = 0, 0, 0
    
    for idx in range(len(dataset)):
        image, target, gt_points = dataset[idx]
        
        with torch.no_grad():
            pred = torch.sigmoid(model(image.unsqueeze(0)))
        
        pred_points = extract_peaks(pred[0, 0], threshold=thresh, nms_radius=8)
        tp_gt, fp, fn = match_points(pred_points, gt_points)
        
        total_tp += len(tp_gt)
        total_fp += len(fp)
        total_fn += len(fn)
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    precisions.append(precision)
    recalls.append(recall)
    f1s.append(f1)
    print(f"  Threshold {thresh}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")

plt.figure(figsize=(10, 6))
plt.plot(thresholds, precisions, 'b-o', label='Precision', linewidth=2)
plt.plot(thresholds, recalls, 'g-o', label='Recall', linewidth=2)
plt.plot(thresholds, f1s, 'r-o', label='F1 Score', linewidth=2)
plt.xlabel('Threshold', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title('Precision, Recall, F1 vs Threshold', fontsize=14)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.ylim([0, 1.05])
plt.savefig('visualizations/threshold_sweep.png', dpi=150)
plt.close()
print("Saved threshold_sweep.png")


# =============================================================================
# 4. HEATMAP COMPARISON (Target vs Predicted)
# =============================================================================
print("Creating heatmap comparison...")
fig, axes = plt.subplots(2, 4, figsize=(20, 10))

for idx in range(4):
    image, target, gt_points = dataset[idx]
    
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0)))
    
    axes[0, idx].imshow(target[0], cmap='hot')
    axes[0, idx].set_title(f'Sample {idx+1} Target')
    axes[0, idx].axis('off')
    
    axes[1, idx].imshow(pred[0, 0], cmap='hot')
    axes[1, idx].set_title(f'Sample {idx+1} Predicted')
    axes[1, idx].axis('off')

plt.suptitle('Target vs Predicted Heatmaps', fontsize=14)
plt.tight_layout()
plt.savefig('visualizations/heatmap_comparison.png', dpi=150)
plt.close()
print("Saved heatmap_comparison.png")


# =============================================================================
# 5. PERFORMANCE DISTRIBUTION (Histogram of per-sample F1)
# =============================================================================
print("Creating performance distribution...")
sample_f1s = []
sample_tps = []
sample_fps = []
sample_fns = []

for idx in range(len(dataset)):
    image, target, gt_points = dataset[idx]
    
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0)))
    
    pred_points = extract_peaks(pred[0, 0], threshold=0.2, nms_radius=8)
    tp_gt, fp, fn = match_points(pred_points, gt_points)
    
    tp, fp_count, fn_count = len(tp_gt), len(fp), len(fn)
    sample_tps.append(tp)
    sample_fps.append(fp_count)
    sample_fns.append(fn_count)
    
    precision = tp / (tp + fp_count) if (tp + fp_count) > 0 else 0
    recall = tp / (tp + fn_count) if (tp + fn_count) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    sample_f1s.append(f1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(sample_f1s, bins=20, edgecolor='black', alpha=0.7)
axes[0].axvline(np.mean(sample_f1s), color='r', linestyle='--', label=f'Mean: {np.mean(sample_f1s):.3f}')
axes[0].set_xlabel('F1 Score', fontsize=12)
axes[0].set_ylabel('Count', fontsize=12)
axes[0].set_title('Per-Sample F1 Distribution', fontsize=14)
axes[0].legend()

axes[1].bar(['TP', 'FP', 'FN'], [sum(sample_tps), sum(sample_fps), sum(sample_fns)], 
            color=['green', 'red', 'orange'], alpha=0.7, edgecolor='black')
axes[1].set_ylabel('Total Count', fontsize=12)
axes[1].set_title('Overall TP/FP/FN', fontsize=14)

plt.tight_layout()
plt.savefig('visualizations/performance_distribution.png', dpi=150)
plt.close()
print("Saved performance_distribution.png")


# =============================================================================
# 6. BEST AND WORST SAMPLES
# =============================================================================
print("Creating best/worst samples comparison...")
sorted_indices = np.argsort(sample_f1s)
worst_3 = sorted_indices[:3]
best_3 = sorted_indices[-3:]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Worst 3
for i, idx in enumerate(worst_3):
    image, target, gt_points = dataset[idx]
    
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0)))
    
    pred_points = extract_peaks(pred[0, 0], threshold=0.2, nms_radius=8)
    tp_gt, fp, fn = match_points(pred_points, gt_points)
    
    axes[0, i].imshow(image[0], cmap='gray')
    for j, (x, y) in enumerate(gt_points):
        color = 'go' if j in tp_gt else 'ro'
        axes[0, i].plot(x, y, color, markersize=10, markerfacecolor='none', markeredgewidth=2)
    for j, (x, y, score) in enumerate(pred_points):
        if j in fp:
            axes[0, i].plot(x, y, 'rx', markersize=8, markeredgewidth=2)
    axes[0, i].set_title(f'Worst #{i+1} (F1={sample_f1s[idx]:.2f})')
    axes[0, i].axis('off')

# Best 3
for i, idx in enumerate(best_3):
    image, target, gt_points = dataset[idx]
    
    with torch.no_grad():
        pred = torch.sigmoid(model(image.unsqueeze(0)))
    
    pred_points = extract_peaks(pred[0, 0], threshold=0.2, nms_radius=8)
    tp_gt, fp, fn = match_points(pred_points, gt_points)
    
    axes[1, i].imshow(image[0], cmap='gray')
    for j, (x, y) in enumerate(gt_points):
        color = 'go' if j in tp_gt else 'ro'
        axes[1, i].plot(x, y, color, markersize=10, markerfacecolor='none', markeredgewidth=2)
    for j, (x, y, score) in enumerate(pred_points):
        if j in fp:
            axes[1, i].plot(x, y, 'rx', markersize=8, markeredgewidth=2)
    axes[1, i].set_title(f'Best #{i+1} (F1={sample_f1s[idx]:.2f})')
    axes[1, i].axis('off')

plt.suptitle('Worst (top) vs Best (bottom) Performing Samples', fontsize=14)
plt.tight_layout()
plt.savefig('visualizations/best_worst_samples.png', dpi=150)
plt.close()
print("Saved best_worst_samples.png")


print("\n" + "="*50)
print("All visualizations saved to 'visualizations/' folder:")
print("  1. sample_predictions.png")
print("  2. pipeline.png")
print("  3. threshold_sweep.png")
print("  4. heatmap_comparison.png")
print("  5. performance_distribution.png")
print("  6. best_worst_samples.png")
print("="*50)