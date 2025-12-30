import numpy as np
import matplotlib.pyplot as plt
import json
import os
from qarray import DotArray
from PIL import Image
import numpy as np

# === CONFIGURATION ===
RAW_DIR = 'data/raw'
TRAIN_DIR = 'data/train'
TEST_DIR = 'data/test'
TRAIN_SPLIT = 0.8  # 80% train, 20% test

# Voltage sweep settings
X_MIN, X_MAX = -2.5, 2.5
Y_MIN, Y_MAX = -2, 1.7
RES = 128

# === FUNCTIONS ===
def find_triple_points(charge_states, cluster_radius=8):
    H, W, n_dots = charge_states.shape
    raw_points = []
    
    def to_tuple(arr):
        return tuple(arr.astype(int))
    
    for y in range(1, H - 1):
        for x in range(1, W - 1):
            neighbors = set()
            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    state = to_tuple(charge_states[y + dy, x + dx])
                    neighbors.add(state)
            
            if len(neighbors) >= 3:
                raw_points.append((x, y))
    
    if not raw_points:
        return []
    
    points = np.array(raw_points)
    clustered = []
    used = np.zeros(len(points), dtype=bool)
    
    for i in range(len(points)):
        if used[i]:
            continue
        dists = np.sqrt(np.sum((points - points[i])**2, axis=1))
        cluster_mask = dists < cluster_radius
        cluster_points = points[cluster_mask]
        centroid = cluster_points.mean(axis=0)
        clustered.append((float(centroid[0]), float(centroid[1])))
        used[cluster_mask] = True
    
    return clustered

def process_sample(sample_dir, output_dir, sample_id):
    """Process one sample: load arrays, generate CSD, find triple points, save."""
    
    # Load capacitance matrices
    Cdd = np.load(f'{sample_dir}/Cdd.npy')
    Cgd = np.load(f'{sample_dir}/Cgd.npy')
    
    # Run QArray
    model = DotArray(cdd=Cdd, cgd=Cgd)
    n_open = model.do2d_open(
        x_gate='P1', x_min=X_MIN, x_max=X_MAX, x_res=RES,
        y_gate='P2', y_min=Y_MIN, y_max=Y_MAX, y_res=RES
    )
    
    # Find triple points
    triple_points = find_triple_points(n_open, cluster_radius=8)
    triple_points = [(x, RES - 1 - y) for (x, y) in triple_points]
    
    # Create image (gradient to show transitions)
    charge_sum = np.sum(n_open, axis=2)
    grad_x = np.abs(np.diff(charge_sum, axis=1, prepend=charge_sum[:, :1]))
    grad_y = np.abs(np.diff(charge_sum, axis=0, prepend=charge_sum[:1, :]))
    edge_image = grad_x + grad_y
    

# Normalize and save directly at actual resolution
    edge_image_uint8 = (edge_image / edge_image.max() * 255).astype(np.uint8)
    edge_image_uint8 = np.flipud(edge_image_uint8)  # Flip vertically
    img = Image.fromarray(edge_image_uint8)
    img.save(f'{output_dir}/images/{sample_id}.png')
    
    # Save labels
    labels = {
        'image_info': {
            'filename': f'{sample_id}.png',
            'width': RES,
            'height': RES
        },
        'triple_points': [{'x': x, 'y': y} for x, y in triple_points],
        'voltage_range': {
            'x_min': X_MIN, 'x_max': X_MAX,
            'y_min': Y_MIN, 'y_max': Y_MAX
        },
        'source': sample_dir
    }
    
    with open(f'{output_dir}/labels/{sample_id}.json', 'w') as f:
        json.dump(labels, f, indent=2)
    
    return len(triple_points)

# === PROCESS ALL SAMPLES ===
sample_dirs = sorted([d for d in os.listdir(RAW_DIR) if os.path.isdir(f'{RAW_DIR}/{d}')])
n_train = int(len(sample_dirs) * TRAIN_SPLIT)

print(f"Found {len(sample_dirs)} samples")
print(f"Train: {n_train}, Test: {len(sample_dirs) - n_train}")

for i, sample_name in enumerate(sample_dirs):
    sample_dir = f'{RAW_DIR}/{sample_name}'
    
    # Assign to train or test
    if i < n_train:
        output_dir = TRAIN_DIR
        split = 'train'
    else:
        output_dir = TEST_DIR
        split = 'test'
    
    sample_id = f'{i+1:03d}'
    n_points = process_sample(sample_dir, output_dir, sample_id)
    print(f"  [{split}] {sample_id}: {n_points} triple points")

print("Done!")
