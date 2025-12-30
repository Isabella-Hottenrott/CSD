import numpy as np
import os

# === CONFIGURATION ===
RAW_DIR = 'data/raw'
N_SAMPLES = 500

# === GENERATE SAMPLES ===
for i in range(1, N_SAMPLES + 1):
    sample_dir = f'{RAW_DIR}/{i:03d}'
    os.makedirs(sample_dir, exist_ok=True)
    
    # Generate Cdd in Maxwell format:
    # - Positive diagonal (self-capacitance)
    # - Negative off-diagonal (mutual capacitance)
    # - Must be positive definite
    
    # Random coupling strengths
    nn = np.random.uniform(0.15, 0.25)    # nearest neighbor
    nnn = np.random.uniform(0.03, 0.08)   # next-nearest
    far = np.random.uniform(0.005, 0.02)  # far
    
    # Off-diagonal (negative in Maxwell format)
    off_diag = np.array([
        [0., -nn, -nnn, -far],
        [-nn, 0., -nn, -nnn],
        [-nnn, -nn, 0., -nn],
        [-far, -nnn, -nn, 0.]
    ])
    
    # Add small random variation
    noise = np.random.uniform(-0.02, 0.02, (4, 4))
    noise = (noise + noise.T) / 2
    np.fill_diagonal(noise, 0)
    off_diag = off_diag + noise
    
    # Diagonal must be large enough for positive definiteness
    # Rule: diagonal > sum of absolute off-diagonal in each row
    row_sums = np.sum(np.abs(off_diag), axis=1)
    diag_values = row_sums + np.random.uniform(0.8, 1.2, 4)
    
    Cdd = off_diag.copy()
    np.fill_diagonal(Cdd, diag_values)
    
    # Verify positive definite
    eigvals = np.linalg.eigvals(Cdd)
    if not np.all(eigvals > 0):
        print(f"Warning: {i:03d} not positive definite, adjusting...")
        np.fill_diagonal(Cdd, diag_values + 0.5)
    
    # Generate Cgd (gate-to-dot capacitance)
    diag = np.random.uniform(0.8, 1.2, 4)
    cross = np.random.uniform(0, 0.15, (4, 4))
    Cgd = np.diag(diag) + cross * (1 - np.eye(4))
    
    # Save
    np.save(f'{sample_dir}/Cdd.npy', Cdd)
    np.save(f'{sample_dir}/Cgd.npy', Cgd)
    
    print(f"{i:03d}: diag={Cdd[0,0]:.2f}, nn={Cdd[0,1]:.3f}, eigmin={min(eigvals):.3f}")

print(f"\nGenerated {N_SAMPLES} samples in {RAW_DIR}/")