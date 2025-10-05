# 🎲 SYNTHETIC DATA GENERATOR WITH NOISE & OVERLAP

import pandas as pd
import numpy as np

n_samples = 500
np.random.seed(42)

# Simulate drunk data — more overlap with sober
drunk = pd.DataFrame({
    'A': np.random.normal(0.65, 0.15, n_samples),         # MQ-3 sensor (0.5–0.8)
    'R_time': np.random.normal(1.2, 0.3, n_samples),      # slower reaction
    'T_std': np.random.normal(0.45, 0.12, n_samples),     # less stability
    'P_count': np.random.randint(4, 11, n_samples),       # more attempts
    'Eye_AR': np.random.normal(0.19, 0.03, n_samples),    # droopier eyes
    'Yawns': np.random.randint(1, 5, n_samples),          # more yawns
    'Label': 1
})

# Simulate sober data — more overlap with drunk
sober = pd.DataFrame({
    'A': np.random.normal(0.12, 0.05, n_samples),         # slight presence of alcohol
    'R_time': np.random.normal(0.85, 0.15, n_samples),    # fast reaction
    'T_std': np.random.normal(0.25, 0.08, n_samples),     # stable hand
    'P_count': np.random.randint(1, 5, n_samples),        # fewer presses
    'Eye_AR': np.random.normal(0.24, 0.03, n_samples),    # open eyes
    'Yawns': np.random.randint(0, 3, n_samples),          # fewer yawns
    'Label': 0
})

# Combine & shuffle
df = pd.concat([drunk, sober]).sample(frac=1).reset_index(drop=True)

# Inject label noise (~5% of samples)
noise_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
df.loc[noise_indices, 'Label'] = 1 - df.loc[noise_indices, 'Label']

# Save
df.to_csv("synthetic_drunk_data.csv", index=False)
print("✅ synthetic_drunk_data.csv saved with noise and feature overlap.")
