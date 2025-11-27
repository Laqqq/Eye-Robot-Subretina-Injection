import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


def fixed_alpha_filter(alpha, data):
    smoothed_data = [data[0]]
    for i in range(len(data)):
        filtered_data = (1-alpha) * (smoothed_data[-1]) + alpha*data[i]
        smoothed_data.append(filtered_data)
    return np.asarray(smoothed_data)

# 1. Load Data
def load_data(file):
    """
    Load data from multiple files, keeping each file separate.
    """
    df = pd.read_csv(file)
    return df['ilm_z_coord'].values

# main workflow
raw_data = load_data('dataset/img/insertion_data_7.csv')
smoothed_data = fixed_alpha_filter(0.1, raw_data)

# 6. Plot Results
plt.figure(figsize=(12, 6))

# Training results
plt.subplot(2, 1, 1)
plt.plot(raw_data, label='Ground Truth')
plt.plot(smoothed_data, label='Predictions')
plt.title('Training Results')
plt.xlabel('Frames')
plt.ylabel('ilm_z_coord')
plt.legend()

plt.tight_layout()
plt.show()