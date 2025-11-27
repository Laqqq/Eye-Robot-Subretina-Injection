import os
import pickle
import time
import pandas as pd
import numpy as np
import glob
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from scipy.spatial.distance import cdist


# 1. Load Data
def load_data(files):
    """
    Load data from multiple files, keeping each file separate.
    """
    data = []
    for file in files:
        df = pd.read_csv(file)
        data.append(df['ilm_z'].values)  # Treat each file separately
    return data

# 2. Dataset Class
class MultiFileTimeSeriesDataset:
    def __init__(self, data_list, kim, zim):
        """
        Args:
        - data_list: List of numpy arrays, each representing a file's data.
        - kim: History window size.
        - zim: Prediction offset.
        """
        self.data_list = data_list
        self.kim = kim
        self.zim = zim
        self.indices = self._generate_indices()

    def _generate_indices(self):
        """Generate (file_idx, start_idx) pairs for valid sequences."""
        indices = []
        for file_idx, data in enumerate(self.data_list):
            num_sequences = len(data) - self.kim - self.zim + 1
            indices.extend([(file_idx, i) for i in range(num_sequences)])
        return indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        file_idx, start_idx = self.indices[idx]
        data = self.data_list[file_idx]
        x = data[start_idx:start_idx + self.kim]
        y = data[start_idx + self.kim + self.zim - 1]
        return np.array(x), y

# 3. RBF Network Definition
class RBFNet:
    def __init__(self, num_centers=0, spread=0):
        self.num_centers = num_centers
        self.spread = spread
        self.centers = None
        self.weights = None


    def _rbf(self, x, centers):
        """Compute the RBF kernel matrix."""
        distances = cdist(x, centers, 'euclidean')
        return np.exp(-(distances ** 2) / (2 * self.spread ** 2))

    def fit(self, X, y):
        """Train the RBF network."""
        idx = np.random.choice(X.shape[0], self.num_centers, replace=False)
        self.centers = X[idx]
        Phi = self._rbf(X, self.centers)
        self.weights = np.linalg.pinv(Phi).dot(y)

    def predict(self, X):
        """Make predictions with the RBF network."""
        Phi = self._rbf(X, self.centers)
        return Phi.dot(self.weights)

    def save_model(self, model_filename):
        with open(model_filename, "wb") as f:
            pickle.dump({
                "num_centers": self.num_centers,
                "spread": self.spread,
                "centers": self.centers,
                "weights": self.weights
            }, f)

    def load_model(self, model_filename):
        """load RBF NN from pth file."""
        # import tempfile
        # fp = tempfile.TemporaryFile(newline='\n')

        with open(model_filename, "rb") as f:
            # fp.write(f.read())
            model_data = pickle.load(f, encoding="latin1")

            # Recreate the RBFNet instance with loaded parameters
            self.num_centers = model_data["num_centers"]
            self.spread= model_data["spread"]
            self.centers = model_data["centers"]
            self.weights = model_data["weights"]


if __name__ == "__main__":
    # 1. Load and Normalize Data
    kim = 5  # History window
    zim = 1  # Predict the moment at n+1
    train_files = glob.glob('./dataset/train/*.csv')
    test_files = glob.glob('./dataset/test/*.csv')

    # Load data
    train_data_raw = load_data(train_files)
    test_data_raw = load_data(test_files)

    # Remove outliers or unnecessary data points
    train_data_raw = [arr[10:-10] for arr in train_data_raw]
    test_data_raw = [arr[10:-10] for arr in test_data_raw]

    # Normalize data
    scaler_input = MinMaxScaler(feature_range=(0, 1))
    scaler_output = MinMaxScaler(feature_range=(0, 1))

    train_data_normalized = [scaler_input.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in train_data_raw]
    test_data_normalized = [scaler_output.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in test_data_raw]

    # Create datasets
    train_dataset = MultiFileTimeSeriesDataset(train_data_normalized, kim, zim)
    test_dataset = MultiFileTimeSeriesDataset(test_data_normalized, kim, zim)

    train_inputs, train_outputs = zip(*[train_dataset[i] for i in range(len(train_dataset))])
    test_inputs, test_outputs = zip(*[test_dataset[i] for i in range(len(test_dataset))])

    train_inputs = np.array(train_inputs)
    train_outputs = np.array(train_outputs)
    test_inputs = np.array(test_inputs)
    test_outputs = np.array(test_outputs)

    # 2. Train RBF Networks and Choose the Best One
    num_centers = 10  # Number of RBF neurons
    spread = 1.0
    num_iterations = 30  # Run training multiple times

    best_train_rmse = float("inf")
    best_model_filename = f'rbf_breath_k{kim}_z{zim}.pth'
    temp_model_filename = "best_temp_rbf.pth"

    for iteration in range(num_iterations):
        print(f"Training iteration {iteration + 1}/{num_iterations}")

        rbf = RBFNet(num_centers=num_centers, spread=spread)
        rbf.fit(train_inputs, train_outputs)

        # Predict training data
        train_preds = rbf.predict(train_inputs)

        # Inverse transform predictions and ground truth
        train_preds = scaler_output.inverse_transform(train_preds.reshape(-1, 1)).flatten()
        train_outputs_orig = scaler_output.inverse_transform(train_outputs.reshape(-1, 1)).flatten()

        # Compute RMSE
        train_rmse = np.sqrt(mean_squared_error(train_outputs_orig, train_preds))

        print(f'Iteration {iteration + 1}: Train RMSE: {train_rmse:.4f}')

        # Save the best model during this iteration loop
        if train_rmse < best_train_rmse:
            best_train_rmse = train_rmse
            rbf.save_model(temp_model_filename)  # Save best iteration model
            print(f"New best model found with Train RMSE: {train_rmse:.4f}")

    print(f"Best model from iterations has Train RMSE: {best_train_rmse:.4f}")

    # 3. Compare Best Model Against Saved Model
    # if os.path.exists(best_model_filename):
    if False:
        print(f"Comparing with existing model: {best_model_filename}")

        existing_rbf = RBFNet()
        existing_rbf.load_model(best_model_filename)

        # Compute RMSE of existing model
        existing_train_preds = existing_rbf.predict(train_inputs)
        existing_train_preds = scaler_output.inverse_transform(existing_train_preds.reshape(-1, 1)).flatten()
        existing_train_rmse = np.sqrt(mean_squared_error(train_outputs_orig, existing_train_preds))

        print(f"Existing model Train RMSE: {existing_train_rmse:.4f}")

        # Keep the better model
        if best_train_rmse < existing_train_rmse:
            os.replace(temp_model_filename, best_model_filename)
            print(f"New model is better ({best_train_rmse:.4f} < {existing_train_rmse:.4f}), replaced old model.")
        else:
            os.remove(temp_model_filename)
            print(f"Existing model is better ({existing_train_rmse:.4f} ≤ {best_train_rmse:.4f}), keeping existing model.")
    else:
        os.replace(temp_model_filename, best_model_filename)
        print(f"No existing model found. Saved the best model as {best_model_filename}")

    # 4. Load the Best Model and Evaluate
    rbf = RBFNet()
    rbf.load_model(best_model_filename)
    print(f'Best model loaded from {best_model_filename}')

    train_preds = rbf.predict(train_inputs)
    test_preds = rbf.predict(test_inputs)

    train_preds = scaler_output.inverse_transform(train_preds.reshape(-1, 1)).flatten()
    train_outputs_orig = scaler_output.inverse_transform(train_outputs.reshape(-1, 1)).flatten()
    test_preds = scaler_output.inverse_transform(test_preds.reshape(-1, 1)).flatten()
    test_outputs_orig = scaler_output.inverse_transform(test_outputs.reshape(-1, 1)).flatten()

    test_rmse = np.sqrt(mean_squared_error(test_outputs_orig, test_preds))
    # Compute Max Error
    train_max_error = np.max(np.abs(train_outputs_orig - train_preds))
    test_max_error = np.max(np.abs(test_outputs_orig - test_preds))

    # 5. Plot Results
    plt.figure(figsize=(12, 6))

    # Training results
    plt.subplot(2, 1, 1)
    plt.plot(train_outputs_orig, label='Ground Truth')
    plt.plot(train_preds, label='Predictions')
    plt.title('Training Results')
    plt.xlabel('Frames')
    plt.ylabel('ilm_z_coord')
    plt.legend()

    # Testing results
    plt.subplot(2, 1, 2)
    plt.plot(test_outputs_orig, label='Ground Truth')
    plt.plot(test_preds, label='Predictions')
    plt.title('Testing Results')
    plt.xlabel('Frames')
    plt.ylabel('ilm_z_coord')
    plt.legend()

    plt.subplots_adjust(bottom=0.5)
    plt.figtext(0.5, 0.02, f'RBF, kim: {kim}, zim: {zim} \n Train RMSE: {best_train_rmse:.4f}, Test RMSE: {test_rmse:.4f} '
                           f'\n Train ME: {train_max_error:.4f}, Test ME: {test_max_error:.4f}, ',
                ha='center', fontsize=12, color='gray')

    plt.tight_layout()
    plt.show()
