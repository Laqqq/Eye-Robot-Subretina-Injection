import pandas as pd
import numpy as np
import glob
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error


# 1. Load and Preprocess Data
def load_data(files):
    """
    Load data from multiple files, keeping each file separate.
    """
    data = []
    for file in files:
        df = pd.read_csv(file)
        data.append(df['ilm_z'].values)  # Treat each file separately
    return data


# 2. Dataset Definition
class MultiFileTimeSeriesDataset(Dataset):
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
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


# 3. LSTM Model Definition
class LSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super(LSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        out = self.fc(hn[-1])
        return out

if __name__ == '__main__':
    # 4. Load Data and Prepare Datasets
    kim = 25 # History window
    zim = 1  # Predict the moment at n+1
    train_files = glob.glob('./dataset/train/*.csv')
    test_files = glob.glob('./dataset/test/*.csv')

    # Load data from files
    train_data_raw = load_data(train_files)
    test_data_raw = load_data(test_files)

    train_data_raw = [arr[10:-10] for arr in train_data_raw]
    test_data_raw = [arr[10:-10] for arr in test_data_raw]

    # Remove NaN values from train and test data
    train_data_raw = [arr[~np.isnan(arr)] for arr in train_data_raw]
    test_data_raw = [arr[~np.isnan(arr)] for arr in test_data_raw]

    # Normalize each file separately
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data_normalized = [scaler.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in train_data_raw]
    test_data_normalized = [scaler.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in test_data_raw]

    # Create datasets and dataloaders
    train_dataset = MultiFileTimeSeriesDataset(train_data_normalized, kim, zim)
    test_dataset = MultiFileTimeSeriesDataset(test_data_normalized, kim, zim)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # 5. Model Initialization and Training
    input_dim = 1
    hidden_dim = 10
    output_dim = 1  # Predict only one frame
    num_layers = 1
    num_epochs = 300
    learning_rate = 0.005

    model = LSTM(input_dim, hidden_dim, output_dim, num_layers)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    best_loss = float('inf')
    best_model_path = f'lstm_breath_k{kim}_z{zim}.pth'

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.unsqueeze(-1)  # Add feature dimension
            optimizer.zero_grad()
            predictions = model(x_batch)
            loss = criterion(predictions.squeeze(), y_batch)  # Adjust for scalar target
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_epoch_loss = epoch_loss / len(train_loader)
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Epoch [{epoch + 1}/{num_epochs}] - New best model saved with loss: {best_loss:.4f}")

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_epoch_loss:.4f}")

    print(f"Training complete. Best model saved with loss: {best_loss:.4f}")

    # 6. Evaluation
    model.load_state_dict(torch.load(best_model_path))
    model.eval()


    def evaluate(loader):
        predictions, actuals = [], []
        with torch.no_grad():
            for x_batch, y_batch in loader:
                x_batch = x_batch.unsqueeze(-1)  # Add feature dimension
                preds = model(x_batch).squeeze().numpy()
                predictions.extend(preds)
                actuals.extend(y_batch.numpy())
        return np.array(predictions), np.array(actuals)


    train_preds, train_actuals = evaluate(train_loader)
    test_preds, test_actuals = evaluate(test_loader)

    # Inverse scale predictions and actuals
    train_preds = scaler.inverse_transform(train_preds.reshape(-1, 1)).flatten()
    train_actuals = scaler.inverse_transform(train_actuals.reshape(-1, 1)).flatten()
    test_preds = scaler.inverse_transform(test_preds.reshape(-1, 1)).flatten()
    test_actuals = scaler.inverse_transform(test_actuals.reshape(-1, 1)).flatten()

    # 7. Results
    train_rmse = np.sqrt(mean_squared_error(train_actuals, train_preds))
    test_rmse = np.sqrt(mean_squared_error(test_actuals, test_preds))

    # Compute Max Error
    train_max_error = np.max(np.abs(train_actuals - train_preds))
    test_max_error = np.max(np.abs(test_actuals - test_preds))

    # Print Results
    print(f'Train RMSE: {train_rmse:.4f}')
    print(f'Test RMSE: {test_rmse:.4f}')
    print(f'Train Max Error: {train_max_error:.4f}')
    print(f'Test Max Error: {test_max_error:.4f}')

    # 8. Plot Results
    plt.figure(figsize=(12, 6))

    # Training results
    plt.subplot(2, 1, 1)
    plt.plot(train_actuals, label='Ground Truth')
    plt.plot(train_preds, label='Predictions')
    plt.title('Training Results')
    plt.xlabel('Frames')
    plt.ylabel('ilm_z_coord')
    plt.legend()

    # Testing results
    plt.subplot(2, 1, 2)
    plt.plot(test_actuals, label='Ground Truth')
    plt.plot(test_preds, label='Predictions')
    plt.title('Testing Results')
    plt.xlabel('Frames')
    plt.ylabel('ilm_z_coord')
    plt.legend()

    plt.figtext(0.5, 0.01, f'LSTM, kim: {kim}, zim: {zim} \n Train RMSE: {train_rmse:.4f}, Test RMSE: {test_rmse:.4f} '
                           f'\n Train ME: {train_max_error:.4f}, Test ME: {test_max_error:.4f}',
                ha='center', fontsize=12, color='gray')

    plt.tight_layout()
    plt.show()
