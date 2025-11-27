import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import glob
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader
from lstm import load_data, MultiFileTimeSeriesDataset  # Assuming existing data loader


# Detect device (GPU or CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# 1. Define the CNN Model
class CNN1D(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(CNN1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=5, stride=1, padding='same')
        self.bn1 = nn.BatchNorm1d(64)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(128)
        self.conv3 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(256)
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = x.permute(0, 2, 1)  # Reshape for CNN (batch, channels, sequence)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = torch.mean(x, dim=2)  # Global average pooling
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# 2. Training Function
def train_model(model, train_loader, num_epochs=300, learning_rate=0.002):
    model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    best_loss = float('inf')
    best_model_path = 'cnn1d_best_model.pth'

    model.train()
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device).unsqueeze(-1), y_batch.to(device)
            optimizer.zero_grad()
            predictions = model(x_batch)
            loss = criterion(predictions.squeeze(), y_batch)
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


# 3. Evaluation Function
def evaluate_model(model, loader):
    model.eval()
    predictions, actuals = [], []
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device).unsqueeze(-1), y_batch.to(device)
            preds = model(x_batch).squeeze().cpu().numpy()
            predictions.extend(preds)
            actuals.extend(y_batch.cpu().numpy())
    return np.array(predictions), np.array(actuals)


if __name__ == '__main__':
    # Load dataset
    kim = 10  # History window
    zim = 1  # Predict the moment at n+1
    train_files = glob.glob('./dataset/train/*.csv')
    test_files = glob.glob('./dataset/test/*.csv')

    train_data_raw = load_data(train_files)
    test_data_raw = load_data(test_files)

    train_data_raw = [arr[10:-10] for arr in train_data_raw]
    test_data_raw = [arr[10:-10] for arr in test_data_raw]

    train_data_raw = [arr[~np.isnan(arr)] for arr in train_data_raw]
    test_data_raw = [arr[~np.isnan(arr)] for arr in test_data_raw]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_data_normalized = [scaler.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in train_data_raw]
    test_data_normalized = [scaler.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in test_data_raw]

    train_dataset = MultiFileTimeSeriesDataset(train_data_normalized, kim, zim)
    test_dataset = MultiFileTimeSeriesDataset(test_data_normalized, kim, zim)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    # Initialize model and train
    model = CNN1D(input_dim=1, output_dim=1).to(device)
    train_model(model, train_loader)

    # Load best model and send to GPU
    model.load_state_dict(torch.load('cnn1d_best_model.pth', map_location=device))
    model.to(device)

    # Evaluate on test data
    train_preds, train_actuals = evaluate_model(model, train_loader)
    test_preds, test_actuals = evaluate_model(model, test_loader)

    train_preds = scaler.inverse_transform(train_preds.reshape(-1, 1)).flatten()
    train_actuals = scaler.inverse_transform(train_actuals.reshape(-1, 1)).flatten()
    test_preds = scaler.inverse_transform(test_preds.reshape(-1, 1)).flatten()
    test_actuals = scaler.inverse_transform(test_actuals.reshape(-1, 1)).flatten()

    # Compute RMSE and Max Error
    train_rmse = np.sqrt(mean_squared_error(train_actuals, train_preds))
    test_rmse = np.sqrt(mean_squared_error(test_actuals, test_preds))
    train_max_error = np.max(np.abs(train_actuals - train_preds))
    test_max_error = np.max(np.abs(test_actuals - test_preds))

    # Print Results
    print(f'Train RMSE: {train_rmse:.4f}')
    print(f'Test RMSE: {test_rmse:.4f}')
    print(f'Train Max Error: {train_max_error:.4f}')
    print(f'Test Max Error: {test_max_error:.4f}')

    # Plot Results
    plt.figure(figsize=(12, 6))
    plt.plot(test_actuals, label='Ground Truth')
    plt.plot(test_preds, label='Predictions')
    plt.title('Testing Results')
    plt.legend()
    plt.show()


"""
    file_column_mapping = {
        "1_1_0.05_8.csv": ["ilm_z", "rpe_z"],
        "1_2_0.05_9.csv": ["ilm_z"],
        "1_3_0.05_10.csv": ["ilm_z", "rpe_z"],
        "2_1_0.1_8.csv": ["ilm_z", "rpe_z"],
        "2_2_0.1_9.csv": ["ilm_z", "rpe_z"],
        "2_3_0.1_10.csv": ["rpe_z"],
        "3_1_0.15_8.csv": ["ilm_z", "rpe_z"],
        "4_1_0.15_9.csv": ["ilm_z", "rpe_z"],
        "4_2_0.15_10.csv": ["ilm_z", "rpe_z"],
        "5_1_0.05_8.csv": ["ilm_z", "rpe_z"],
        "5_2_0.05_9.csv": ["ilm_z", "rpe_z"],
        "5_3_0.05_10.csv": ["ilm_z", "rpe_z"],
        "6_1_0.1_8.csv": ["ilm_z", "rpe_z"],
        "6_2_0.1_9.csv": ["ilm_z", "rpe_z"],
        "6_2_0.1_10.csv": ["ilm_z", "rpe_z"],
        "6_3_0.15_8.csv": ["ilm_z"],
        "6_4_0.15_9.csv": ["ilm_z", "rpe_z"],
        "6_5_0.15_10.csv": ["ilm_z", "rpe_z"]
    }
"""