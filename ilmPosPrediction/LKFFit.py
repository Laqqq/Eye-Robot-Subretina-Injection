import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import mean_squared_error


class LinearKalmanFilter:
    def __init__(self):
        # Initial state (position and velocity)
        self.x = np.array([[0], [0]])  # [[position], [velocity]]

        # State transition matrix (assuming constant velocity)
        self.F = np.array([[1, 1], [0, 1]])  # [1, dt] where dt = 1 for simplicity

        # Measurement function (we only measure position)
        self.H = np.array([[1, 0]])

        # Covariance matrices
        self.P = np.eye(2) * 1000  # Large initial uncertainty
        self.Q = np.array([[0.1, 0], [0, 0.1]])  # Process noise
        self.R = np.array([[10]])  # Measurement noise

    def fit(self, x_train, y_train):
        """
        Fit the Kalman filter by initializing the state with the first measurement.
        """
        if len(y_train) > 0:
            self.x[0, 0] = y_train[0]  # Initial position from first measurement
            self.x[1, 0] = (y_train[1] - y_train[0]) if len(y_train) > 1 else 0  # Approx velocity

    def predict(self, x_test):
        """
        Predict values using the Kalman filter for the given test points.
        """
        predictions = []
        for _ in x_test:
            # Predict step
            self.x = self.F @ self.x
            self.P = self.F @ self.P @ self.F.T + self.Q

            # Update step (use the prediction as the measurement)
            z = np.array([[self.x[0, 0]]])  # Simulated measurement
            y = z - (self.H @ self.x)  # Measurement residual
            S = self.H @ self.P @ self.H.T + self.R  # Residual covariance
            K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
            self.x = self.x + K @ y
            self.P = (np.eye(len(self.P)) - K @ self.H) @ self.P

            # Append prediction
            predictions.append(self.x[0, 0])
        return np.array(predictions)


class ExtendedKalmanFilter:
    def __init__(self):
        # Initial state: amplitude (A), angular frequency (ω), phase (φ), bias (C)
        self.x = np.array([1.0, 2.0 * np.pi, 0.0, 0.0])  # [Amplitude, Frequency, Phase, Bias]

        # Covariance matrix
        self.P = np.eye(4) * 1000  # Large initial uncertainty

        # Process noise covariance
        self.Q = np.eye(4) * 0.01

        # Measurement noise covariance
        self.R = np.array([[0.01]])

    def fx(self, x, dt):
        """State transition function."""
        # Assuming constant amplitude, frequency, phase, and bias
        return x

    def hx(self, x, t):
        """Measurement function."""
        A, ω, φ, C = x
        return A * np.sin(ω * t + φ) + C

    def fit(self, x_train, y_train):
        """Fit the initial state based on training data."""
        if len(y_train) > 1:
            self.x[0] = (max(y_train) - min(y_train)) / 2  # Amplitude
            self.x[1] = 2.0 * np.pi / (x_train[-1] - x_train[0])  # Frequency
            self.x[2] = 0  # Phase
            self.x[3] = np.mean(y_train)  # Bias

    def predict(self, x_test):
        """Predict values for test inputs."""
        predictions = []
        dt = x_test[1] - x_test[0]  # Assume uniform time steps

        for t in x_test:
            # Predict step
            self.x = self.fx(self.x, dt)
            self.P = self.P + self.Q  # Process noise added

            # Measurement step
            z = np.array([self.hx(self.x, t)])
            H = np.array([
                [np.sin(self.x[1] * t + self.x[2]),  # d/dA
                 self.x[0] * t * np.cos(self.x[1] * t + self.x[2]),  # d/dω
                 self.x[0] * np.cos(self.x[1] * t + self.x[2]),  # d/dφ
                 1]  # d/dC
            ])

            y = z - self.hx(self.x, t)  # Innovation
            S = H @ self.P @ H.T + self.R  # Innovation covariance
            K = self.P @ H.T @ np.linalg.inv(S)  # Kalman gain
            self.x = self.x + (K @ y).flatten()
            self.P = (np.eye(len(self.P)) - K @ H) @ self.P

            # Append prediction
            predictions.append(self.hx(self.x, t))

        return np.array(predictions)


def draw(number, x0, x1, y00, y00t, y01, y01t, y10, y10t, y11, y11t):
    # Create a 2x2 grid of subplots
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))  # 2x2 layout

    # Plot in each subplot
    axes[0, 0].plot(x0, y00, label='pred', color='orange')
    axes[0, 0].plot(x0, y00t, label='true', color='red')
    axes[0, 0].set_title("ilm train")
    axes[0, 0].legend()

    axes[0, 1].plot(x0, y01, label='pred', color='orange')
    axes[0, 1].plot(x0, y01t, label='true', color='red')
    axes[0, 1].set_title("rpe train")
    axes[0, 1].legend()

    axes[1, 0].plot(x1, y10, label='pred', color='orange')
    axes[1, 0].plot(x1, y10t, label='true', color='red')
    axes[1, 0].set_title("ilm pred")
    axes[1, 0].legend()

    axes[1, 1].plot(x1, y11, label='pred', color='orange')
    axes[1, 1].plot(x1, y11t, label='true', color='red')
    axes[1, 1].set_title("rpe pred")
    axes[1, 1].legend()

    fig.suptitle(str(number))

    # Adjust layout for better spacing
    plt.tight_layout()

    # Show the plot
    plt.show()


if __name__ == "__main__":
    num_sample_train = 20

    for number in ["173004", "190007", "190232", "190430", "190541", "190723"]:

        data_path = f"./dataset/20241112-{number}/insertion_data.csv"

        try:
            data = pd.read_csv(data_path)
        except FileNotFoundError:
            print(f"File not found at path: {data_path}")
            raise

        ilm_data = data['ilm_z_coord'].values
        rpe_data = data['rpe_z_coord'].values
        x = np.arange(0, len(ilm_data), 1)

        ilm_train = ilm_data[:num_sample_train]
        ilm_true = ilm_data[num_sample_train:]
        rpe_train = rpe_data[:num_sample_train]
        rpe_true = rpe_data[num_sample_train:]
        x_train = x[:num_sample_train]
        x_true = x[num_sample_train:]

        ilm_predictor = LinearKalmanFilter()
        ilm_predictor.fit(x_train, ilm_train)
        ilm_predictions = ilm_predictor.predict(x_true)
        ilm_predictor.fit(x, ilm_data)
        ilm_t = ilm_predictor.predict(x)

        rpe_predictor = LinearKalmanFilter()
        rpe_predictor.fit(x_train, rpe_train)
        rpe_predictions = rpe_predictor.predict(x_true)
        rpe_predictor.fit(x, rpe_data)
        rpe_t = rpe_predictor.predict(x)

        draw(number, x, x_true, ilm_t, ilm_data, rpe_t, rpe_data, ilm_predictions, ilm_true, rpe_predictions, rpe_true)

        print(f"{number}: ilm MSE: {mean_squared_error(ilm_true[-15:-1], ilm_predictions[-15:-1])}")
        print(f"{number}: rpe MSE: {mean_squared_error(rpe_true[-15:-1], rpe_predictions[-15:-1])}")
