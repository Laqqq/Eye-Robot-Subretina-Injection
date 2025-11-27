import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error


class SimpleSineWavePredictor:
    def __init__(self):
        """Initializes the SimpleSineWavePredictor with data and the number of initial frames for fitting."""
        self.fit_params = None  # Parameters for the best-fit sine wave

    @staticmethod
    def sine_wave(x, amplitude, omega, phase, offset):
        """Define the sine wave function."""
        return amplitude * np.sin(omega * x + phase) + offset

    def fit(self, x_values, y_values):
        """Fit the sine wave to the input data."""
        # Guess frequency using Fourier Transform
        ff = np.fft.fftfreq(len(x_values), (x_values[1] - x_values[0]))  # assume uniform spacing
        Fyy = abs(np.fft.fft(y_values))
        guess_freq = abs(ff[np.argmax(Fyy[1:]) + 1])  # exclude the zero frequency "peak"

        # Initial parameter guesses
        guess_amp = np.std(y_values) * 2. ** 0.5
        guess_offset = np.mean(y_values)
        guess = [guess_amp, 2. * np.pi * guess_freq, 0., guess_offset]

        try:
            # Fit curve to sine wave function
            self.fit_params, _ = curve_fit(self.sine_wave, x_values, y_values, p0=guess)

        except RuntimeError:
            print("Fit did not converge.")
            self.fit_params = None

    def predict(self, x_values):
        """Predict using the fitted sine wave parameters."""
        if self.fit_params is None:
            return np.zeros(len(x_values))
        return self.sine_wave(x_values, *self.fit_params)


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

    data = pd.read_csv('dataset/img/insertion_data_7.csv')
    ilm_data = data['ilm_z_coord'].values
    rpe_data = data['rpe_z_coord'].values

    ilm_data = ilm_data[10:-10]
    rpe_data = rpe_data[10:-10]
    x = np.arange(0, len(ilm_data), 1)

    ilm_train = ilm_data[:num_sample_train]
    ilm_true = ilm_data[num_sample_train:]
    x_train = x[:num_sample_train]
    x_true = x[num_sample_train:]

    ilm_predictor = SimpleSineWavePredictor()
    ilm_predictor.fit(x_train, ilm_train)
    ilm_t = ilm_predictor.predict(x_true)

    plt.plot(x[num_sample_train:], ilm_t, label='Predictions')
    plt.plot(x[num_sample_train:], ilm_true, label='Ground Truth')
    plt.legend()

    RMSE = np.sqrt(mean_squared_error(ilm_t, ilm_true))
    max_error = np.max(np.abs(ilm_t - ilm_true))

    plt.figtext(0.5, 0.02, f'SinWave, RMSE: {RMSE:.4f}'
                           f'\n ME: {max_error:.4f}, # Train Sample: {num_sample_train}',
                ha='center', fontsize=12, color='gray')

    plt.show()

    # for number in ["1111"]:
    #
    #     data_path = f"./dataset/insertion_data.csv"
    #
    #     try:
    #         data = pd.read_csv(data_path)
    #     except FileNotFoundError:
    #         print(f"File not found at path: {data_path}")
    #         raise
    #
    #     ilm_data = data['ilm_z_coord'].values
    #     rpe_data = data['rpe_z_coord'].values
    #     x = np.arange(0, len(ilm_data), 1)
    #
    #     ilm_train = ilm_data[:num_sample_train]
    #     ilm_true = ilm_data[num_sample_train:]
    #     rpe_train = rpe_data[:num_sample_train]
    #     rpe_true = rpe_data[num_sample_train:]
    #     x_train = x[:num_sample_train]
    #     x_true = x[num_sample_train:]
    #
    #     ilm_predictor = SimpleSineWavePredictor()
    #     ilm_predictor.fit(x_train, ilm_train)
    #     ilm_predictions = ilm_predictor.predict(x_true)
    #     ilm_predictor.fit(x, ilm_data)
    #     ilm_t = ilm_predictor.predict(x)
    #
    #     rpe_predictor = SimpleSineWavePredictor()
    #     rpe_predictor.fit(x_train, rpe_train)
    #     rpe_predictions = rpe_predictor.predict(x_true)
    #     rpe_predictor.fit(x, rpe_data)
    #     rpe_t = rpe_predictor.predict(x)
    #
    #     draw(number, x, x_true, ilm_t, ilm_data, rpe_t, rpe_data, ilm_predictions, ilm_true, rpe_predictions, rpe_true)
    #
    #     print(f"{number}: ilm MSE: {mean_squared_error(ilm_true[-15:-1], ilm_predictions[-15:-1])}")
    #     print(f"{number}: rpe MSE: {mean_squared_error(rpe_true[-15:-1], rpe_predictions[-15:-1])}")
