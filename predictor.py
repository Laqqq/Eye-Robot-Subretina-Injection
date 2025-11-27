import time
import numpy as np

from utils import LinearInterp, SimpleRLS


class RetinaPredictorROS:
    """
    Residual KF on [deltaz, deltav] that propagates at ROS rate and corrects on OCT/force arrivals.
    """

    def __init__(self):
        self.x = np.zeros((2, 1), dtype=np.float64)
        self.P = np.diag([1e-6 * 1e6, 1e-4 * 1e6]).astype(np.float64)
        self.Q_base = np.diag([2e-7 * 1e6, 2e-5 * 1e6]).astype(np.float64)

        self.R_img_base = (2e-5 * 1000 * np.sqrt(0.2)) ** 2
        self.R_force_floor = (5e-6 * 1000) ** 2
        self.tau_img = 0.6
        self.lambda_q = 1.0

        self.use_force = True
        self.rls = SimpleRLS(lam=0.995, p0=1e3, k0=0.0175)

        self.prev = LinearInterp()
        self.prev_valid_until = -np.inf

        self.z_hat = 0.0
        self.v_hat = 0.0
        self.last_oct_time = None
        self.last_step_wall = time.time()

    def set_preview(self, t0, dt_prev, z_seq, v_seq):
        self.prev.set(t0, dt_prev, z_seq, v_seq)
        self.prev_valid_until = t0 + dt_prev * max(0, len(z_seq) - 1)

    def step(self, dt, now=None):
        if now is None:
            now = time.time()
        dt = max(float(dt), 1e-4)

        A = np.array([[1.0, dt],
                      [0.0, 1.0]], dtype=np.float64)
        Q = self.Q_base.copy()
        Q *= max(dt, 1e-3)

        self.x = A @ self.x
        self.P = A @ self.P @ A.T + Q

        z_n, vz_n = self.prev.eval(now)
        self.z_hat = z_n + float(self.x[0, 0])
        self.v_hat = vz_n + float(self.x[1, 0])
        self.last_step_wall = now
        return self.z_hat, self.v_hat

    def update_with_oct(self, z_img_mm, seg_conf=1.0, t_img=None):
        # update the predictor with the OCT measurement
        if t_img is None:
            t_img = time.time()
        img_age = max(0.0, time.time() - t_img)

        self.last_oct_time = t_img
        z_n, _ = self.prev.eval(t_img)
        y_res = float(z_img_mm - z_n)

        R_img = self.R_img_base * np.exp(2.0 * img_age / self.tau_img) * (
            1.0 + self.lambda_q * (1.0 - float(seg_conf)))
        R_img = float(np.clip(R_img, 1e-4, 5.0))

        H = np.array([[1.0, 0.0]], dtype=np.float64)
        S = H @ self.P @ H.T + R_img
        K = (self.P @ H.T) / S
        innov = y_res - float(H @ self.x)
        self.x = self.x + K * innov
        self.P = (np.eye(2) - K @ H) @ self.P

    def update_with_force(self, F_N, z_tip_mm, in_contact, t_meas=None):
        # update the predictor with the force measurement
        if not self.use_force or not in_contact:
            return
        if t_meas is None:
            t_meas = time.time()

        z_n, _ = self.prev.eval(t_meas)
        z_r_hat = z_n + float(self.x[0, 0])
        e_mm = float(z_tip_mm - z_r_hat)
        k_est, resid_var_N2 = self.rls.update(e_mm, float(F_N))
        k_est = float(np.clip(k_est, 0.01, 0.050))

        yF_mm = float(z_tip_mm - float(F_N) / k_est)
        print("stiffness is: ", k_est)

        R_force = float(np.clip(resid_var_N2 / (k_est ** 2), self.R_force_floor, 1.0))

        y_res = yF_mm - z_n
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        S = H @ self.P @ H.T + R_force
        K = (self.P @ H.T) / S
        innov = y_res - float(H @ self.x)

        x_force = self.x + 1e-5 * (K * innov)
        self.x = self.x + x_force

