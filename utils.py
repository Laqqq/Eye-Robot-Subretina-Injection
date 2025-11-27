import numpy as np


class LinearInterp:
    """Fast linear interpolation of preview arrays sampled at fixed dt_prev."""

    def __init__(self):
        self.t0 = None
        self.dt = None
        self.z = None  # shape [T], meters
        self.v = None  # shape [T], m/s

    def set(self, t0, dt, z_seq, v_seq):
        self.t0 = float(t0)
        self.dt = max(float(dt), 1e-4)
        self.z = np.asarray(z_seq, dtype=np.float32).copy()
        self.v = np.asarray(v_seq, dtype=np.float32).copy()

    def eval(self, t):
        if self.t0 is None or self.z is None or self.v is None:
            return 0.0, 0.0
        u = (float(t) - self.t0) / self.dt
        if u <= 0:
            return float(self.z[0]), float(self.v[0])
        i = int(u)
        if i >= len(self.z) - 1:
            # Hold + constant-velocity extrapolation
            z_last, v_last = float(self.z[-1]), float(self.v[-1])
            dt_tail = (u - (len(self.z) - 1)) * self.dt
            return z_last + v_last * dt_tail, v_last
        alpha = u - i
        z_val = (1 - alpha) * self.z[i] + alpha * self.z[i + 1]
        v_val = (1 - alpha) * self.v[i] + alpha * self.v[i + 1]
        return float(z_val), float(v_val)


class SimpleRLS:
    """Identify axial stiffness k in F ≈ k * e. Units: k [N/m]."""

    def __init__(self, lam=0.995, p0=1e3, k0=0.0175):
        self.lam = float(lam)
        self.P = float(p0)  # scalar covariance
        self.k = float(k0)  # N/m
        self.sse_ema = 1e-6  # N^2 residual power (for R)

    def update(self, e_mm, F_N):
        if abs(e_mm) < 1e-4:
            return self.k, self.residual_var()
        phi = e_mm  # Regressor now in mm
        denom = self.lam + phi * self.P * phi
        K = (self.P * phi) / denom
        resid = float(F_N) - self.k * phi
        self.k = self.k + K * resid
        self.P = (self.P - K * phi * self.P) / self.lam
        self.sse_ema = 0.98 * self.sse_ema + 0.02 * (resid ** 2)
        return self.k, self.residual_var()

    def residual_var(self):
        return max(self.sse_ema, 1e-8)  # N^2

