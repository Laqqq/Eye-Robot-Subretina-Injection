import numpy as np


def constant_speed_control(depth_difference, motion_gain=2, max_vel=0.1):
    """
    Computes constant speed control velocity based on the depth difference.

    Parameters:
    - depth_difference (float): Difference between desired and current needle depth.
    - motion_gain (float): Gain for controlling motion speed (default: 1).
    - max_vel (float): Maximum allowable velocity (default: 1.5).

    Returns:
    - insertion_vel (float): Computed velocity for depth synchronization.
    """
    diff_norm = np.linalg.norm(depth_difference)
    if diff_norm == 0:
        diff_norm += 1e-8  # Prevent division by zero

    move_direction = -depth_difference / diff_norm  # Reverse direction adjustment
    insertion_vel = motion_gain * move_direction

    if abs(insertion_vel) > max_vel:
        print(f"Reach Velocity Max, adjust it to {max_vel}")
        insertion_vel = max_vel

    return insertion_vel


def poly_speed_control(current_depth, target_depth, vel_gain, max_vel):
    """
    Computes linear speed control velocity based on the depth difference.

    Parameters:
    - current_depth (float): The current needle depth.
    - target_depth (float): The desired target depth.
    - max_vel (float): Maximum allowable velocity.

    Returns:
    - vel (float): Computed velocity for depth synchronization.
    """
    depth_error = target_depth - current_depth  # Compute difference
    abs_error = abs(depth_error)  # Absolute distance from target
    # Adjust speed curve: Faster when far, slower when near
    scale_factor = min(1.0, (abs_error / abs(target_depth)) ** 0.5)  # Square root for smooth decay
    # vel = max_vel * scale_factor * (1 if depth_error > 0 else -1)  # Preserve direction
    vel = min(vel_gain * abs_error, max_vel)
    vel = vel * (1 if depth_error > 0 else -1)  # Preserve direction

    return vel


class AdaptController:
    def __init__(self, K, F, alpha=0):
        self.K = K
        self.F = F
        self.alpha = alpha

    def adaptive_speed_control(self, p_des, p_curr, p_needle, dt, max_vel):
        p_des_dot = (p_des - p_curr) / dt
        delta_p = p_needle - p_des
        alpha_dot = -self.F * p_des_dot * delta_p
        self.alpha = alpha_dot * dt + self.alpha
        x_des_dot = self.alpha * p_des_dot - self.K * delta_p

        direction = 1 if delta_p < 0 else -1
        if abs(x_des_dot) > max_vel:
            print(f'Warning!!! Robot reach velocity threshold, original {x_des_dot}')
        vel = min(abs(x_des_dot), max_vel)
        vel = vel * direction

        return vel


def estimate_best_position(data):
    """
    Removes outliers and returns the median of the cleaned data.
    """
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    filtered_data = [x for x in data if lower_bound <= x <= upper_bound]

    return np.median(filtered_data)


"""
To compensate the synchronization delay between the robot
operation and observed retinal layer positions, we sepate the process into data processing part Fig. \ref{fig:NNProcess} and the control workflow Fig. \ref{fig:General_Workflow}
In data processing part, we use linear stage to generate an random sine wave while holding the pig eye in the holder. (pig eye is on the lieanr stage). then the realtime OCT image is fetched from microscope and passed to pre-trained nerual network for segmentation. The sequence of output z-axis of the ilm layer are then passed into perdiction network that constantly generate predictions based on the previous data.
In the general control logic workflow, we 
"""
