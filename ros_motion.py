import time
import threading
import numpy as np
import rospy
import torch
from sklearn.preprocessing import MinMaxScaler
from std_msgs.msg import Float64, Bool, Float64MultiArray
from geometry_msgs.msg import Vector3, Transform

from ControlModel.functionControl import *
from ControlModel.calibrationModel import OneDCalibration

from predictor import RetinaPredictorROS

class RosBreathMotion:
    def __init__(self, wave_fitter):

        # ---------- Models ----------
        self.wave_fitter = wave_fitter
        self.scalar_normal_obj = MinMaxScaler(feature_range=(0, 1))
        self._scaler_lock = threading.Lock()

        # ---------- Numeric params ----------
        self.preparation_report_error = 0.0
        self.max_error = 0.0
        self.ilm_max_z = 0.0
        self.ilm_min_z = 1000.0  # px
        self.ilm_mean_z = 0.0
        self.insertion_percentage = 0.5

        # Units & limits
        self.calib_ratio_mm_per_px = 3.379e-3  # m/px (example: 3.379 µm/px)  # TODO: confirm from OCT header
        self.margin_F = 0.0005  # 0.7 mN
        self.max_speed = 1.5
        self.prep_dist = 200+150
        self.prep_dist_ilm = 200

        # Velocity I/O units
        self.user_vel_in_mmps = True
        self.publish_vel_in_mmps = False

        # ---------- Robot status ----------
        self.orientation = None
        self.position = None  # np.array([x,y,z]) in meters
        self.all_ilm_z = []
        self.all_rpe_z = []
        self.segmented_needle_pos = []
        self.current_frame_count = 0
        self.calib_model = OneDCalibration()
        self.calib_ready = False
        self.oct_update_ready = False
        self.kf_ready = False
        self.seg_conf = 1.0  # TODO: set from your segmentation pipeline

        self.prev_oct_time = None  # Previous OCT timestamp (seconds)
        self.avg_oct_dt = 0.25  # Initial guess (s); update dynamically
        self.ema_alpha_dt = 0.8  # Smoothing factor for dt averaging (0-1; higher = more history)
        self.num_prev_steps_target = 15

        # ---------- Force ----------
        self.all_tip_force = []
        self.all_robot_z = []
        self.all_filtered_tip_force = []
        self.filtered_tip_force = None
        self.ema_alpha = 0.2
        self.in_contact = False
        self.F_on = 0.001  # 1 mN
        self.F_off = 0.0005  # 1 mN
        self.contact_on_time = None
        self.contact_off_time = None
        self.contact_on_dwell = 0.05  # s
        self.contact_off_dwell = 0.10  # s

        self.k_min, self.k_max = 0.01, 0.025
        self.vrel_thresh = 0.2

        # ---------- Workflow flags ----------
        self.insertion_complete = False
        self.prep_location_complete = False
        self.prep_report_complete = False
        self.new_ilm_received = False
        self.new_tip_received = False
        self.num_preparation_frames = None

        # ---------- Workflow runtime ----------
        self.learning_frames = 5
        self.predict_after_secs = 1
        self.phase = 0
        self.buffer_start = None
        self.is_first_time_prep = True
        self.prev_v_user_snapshot = 0.0
        self.prev_pedal_snapshot = 0.0
        self.next_step_pos_robot_frame = None

        # ---------- Predictor ----------
        self.predictor = RetinaPredictorROS()
        self.lstm_horizon_s = 1.0
        self.last_oct_time = None

        # ---------- Fusion / phase vars ----------
        self.w_vis = 0.3
        self.w_force = 0.7
        self.last_delta_mm = self.prep_dist* self.calib_ratio_mm_per_px
        self.last_delta_px = self.prep_dist
        self.delta_mm = 0.0  # m
        self.force_buffer = []
        self.delta_buffer = []
        self.post_user_update_count = 0
        self.max_post_updates = 50
        self.window_size = 10
        self.target_force = self.F_on  # initialize

        self.out_margin_time = 0.0
        self.closing_gap_time = 0.0
        self.dwell_threshold = 0.1
        self.step_adjust = 0.05  # Weight shift per trigger (5%); small to avoid jumps
        self.min_weight = 0.1  # Floor to prevent zeroing one modality

        # ---------- User ----------
        self.v_user = 0.0

        # ---------- Adaptive force control (replaced PI) ----------
        self.adaptive_active = False
        self.t0 = None  # Time when adaptive control is activated
        self.delta = 0.0  # Initial force error at activation
        self.gamma_hat = 0.001  # Initial adaptive gain estimate
        self.prev_time = None  # For integration

        # Adaptive control parameters
        self.a = 5.0  # Exponential decay rate for reference force trajectory
        self.alpha = 5e-5  # Adaptation law gain
        self.k_f = 0.6  # Proportional gain for the force error term

        # Baseline force value (computed during initial phase)
        self.force_baseline = None

        self.ilm_rpe_offset_px = None
        self._offset_hist = []     # keep recent offsets rpe_px - ilm_px
        self._offset_hist_len = 20 # frames used for robust median

        # --- Simple weighting state (phase 4) ---
        self.s_vis = 1.0         # vision score (>= s_floor)
        self.s_force = 1.0       # force score (>= s_floor)
        self.s_floor = 0.1       # floor to avoid zeroing
        self.score_gain = 2.0    # /s, how fast scores grow/decay

        self.prev_p_rob = None   # to estimate tip velocity

        self.pedalValue = 0.0

        self.latest_rpe_z = 0.0

        # ---------- ROS pubs/subs ----------
        self.pub_tip_vel = rospy.Publisher("/eyerobot2/desiredTipVelocities", Vector3, queue_size=3)
        self.insertion_stop_pub = rospy.Publisher("stop_cont_pub", Bool, queue_size=1)
        self.insertion_complete_pub = rospy.Publisher("insertion_complete", Bool, queue_size=1)
        self.transformed_needle_tip_pub = rospy.Publisher("transformed_needle_tip", Vector3, queue_size=3)
        self.calibration_complete_pub = rospy.Publisher("calibration_complete", Bool, queue_size=1)
        self.robot_ee_frame_sub = rospy.Subscriber("/eye_robot/FrameEE", Transform, self.update_robot_pos)
        self.latest_ilm_z_sub = rospy.Subscriber("latest_ilm_rpe_z", Vector3, self.update_latest_ilm_z)
        self.latest_needle_pos_sub = rospy.Subscriber("latest_needle_pos", Vector3, self.update_segmented_needle_pos)
        self.tip_force_sub = rospy.Subscriber("/eye_robot/FBGForcesTip", Float64MultiArray, self.update_tip_force)
        # self.tip_force_sub = rospy.Subscriber("force_simulation", Float64MultiArray, self.update_tip_force)
        self.user_vel_sub = rospy.Subscriber("/eyerobot2/User_velocity", Vector3, self.update_user_vel)
        self.pedal_sub = rospy.Subscriber("/eye_robot/pedal_val", Float64MultiArray, self.update_pedal_val)

        rospy.on_shutdown(self.shutdown_hook)

    # ---------------- Callbacks ----------------

    def update_user_vel(self, data:Vector3):
        val = float(data.z)
        self.v_user = val

    def update_robot_pos(self, data: Transform):
        x = data.translation.x
        y = data.translation.y
        z = data.translation.z
        rx = data.rotation.x
        ry = data.rotation.y
        rz = data.rotation.z
        rw = data.rotation.w
        self.position = np.array([x, y, z], dtype=float)
        self.orientation = np.array([rx, ry, rz, rw], dtype=float)
        self.all_robot_z.append(z)

    def update_latest_ilm_z(self, data: Vector3):
        self.new_ilm_received = True
        latest_ilm_z_px = float(data.x)
        latest_rpe_z_px = float(data.y)
        rospy.loginfo(f'=== OCT frame: ILM_px={latest_ilm_z_px:.2f}, RPE_px={latest_rpe_z_px:.2f} ===')

        # Measure timestamp (use ROS time for sync)
        current_oct_time = rospy.Time.now().to_sec()

        # Compute dt_oct if possible and update average
        if self.prev_oct_time is not None:
            dt_oct = max(current_oct_time - self.prev_oct_time, 0.001)  # Avoid zero/negative
            self.avg_oct_dt = self.ema_alpha_dt * self.avg_oct_dt + (1 - self.ema_alpha_dt) * dt_oct
            self.avg_oct_dt = np.clip(self.avg_oct_dt, 0.1, 1.0)  # Clamp to reasonable range (s)

        self.prev_oct_time = current_oct_time

        # Update horizon to measured average (LSTM predicts next frame)
        self.lstm_horizon_s = self.avg_oct_dt

        # record raw tracks
        self.all_ilm_z.append(latest_ilm_z_px)
        self.all_rpe_z.append(latest_rpe_z_px)
        self.current_frame_count += 1
        self.last_oct_time = current_oct_time  # Use measured time

        # keep (robust) running estimate of ILM->RPE offset in pixels
        offset_now = latest_rpe_z_px - latest_ilm_z_px
        self._offset_hist.append(offset_now)
        if len(self._offset_hist) > self._offset_hist_len:
            self._offset_hist.pop(0)
        self.ilm_rpe_offset_px = float(np.median(self._offset_hist)) if len(self._offset_hist) >= 3 else offset_now

        if not self.calib_ready:
            return

        try:
            # LSTM horizon and minimal history
            num_learning_frames = 5
            seq_ilm = self.all_ilm_z[max(0, self.current_frame_count - num_learning_frames):]

            # (A) LSTM predicts *ILM* next px; then map ILM->RPE via learned offset
            if len(seq_ilm) >= num_learning_frames:
                p_ILM_next_px = float(self.wave_predict([np.asarray(seq_ilm)]))

                # Autoregressive: Predict one more step ahead
                seq_ilm_next = seq_ilm[1:] + [p_ILM_next_px]  # Shift and append first prediction
                p_ILM_next2_px = float(self.wave_predict([np.asarray(seq_ilm_next)]))
            else:
                p_ILM_next_px = latest_ilm_z_px
                p_ILM_next2_px = latest_ilm_z_px  # Fallback

            # Convert predicted ILM to predicted RPE using fixed offset (robust median)
            p_RPE_next_px = p_ILM_next_px + self.ilm_rpe_offset_px
            p_RPE_next2_px = p_ILM_next2_px + self.ilm_rpe_offset_px

            self.latest_rpe_z = p_RPE_next_px

            # Current and predicted RPE in meters
            current_z_r_mm = float(self.calib_model.transform(latest_rpe_z_px))
            # print("current robot tip distance to rpe is : ", self.position[2] - current_z_r_mm)
            pred_z_r_mm = float(self.calib_model.transform(p_RPE_next_px))
            pred2_z_r_mm = float(self.calib_model.transform(p_RPE_next2_px))

            # Dynamically set dt_prev for ~target number of steps
            dt_prev = max(self.lstm_horizon_s / self.num_prev_steps_target, 0.001)  # Small min to avoid div-zero

            # IMPROVED: Quadratic preview over LSTM horizon using two-step prediction
            num_prev_steps = int(self.lstm_horizon_s / dt_prev) + 1
            t_seq = np.linspace(0, self.lstm_horizon_s, num_prev_steps)
            dt_h = self.lstm_horizon_s  # Horizon for one step (avg_oct_dt)

            # Quadratic coefficients: z(t) = a t^2 + b t + c
            # Fits: z(0) = current_z_r_mm, z(dt_h) = pred_z_r_mm, z(2*dt_h) = pred2_z_r_mm
            c = current_z_r_mm
            e1 = pred_z_r_mm - c
            e2 = pred2_z_r_mm - c
            if abs(dt_h) < 1e-6:  # Avoid div-zero fallback to linear
                a = 0.0
                b = 0.0
            else:
                a = (e2 - 2 * e1) / (2 * dt_h**2)
                b = (e1 - a * dt_h**2) / dt_h

            # Sanity check: If predictions unstable (e.g., extreme acceleration), fallback to linear
            accel_max = 10.0  # m/s^2 example threshold for breath motion; tune as needed
            if abs(2 * a) > accel_max:
                a = 0.0
                b = e1 / dt_h  # Revert to constant velocity

            z_seq = c + b * t_seq + a * t_seq**2
            v_seq = b + 2 * a * t_seq

            t0 = self.last_oct_time
            self.predictor.set_preview(t0, dt_prev, z_seq, v_seq)

            # Correct residual KF with *current* RPE observation (segmentation confidence included)
            self.predictor.update_with_oct(current_z_r_mm, seg_conf=self.seg_conf, t_img=t0)
            self.oct_update_ready = True

        except Exception as e:
            rospy.logwarn(f"OCT preview/update failed: {e}")

    def update_segmented_needle_pos(self, data: Vector3):
        latest_needle_pos = [float(data.x), float(data.y), float(data.z)]
        self.segmented_needle_pos.append(latest_needle_pos)
        self.new_tip_received = True

        if self.num_preparation_frames is None or self.current_frame_count <= self.num_preparation_frames or not self.calib_ready:
            self.transformed_needle_tip_pub.publish(0,0,0)
        else:
            self.transformed_needle_tip_pub.publish(0, 0, self.calib_model.inverse_transform(self.position[2]))

    def update_contact_state(self, F):
        """Maintain contact detection hysteresis."""
        now = time.time()
        if not self.in_contact:
            if F >= self.F_on:
                self.contact_on_time = self.contact_on_time or now
                if now - self.contact_on_time >= self.contact_on_dwell:
                    self.in_contact = True
                    self.contact_off_time = None
            else:
                self.contact_on_time = None
        else:
            if F <= self.F_off:
                self.contact_off_time = self.contact_off_time or now
                if now - self.contact_off_time >= self.contact_off_dwell:
                    self.in_contact = False
                    self.contact_on_time = None
            else:
                self.contact_off_time = None

    def update_pedal_val(self, data: Float64MultiArray):
        self.pedalValue = data.data[0]

    def update_tip_force(self, data: Float64MultiArray):
        raw_force = float(data.data[0])  # N
        if self.filtered_tip_force is None:
            self.filtered_tip_force = raw_force
        else:
            self.filtered_tip_force = self.ema_alpha * raw_force + (1.0 - self.ema_alpha) * self.filtered_tip_force

        self.all_tip_force.append(data.data)
        self.all_filtered_tip_force.append(self.filtered_tip_force)

        self.update_contact_state(self.filtered_tip_force or 0.0)

        if self.position is not None and self.calib_ready:
            z_tip_mm = self.position[2]
            try:
                self.predictor.update_with_force(
                    F_N=self.filtered_tip_force,
                    z_tip_mm=z_tip_mm,
                    in_contact=self.in_contact,
                    t_meas=time.time()
                )
            except Exception as e:
                rospy.logwarn(f"Predictor force update failed: {e}")

    # ---------------- Helpers ----------------

    def shutdown_hook(self):
        zero_vel = Vector3(x=0.0, y=0.0, z=0.0)
        self.pub_tip_vel.publish(zero_vel)
        rospy.loginfo("Shutdown initiated: Sent zero velocity command.")

    def estimate_window_value(self, data):
        data = np.asarray(data)
        if data.size == 0:
            return 0.0
        q1 = np.percentile(data, 25)
        q3 = np.percentile(data, 75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        filtered_data = data[(data >= lower_bound) & (data <= upper_bound)]
        return float(np.median(filtered_data if filtered_data.size > 0 else data))

    def wave_predict(self, x_value):
        """Predict ILM depth with the trained network."""
        input_tensor = torch.tensor(self.normalize_input(x_value)[0], dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
        with torch.no_grad():
            predicted_ilm_depth = self.wave_fitter(input_tensor).squeeze().numpy()

        # for customized RBF
        # predicted_ilm_depth = self.wave_fitter.predict(self.normalize_input(x_value))

        return self.denormalize_output(predicted_ilm_depth)


    def normalize_input(self, data):
        return [self.scalar_normal_obj.fit_transform(file_data.reshape(-1, 1)).flatten() for file_data in data]

    def denormalize_output(self, data):
        return self.scalar_normal_obj.inverse_transform(data.reshape(-1, 1)).flatten()

    @staticmethod
    def check_if_reaches_target(current_pos, target_pos, atol_mm=0.01):
        if np.linalg.norm(current_pos - target_pos) < atol_mm:
            return True
        return False

    def setup_workflow_loop(self):
        """Prepare timing and counters for workflow."""
        ros_hz = 100.0
        rate = rospy.Rate(ros_hz)
        self.dt = 1.0 / ros_hz
        self.num_preparation_frames = max(self.learning_frames + 5, 12)
        self.phase = 0
        self.buffer_start = None
        self.is_first_time_prep = True
        self.next_step_pos_robot_frame = None
        self.prev_v_user_snapshot = 0.0
        self.prev_pedal_snapshot = 0.0
        return rate

    def get_robot_z(self):
        """Return current robot tip z position."""
        return float(self.position[2]) if self.position is not None else 0.0

    def estimate_tip_velocity(self, p_rob):
        """Update internal tip velocity estimate."""
        if self.prev_p_rob is None:
            v_tip_est = 0.0
        else:
            v_tip_est = (p_rob - self.prev_p_rob) / max(self.dt, 1e-3)
        self.prev_p_rob = p_rob
        return v_tip_est

    def get_force_measurement(self):
        """Return filtered tip force measurement."""
        return float(self.filtered_tip_force or 0.0)

    def update_predictor_state(self, loop_start):
        """Step predictor when ready."""
        if self.calib_ready and self.oct_update_ready:
            self.kf_ready = True
            return self.predictor.step(self.dt, now=loop_start)
        return None, None

    def track_robot_delta(self, p_rob):
        """Refresh target delta when user releases control."""
        if not self.calib_ready or not self.all_rpe_z:
            return
        z_px_from_robot = self.calib_model.inverse_transform(p_rob)
        if abs(self.prev_v_user_snapshot) < 1e-10 and abs(self.v_user) > 1e-10:
            return
        if abs(self.prev_v_user_snapshot) > 1e-10 and abs(self.v_user) < 1e-10:
            self.last_delta_px = self.all_rpe_z[-1] - float(z_px_from_robot)
            self.last_delta_mm = p_rob - self.calib_model.transform(self.all_rpe_z[-1])

    def run_phase_logic(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Dispatch workflow state machine."""
        if self.current_frame_count == 0:
            return 0.0
        handlers = {
            0: self.phase_preparation_and_calibration,
            1: self.phase_move_to_prep,
            2: self.phase_pre_contact,
            3: self.phase_transition,
            4: self.phase_post_contact,
        }
        handler = handlers.get(self.phase, self.phase_preparation_and_calibration)
        return handler(p_rob, z_r_hat, v_z_hat, F_meas)

    def phase_preparation_and_calibration(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Collect data for calibration and fit mapping."""
        v_cmd = 0.0
        if not self.all_ilm_z or not self.all_rpe_z:
            return v_cmd
        current_frame_count = self.current_frame_count
        current_ilm_z = self.all_ilm_z[-1]

        if current_frame_count < self.num_preparation_frames and self.new_tip_received and self.new_ilm_received:
            self.new_tip_received = False
            self.new_ilm_received = False

            if current_ilm_z > self.ilm_max_z:
                self.ilm_max_z = current_ilm_z
            if current_ilm_z < self.ilm_min_z:
                self.ilm_min_z = current_ilm_z

            if current_frame_count >= self.learning_frames + self.predict_after_secs:
                start_idx = current_frame_count - self.learning_frames - self.predict_after_secs
                end_idx = current_frame_count - self.predict_after_secs
                learning_frames_ilm = self.all_ilm_z[start_idx:end_idx]
                curr_pred = self.wave_predict([np.asarray(learning_frames_ilm)])
                err = float(curr_pred - current_ilm_z)
                self.preparation_report_error += err ** 2
                self.max_error = max(self.max_error, abs(err))

        elif current_frame_count >= self.num_preparation_frames and not self.prep_report_complete:
            self.prep_report_complete = True
            num_errs = max(1, current_frame_count - self.learning_frames - self.predict_after_secs)
            RMSE_report = (self.preparation_report_error / num_errs) ** 0.5
            self.ilm_mean_z = (self.ilm_max_z + self.ilm_min_z) / 2.0
            rospy.loginfo(
                f'[Prep] RMSE(px): {RMSE_report:.3f} | MaxErr(px): {self.max_error:.3f} | ILMmean(px): {self.ilm_mean_z:.2f}')

            if len(self.segmented_needle_pos) == 0:
                rospy.logwarn("No needle positions collected; aborting.")
                self.insertion_stop_pub.publish(True)
                self.insertion_complete_pub.publish(True)
                self.insertion_complete = True
                return v_cmd

            estimated_needle_pos = estimate_best_position(np.asarray(self.segmented_needle_pos)[:, 1])

            if estimated_needle_pos >= 600:
                print("est needle pos is : ", estimated_needle_pos)
                print("seg result is :", self.segmented_needle_pos)
                print("Needle position sanity check failed.")
                self.insertion_stop_pub.publish(True)
                self.insertion_complete_pub.publish(True)
                self.insertion_complete = True
                return v_cmd

            self.calib_model.fit(estimated_needle_pos, p_rob, transformation_ratio=self.calib_ratio_mm_per_px)
            self.calib_ready = True
            self.calibration_complete_pub.publish(self.calib_ready)
            print(f'Calibration complete {self.calib_model.a}, {self.calib_model.b}, {self.calib_model.c}. '
                  f'needle_still_pos: {estimated_needle_pos}')
            self.phase = 1
            self.delta_mm = self.prep_dist * self.calib_ratio_mm_per_px

        return v_cmd

    def phase_move_to_prep(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Drive robot to prep location."""
        v_cmd = 0.0
        if self.is_first_time_prep:
            rospy.loginfo('Moving to prep location…')
            self.is_first_time_prep = False

        next_step_pos = self.ilm_min_z - self.prep_dist_ilm
        self.next_step_pos_robot_frame = self.calib_model.transform(next_step_pos)

        if self.check_if_reaches_target(p_rob, self.next_step_pos_robot_frame, atol_mm=0.01):
            self.prep_location_complete = True
            rospy.loginfo("Prep location reached.")
            self.phase = 2
        else:
            v_vis = poly_speed_control(p_rob, self.next_step_pos_robot_frame, vel_gain=5.0, max_vel=self.max_speed)
            v_cmd = float(np.clip(v_vis, -self.max_speed, self.max_speed))

        return v_cmd

    def phase_pre_contact(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Track RPE and advance until contact is detected."""
        v_cmd = 0.0

        if self.new_ilm_received:
            self.new_tip_received = False
            self.new_ilm_received = False
            next_step_pos = self.latest_rpe_z - self.last_delta_px
            self.next_step_pos_robot_frame = self.calib_model.transform(next_step_pos)

        if self.kf_ready and z_r_hat is not None:
            target_pos_mm = z_r_hat + self.last_delta_mm
        else:
            target_pos_mm = self.next_step_pos_robot_frame

        if abs(self.v_user) < 1e-10 and self.pedalValue < 15:
            if self.next_step_pos_robot_frame is not None:
                if self.kf_ready and target_pos_mm is not None:
                    v_vis = poly_speed_control(p_rob, target_pos_mm, vel_gain=5.0, max_vel=self.max_speed)
                else:
                    v_vis = poly_speed_control(p_rob, self.next_step_pos_robot_frame, vel_gain=5.0, max_vel=self.max_speed)
                v_cmd = float(np.clip(v_vis, -self.max_speed, self.max_speed))
        else:
            v_cmd = float(np.clip(self.v_user, -self.max_speed, self.max_speed))

        if self.in_contact:
            self.phase = 3
            self.buffer_start = time.time()
            self.force_buffer.clear()
            self.delta_buffer.clear()
            self.post_user_update_count = 0

        return v_cmd

    def phase_transition(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Gather force/delta statistics during transition."""
        v_cmd = 0.0
        z_px_from_robot = self.calib_model.inverse_transform(p_rob)
        tip_robot = self.calib_model.transform(z_px_from_robot)
        current_delta_mm = tip_robot - z_r_hat

        if abs(self.v_user) > 1e-5 or self.pedalValue > 15:
            v_cmd = float(np.clip(self.v_user, -self.max_speed, self.max_speed))
            self.force_buffer.append(F_meas)
            self.delta_buffer.append(current_delta_mm)
            self.post_user_update_count = 0
        else:
            if self.post_user_update_count < self.max_post_updates:
                self.force_buffer.append(F_meas)
                self.delta_buffer.append(current_delta_mm)
                self.post_user_update_count += 1
                self.target_force = self.estimate_window_value(self.force_buffer)
                self.delta_mm = self.estimate_window_value(self.delta_buffer)
            else:
                if len(self.force_buffer) > 0:
                    self.target_force = self.estimate_window_value(self.force_buffer)
                    self.delta_mm = self.estimate_window_value(self.delta_buffer)
                self.force_baseline = self.target_force
                self.phase = 4

        if not self.in_contact and F_meas < (self.F_off - self.margin_F):
            self.phase = 2

        return v_cmd

    def phase_post_contact(self, p_rob, z_r_hat, v_z_hat, F_meas):
        """Blend vision and force control once in contact."""
        v_cmd = 0.0
        print("target_force is: ", self.target_force)
        next_step_pos = self.latest_rpe_z - self.last_delta_px
        self.next_step_pos_robot_frame = self.calib_model.transform(next_step_pos)
        target_pos_mm = z_r_hat + self.delta_mm
        v_vis = poly_speed_control(p_rob, target_pos_mm, vel_gain=5.0, max_vel=self.max_speed) + v_z_hat

        v_force_raw, _, _ = self.force_adaptive(F_meas, self.target_force, self.dt, time.time())
        eF = abs(F_meas - self.target_force)
        on_margin = eF <= self.margin_F
        safety_margin_mm = 0.1
        current_gap_mm = p_rob - z_r_hat
        too_close = current_gap_mm < (self.delta_mm - safety_margin_mm)

        if not on_margin:
            self.out_margin_time += self.dt
        else:
            self.out_margin_time = 0.0

        if too_close:
            self.closing_gap_time += self.dt
        else:
            self.closing_gap_time = 0.0

        adjusted = False
        if self.out_margin_time >= self.dwell_threshold:
            self.w_force += self.step_adjust
            adjusted = True
            self.out_margin_time = 0.0

        if adjusted:
            total = self.w_vis + self.w_force
            self.w_vis /= total
            self.w_force /= total
            self.w_vis = max(self.w_vis, self.min_weight)
            self.w_force = max(self.w_force, self.min_weight)
            total = self.w_vis + self.w_force
            self.w_vis /= total
            self.w_force /= total

        print("force weight is:", self.w_force)
        print("vision weight is: ", self.w_vis)

        if abs(self.v_user) < 1e-5 and self.pedalValue < 15:
            v_fused = self.w_vis * v_vis + self.w_force * v_force_raw
            v_cmd = float(np.clip(v_fused, -self.max_speed, self.max_speed))
        else:
            self.force_buffer.clear()
            self.delta_buffer.clear()
            v_cmd = float(np.clip(self.v_user, -self.max_speed, self.max_speed))
            if not self.in_contact and F_meas < (self.F_off - self.margin_F):
                self.phase = 2
            else:
                self.phase = 3

        return v_cmd

    def apply_safety_limits(self, v_cmd, F_meas):
        """Clamp outputs with force guard."""
        if F_meas >= 0.008:
            print("Force that is not suppose to be: ", F_meas)
            v_cmd = 0.0
        if not np.isfinite(v_cmd):
            v_cmd = 0.0
        return v_cmd

    def publish_velocity(self, v_cmd):
        """Send velocity command to the robot."""
        print("calculated Velocity is: ", v_cmd)
        print("Now is Phase: ", self.phase)
        self.pub_tip_vel.publish(Vector3(x=0.0, y=0.0, z=float(v_cmd)))

    # ----- Adaptive force control (replaced stiffness-aware PI) -----
    def force_adaptive(self, F_meas, F_target, dt, current_time):
        """
        Adaptive force control logic ported from aoqi_adaptive_force_try.py.
        Returns v_force_raw (m/s).
        """
        # Activate adaptive if not active and error exceeds margin
        if not self.adaptive_active:
            error = F_meas - self.force_baseline
            if abs(error) > self.margin_F:
                self.adaptive_active = True
                self.t0 = current_time
                self.delta = error
                self.prev_time = current_time
                return 0.0, 0.0, 0.0  # Initial zero velocity on activation

        if self.t0 is None or self.prev_time is None: return 0.0, 0.0, 0.0

        # Adaptive loop
        elapsed = max(current_time - self.t0, 1e-3)
        FS_desired = self.force_baseline + self.delta * np.exp(-self.a * elapsed)
        FS_desired_dot = -self.a * self.delta * np.exp(-self.a * elapsed)

        force_error = F_meas - FS_desired
        dt_local = max(current_time - self.prev_time, 1e-3)

        # Update adaptive gain
        gamma_hat_dot = -self.alpha * FS_desired_dot * force_error
        self.gamma_hat += gamma_hat_dot * dt_local

        # Desired velocity
        v_raw = 1000*(self.gamma_hat * FS_desired_dot + self.k_f * force_error)
        self.prev_time = current_time

        # Deactivate if back within margin
        if abs(F_meas - self.force_baseline) <= self.margin_F:
            self.adaptive_active = False
            v_raw = 0.0

        # Clamp velocity
        v_raw = np.clip(v_raw, -self.max_speed, self.max_speed)

        return v_raw, 0.0, 0.0

    # ---------------- Main workflow ----------------

    def start_workflow(self):
        """Run the main ROS workflow loop."""
        rospy.loginfo("Starting workflow...")
        time.sleep(0.1)

        rate = self.setup_workflow_loop()

        while not rospy.is_shutdown() and not self.insertion_complete:
            loop_start = time.time()
            p_rob = self.get_robot_z()
            self.estimate_tip_velocity(p_rob)
            F_meas = self.get_force_measurement()
            z_r_hat, v_z_hat = self.update_predictor_state(loop_start)

            if self.calib_ready:
                self.track_robot_delta(p_rob)

            v_cmd = self.run_phase_logic(p_rob, z_r_hat, v_z_hat, F_meas)
            v_cmd = self.apply_safety_limits(v_cmd, F_meas)
            self.publish_velocity(v_cmd)

            self.prev_pedal_snapshot = self.pedalValue
            self.prev_v_user_snapshot = self.v_user
            rate.sleep()

        rospy.signal_shutdown("Exit.")
