#!/usr/bin/env python3
"""
realtime_lstm_ukf_ins.py

Real-time LSTM + UKF INS inference:
 - Loads LSTM model trained to predict:
     gyro_bias(3), accel_bias(3), gyro_scale(3), accel_scale(3), q_scale(1), r_scale(1)
 - Uses a rolling IMU window (WINDOW timesteps) as LSTM input each tick
 - Corrects IMU reading with predicted bias & scale
 - Adapts UKF process noise Q and GPS R using predicted q_scale / r_scale
 - UKF state: [pos(3), vel(3), quat(4)] (quat order: x,y,z,w)
 - Replace get_imu_sample and get_gps_sample with actual sensor callbacks
"""

import time
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation as R
from filterpy.kalman import UnscentedKalmanFilter as UKF
from filterpy.kalman import MerweScaledSigmaPoints

# ---------------------------
# Config
# ---------------------------
WINDOW = 50           # must match training window
DT = 0.01             # IMU rate (s) -> 100 Hz
GPS_PERIOD = 1.0      # seconds for GPS fixes
STATE_DIM = 10        # pos(3), vel(3), quat(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Base noise covariances (tunable)
Q_BASE = np.diag([0.01,0.01,0.01,   # pos-process (small)
                  0.05,0.05,0.05,   # vel-process
                  1e-6,1e-6,1e-6,1e-6])  # quat-process (small)
R_BASE = np.diag([1.0, 1.0, 1.0])  # GPS position noise (m^2)

# ---------------------------
# LSTM Model (must match training)
# ---------------------------
class BiasScaleQR_LSTM(nn.Module):
    def __init__(self, in_dim=6, hidden=128, layers=2, out_dim=14):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden//2),
            nn.ReLU(),
            nn.Linear(hidden//2, out_dim)
        )
    def forward(self, x):
        # x: [B, T, 6]
        _, (h_n, _) = self.lstm(x)
        out = self.head(h_n[-1])
        return out

# load model (assumes file exists in working dir)
MODEL_PATH = "bias_scale_qr_lstm.pt"
model = BiasScaleQR_LSTM().to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ---------------------------
# UKF helper functions
# ---------------------------
def quat_normalize(q):
    return q / np.linalg.norm(q)

def quat_mul(q, r):
    # q, r: [x,y,z,w]
    qv, qw = q[:3], q[3]
    rv, rw = r[:3], r[3]
    v = qw*rv + rw*qv + np.cross(qv, rv)
    w = qw*rw - np.dot(qv, rv)
    return np.hstack([v, w])

def integrate_quat(q, omega, dt):
    # omega: body angular rate (3)
    theta = np.linalg.norm(omega * dt)
    if theta < 1e-8:
        dq = np.hstack([0.5*omega*dt, 1.0])
    else:
        axis = (omega*dt) / theta
        dq = np.hstack([axis*np.sin(theta/2.0), np.cos(theta/2.0)])
    q_new = quat_mul(dq, q)
    return quat_normalize(q_new)

def state_transition_fn(x, dt, imu_meas):
    """
    UKF state transition function f(x) where imu_meas is treated as a time-varying
    external input. For the filterpy UKF we will wrap this as lambda state: f(state).
    State: [p(3), v(3), q(4)].
    """
    p = x[0:3].copy()
    v = x[3:6].copy()
    q = x[6:10].copy()
    acc_b = imu_meas[0:3]
    omega = imu_meas[3:6]
    Rbw = R.from_quat(q).as_matrix()  # body -> world
    acc_w = Rbw.dot(acc_b) + np.array([0,0,-9.81])
    p2 = p + v*dt + 0.5*acc_w*(dt**2)
    v2 = v + acc_w*dt
    q2 = integrate_quat(q, omega, dt)
    x2 = np.hstack([p2, v2, q2])
    return x2

def ukf_fx_factory(imu_meas, dt):
    # returns a function f(x) suitable for UKF (captures current imu_meas & dt)
    return lambda x: state_transition_fn(x, dt, imu_meas)

def hx(x):
    # measurement function: return position only
    return x[0:3]

# ---------------------------
# Initialize UKF
# ---------------------------
# sigma points for UKF
points = MerweScaledSigmaPoints(n=STATE_DIM, alpha=0.001, beta=2.0, kappa=0.0)

ukf = UKF(dim_x=STATE_DIM, dim_z=3, fx=None, hx=hx, dt=DT, points=points)
# initial state: zeros pos/vel, quaternion identity (x,y,z,w)=(0,0,0,1)
ukf.x = np.zeros(STATE_DIM)
ukf.x[6:10] = np.array([0.,0.,0.,1.])
# initial cov
ukf.P = np.diag([1.0]*3 + [1.0]*3 + [1e-2]*4)
# default process & measurement R (will be adapted each step)
ukf.Q = Q_BASE.copy()
ukf.R = R_BASE.copy()

# ---------------------------
# IMU window buffer & helpers
# ---------------------------
imu_buffer = np.zeros((WINDOW, 6), dtype=np.float32)

def softplus(x):
    return np.log1p(np.exp(x))

# ---------------------------
# Sensor callbacks (replace with real sensors)
# ---------------------------
def get_imu_sample(t):
    # replace with real IMU reading (ax,ay,az, gx,gy,gz)
    # simple synthetic signal for testing:
    ax = 0.05*np.sin(0.6*t)
    ay = 0.02*np.sin(0.4*t)
    az = -9.81 + 0.01*np.cos(0.3*t)
    gx = 0.01*np.cos(0.5*t)
    gy = 0.005*np.sin(0.7*t)
    gz = 0.02*np.cos(0.2*t)
    return np.array([ax, ay, az, gx, gy, gz], dtype=np.float32)

gps_true_pos = np.zeros(3)
def get_gps_sample(true_pos):
    # replace with real GPS reading
    return true_pos + np.random.randn(3) * 1.0

# ---------------------------
# Real-time loop
# ---------------------------
print("Starting real-time LSTM+UKF INS. Ctrl-C to stop.")
last_gps = time.time()
sim_time = 0.0
dt = DT
gps_period = GPS_PERIOD

try:
    while True:
        t0 = time.time()
        # 1) read IMU
        imu_sample = get_imu_sample(sim_time)
        # shift buffer and append
        imu_buffer[:-1] = imu_buffer[1:]
        imu_buffer[-1] = imu_sample

        # 2) run LSTM on window -> predict parameters
        # model input shape [B, T, 6]
        with torch.no_grad():
            x_in = torch.from_numpy(imu_buffer[None,:,:]).to(DEVICE)  # batch 1
            pred = model(x_in).cpu().numpy().ravel()  # length 14

        # decode outputs
        gyro_bias = pred[0:3]
        accel_bias = pred[3:6]
        gyro_scale = pred[6:9]
        accel_scale = pred[9:12]
        q_scale_raw = pred[12]
        r_scale_raw = pred[13]
        # convert raw scalars to positive scaling using softplus (or sigmoid)
        q_scale = softplus(q_scale_raw)   # positive
        r_scale = softplus(r_scale_raw)

        # 3) correct IMU: apply bias & scale
        acc_corr = (1.0 + accel_scale) * (imu_sample[0:3] - accel_bias)
        gyro_corr = (1.0 + gyro_scale) * (imu_sample[3:6] - gyro_bias)
        imu_corr = np.hstack([acc_corr, gyro_corr])

        # 4) update UKF process noise Q and measurement noise R from q_scale / r_scale
        ukf.Q = Q_BASE * (1.0 + float(q_scale))  # scale whole matrix
        ukf.R = R_BASE * (1.0 + float(r_scale))

        # 5) UKF predict step (fx depends on imu_corr)
        ukf.fx = ukf_fx_factory(imu_corr, dt)  # set fx to capture current imu input
        ukf.predict()

        # 6) optionally GPS update at 1 Hz
        if (time.time() - last_gps) >= gps_period:
            last_gps = time.time()
            # for demo, we propagate a dummy true position using ukf velocity; replace with ground truth if available
            gps_true_pos += ukf.x[3:6] * gps_period
            z = get_gps_sample(gps_true_pos)
            ukf.update(z)

        # 7) publish / print state
        pos = ukf.x[0:3]
        vel = ukf.x[3:6]
        quat = ukf.x[6:10]  # x,y,z,w
        print(f"[t={sim_time:.2f}] pos={pos.round(3)} vel={vel.round(3)} quat={quat.round(4)} q_scale={q_scale:.3f} r_scale={r_scale:.3f}")

        # 8) wait to maintain real-time
        sim_time += dt
        elapsed = time.time() - t0
        if elapsed < dt:
            time.sleep(dt - elapsed)

except KeyboardInterrupt:
    print("Stopped by user.")
