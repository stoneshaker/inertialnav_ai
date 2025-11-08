"""
realtime_ins.py
----------------
Real-time 3D inertial navigation using:
 - Quaternion EKF
 - Neural net adaptive bias/noise estimation
"""

import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation as R
import time

##############################################
#   1.  Neural Network for Bias & Noise      #
##############################################
class BiasNoiseNet(nn.Module):
    def __init__(self, window=50, in_dim=6, hidden=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(window * in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 8)
        )

    def forward(self, x):
        return self.fc(x)

# Load trained model (replace with your .pt file if available)
model = BiasNoiseNet()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

WINDOW = 50
IMU_BUFFER = np.zeros((WINDOW, 6), np.float32)

##############################################
#   2.  Quaternion-based EKF Implementation  #
##############################################
STATE_DIM = 10
Q_BASE = np.diag([0.01]*3 + [0.05]*3 + [1e-5]*4)
R_BASE = np.diag([1.0, 1.0, 1.0])  # GPS pos noise

def quat_mul(q, r):
    v1, w1 = q[:3], q[3]
    v2, w2 = r[:3], r[3]
    v = w1*v2 + w2*v1 + np.cross(v1, v2)
    w = w1*w2 - np.dot(v1, v2)
    return np.hstack([v, w])

def quat_norm(q): return q / np.linalg.norm(q)

def integrate_quat(q, omega, dt):
    theta = np.linalg.norm(omega * dt)
    if theta < 1e-8:
        dq = np.hstack([0.5 * omega * dt, 1.0])
    else:
        axis = omega * dt / theta
        dq = np.hstack([axis * np.sin(theta / 2), np.cos(theta / 2)])
    return quat_norm(quat_mul(dq, q))

def propagate(x, imu, dt):
    p, v, q = x[:3], x[3:6], x[6:10]
    acc_b, gyro = imu[:3], imu[3:]
    Rbw = R.from_quat(q).as_matrix()
    acc_w = Rbw @ acc_b + np.array([0, 0, -9.81])
    p2 = p + v * dt + 0.5 * acc_w * dt**2
    v2 = v + acc_w * dt
    q2 = integrate_quat(q, gyro, dt)
    return np.hstack([p2, v2, q2])

def num_jac(f, x, u, dt, eps=1e-5):
    fx = f(x, u, dt)
    n = x.size
    J = np.zeros((n, n))
    for i in range(n):
        xp = x.copy()
        xp[i] += eps
        J[:, i] = (f(xp, u, dt) - fx) / eps
    return J

##############################################
#   3.  Initialize EKF State                 #
##############################################
x_est = np.zeros(STATE_DIM)
x_est[6:10] = np.array([0, 0, 0, 1])  # quaternion
P = np.diag([1,1,1,1,1,1,0.01,0.01,0.01,0.01])

##############################################
#   4.  Real-Time Loop                      #
##############################################
dt = 0.01  # 100 Hz IMU
last_gps = time.time()
gps_period = 1.0  # seconds
sim_pos = np.zeros(3)

def get_imu_sample(t):
    # Replace this with your IMU callback (acc, gyro)
    acc = np.array([0.0, 0.0, 0.0])
    gyro = np.array([0.0, 0.0, 0.0])
    # Add simulated drift for testing
    acc[0] = 0.2 * np.sin(0.5 * t)
    gyro[2] = 0.1 * np.cos(0.3 * t)
    return np.hstack([acc, gyro])

def get_gps_sample(pos_true):
    # Replace with your GPS callback
    return pos_true + np.random.randn(3) * 1.0

print("Running real-time hybrid INS... (Ctrl+C to stop)")
try:
    while True:
        start = time.time()
        # === 1. Read IMU ===
        imu_sample = get_imu_sample(time.time())
        IMU_BUFFER = np.roll(IMU_BUFFER, -1, axis=0)
        IMU_BUFFER[-1] = imu_sample

        # === 2. NN predicts biases and noise scaling ===
        if np.any(IMU_BUFFER):
            x_in = torch.from_numpy(IMU_BUFFER.flatten()[None,:]).float().to(device)
            with torch.no_grad():
                pred = model(x_in).cpu().numpy().ravel()
        else:
            pred = np.zeros(8)
        gyro_b, accel_b = pred[:3], pred[3:6]
        q_scale, r_scale = pred[6], pred[7]
        Q = Q_BASE * (1 + torch.sigmoid(torch.tensor(q_scale)).item())
        Rm = R_BASE * (1 + torch.sigmoid(torch.tensor(r_scale)).item())

        # === 3. EKF predict ===
        imu_corr = imu_sample.copy()
        imu_corr[:3] -= accel_b
        imu_corr[3:] -= gyro_b
        x_pred = propagate(x_est, imu_corr, dt)
        F = num_jac(propagate, x_est, imu_corr, dt)
        P = F @ P @ F.T + Q
        x_est = x_pred.copy()
        x_est[6:10] = quat_norm(x_est[6:10])

        # === 4. GPS update (simulate at 1 Hz) ===
        if time.time() - last_gps > gps_period:
            last_gps = time.time()
            sim_pos += x_est[3:6] * gps_period
            z = get_gps_sample(sim_pos)
            H = np.zeros((3, STATE_DIM))
            H[0,0] = H[1,1] = H[2,2] = 1
            y = z - H @ x_est
            S = H @ P @ H.T + Rm
            K = P @ H.T @ np.linalg.inv(S)
            x_est += K @ y
            P = (np.eye(STATE_DIM) - K @ H) @ P
            x_est[6:10] = quat_norm(x_est[6:10])

        # === 5. Publish / print ===
        print(f"Pos: {x_est[:3]}, Vel: {x_est[3:6]}, Att(q): {x_est[6:10]}")

        # === 6. Sleep to maintain real time ===
        elapsed = time.time() - start
        if elapsed < dt:
            time.sleep(dt - elapsed)

except KeyboardInterrupt:
    print("Stopped.")
