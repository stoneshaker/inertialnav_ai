"""
realtime_ins_scale.py
---------------------------------
Real-time 3D INS (Quaternion EKF)
 + NN bias + scale factor + adaptive noise
"""

import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation as R
import time

##############################################
# 1. Neural Network: Bias + Scale + Noise
##############################################
class BiasScaleNoiseNet(nn.Module):
    def __init__(self, window=50, in_dim=6, hidden=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(window * in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 14)
        )
    def forward(self, x): return self.fc(x)

# Instantiate NN (can later load trained weights)
model = BiasScaleNoiseNet()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

WINDOW = 50
IMU_BUFFER = np.zeros((WINDOW, 6), np.float32)

##############################################
# 2. Quaternion EKF (3D position, velocity)
##############################################
STATE_DIM = 10
Q_BASE = np.diag([0.01]*3 + [0.05]*3 + [1e-5]*4)
R_BASE = np.diag([1.0, 1.0, 1.0])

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
# 3. EKF State Initialization
##############################################
x_est = np.zeros(STATE_DIM)
x_est[6:10] = np.array([0, 0, 0, 1])
P = np.diag([1,1,1,1,1,1,0.01,0.01,0.01,0.01])

##############################################
# 4. Real-Time Loop Simulation
##############################################
dt = 0.01   # 100 Hz
last_gps = time.time()
gps_period = 1.0
sim_pos = np.zeros(3)

def get_imu_sample(t):
    # Replace this with your IMU driver
    acc = np.array([0.1*np.sin(0.5*t), 0.0, 0.0])
    gyro = np.array([0.0, 0.0, 0.2*np.cos(0.3*t)])
    return np.hstack([acc, gyro])

def get_gps_sample(pos_true):
    # Replace with your GPS source
    return pos_true + np.random.randn(3) * 1.0

print("Running real-time hybrid INS with scale factors... (Ctrl+C to stop)")
try:
    while True:
        start = time.time()
        # === 1. Read IMU ===
        imu_sample = get_imu_sample(time.time())
        IMU_BUFFER = np.roll(IMU_BUFFER, -1, axis=0)
        IMU_BUFFER[-1] = imu_sample

        # === 2. Neural network prediction ===
        if np.any(IMU_BUFFER):
            xin = torch.from_numpy(IMU_BUFFER.flatten()[None, :]).float().to(device)
            with torch.no_grad():
                pred = model(xin).cpu().numpy().ravel()
        else:
            pred = np.zeros(14)

        gyro_b, accel_b = pred[:3], pred[3:6]
        gyro_s, accel_s = pred[6:9], pred[9:12]
        q_scale, r_scale = pred[12], pred[13]

        Q = Q_BASE * (1 + torch.sigmoid(torch.tensor(q_scale)).item())
        Rm = R_BASE * (1 + torch.sigmoid(torch.tensor(r_scale)).item())

        # === 3. Apply bias + scale corrections ===
        acc_corr = (1 + accel_s) * (imu_sample[:3] - accel_b)
        gyro_corr = (1 + gyro_s) * (imu_sample[3:] - gyro_b)
        imu_corr = np.hstack([acc_corr, gyro_corr])

        # === 4. EKF Predict ===
        x_pred = propagate(x_est, imu_corr, dt)
        F = num_jac(propagate, x_est, imu_corr, dt)
        P = F @ P @ F.T + Q
        x_est = x_pred.copy()
        x_est[6:10] = quat_norm(x_est[6:10])

        # === 5. GPS Update (1 Hz) ===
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

        # === 6. Print / Publish ===
        pos, vel, quat = x_est[:3], x_est[3:6], x_est[6:10]
        print(f"Pos {pos.round(2)}  Vel {vel.round(2)}  Att(q) {quat.round(3)}")

        # === 7. Maintain real time ===
        elapsed = time.time() - start
        if elapsed < dt:
            time.sleep(dt - elapsed)

except KeyboardInterrupt:
    print("Stopped.")
