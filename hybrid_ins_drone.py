#!/usr/bin/env python3
"""
hybrid_ins_drone.py

Simple ready-to-run example:
- Simulate a planar drone (x,y,vx,vy,yaw)
- IMU: accelerometer in body frame (ax_body, ay_body) and gyro yaw_rate
- Time-varying accel bias; NN predicts accel bias from short IMU window
- EKF uses NN bias predictions online to correct IMU and estimate pose

Dependencies:
- numpy, scipy, matplotlib, torch

Run:
$ pip install numpy scipy matplotlib torch
$ python hybrid_ins_drone.py
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import math
np.random.seed(0)
torch.manual_seed(0)

##############
# Simulation #
##############

def simulate_trajectory(T=60.0, dt=0.02):
    """Simulate a nice 2D trajectory (figure-8-ish) with yaw dynamics."""
    t = np.arange(0, T, dt)
    n = len(t)
    # Parametric figure-8 positions
    x = 5.0 * np.sin(0.2 * t)
    y = 5.0 * np.sin(0.4 * t) * 0.6
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    # yaw oriented along velocity direction (with smoothing)
    yaw = np.arctan2(vy, vx)
    yaw = np.unwrap(yaw)
    # accelerations in world frame
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    pos = np.vstack([x, y]).T
    vel = np.vstack([vx, vy]).T
    acc = np.vstack([ax, ay]).T
    return t, pos, vel, acc, yaw

def body_acc_from_world(acc_world, yaw, gravity=np.array([0.0, 0.0, -9.81])):
    """
    Convert planar accelerations (ax,ay) in world to body frame accelerometer readings.
    This is a simplification: we ignore roll/pitch (assume small) and gravity along z.
    We'll output ax_body, ay_body (2D).
    """
    n = acc_world.shape[0]
    acc_body = np.zeros_like(acc_world)
    for i in range(n):
        rot = np.array([[np.cos(yaw[i]), np.sin(yaw[i])],
                        [-np.sin(yaw[i]), np.cos(yaw[i])]])  # world->body for planar
        acc_body[i] = rot.dot(acc_world[i])
    return acc_body

def make_noisy_imu(acc_body, yaw_rate_true, dt,
                   accel_bias_true, gyro_bias_true,
                   accel_noise_std=0.15, gyro_noise_std=0.01):
    """Add biases and noise to create IMU readings (ax_body, ay_body, yaw_rate)."""
    n = acc_body.shape[0]
    imu = np.zeros((n, 3))
    for i in range(n):
        ax = acc_body[i,0] + accel_bias_true[i,0] + np.random.randn()*accel_noise_std
        ay = acc_body[i,1] + accel_bias_true[i,1] + np.random.randn()*accel_noise_std
        gr = yaw_rate_true[i] + gyro_bias_true + np.random.randn()*gyro_noise_std
        imu[i] = np.array([ax, ay, gr])
    return imu

# Generate simulated data
T = 60.0
dt = 0.02
t, pos_gt, vel_gt, acc_world, yaw = simulate_trajectory(T=T, dt=dt)
n = len(t)
# yaw rate (derivative)
yaw_rate = np.gradient(yaw, dt)

# true time-varying accelerometer bias (a slowly varying 2D bias)
accel_bias_true = 0.1 * np.vstack([np.sin(0.05*t), np.cos(0.03*t)]).T  # shape (n,2)
gyro_bias_true = 0.005  # small constant bias

# body-frame accelerations (ideal)
acc_body = body_acc_from_world(acc_world, yaw)

# create noisy IMU
imu = make_noisy_imu(acc_body, yaw_rate, dt, accel_bias_true, gyro_bias_true,
                     accel_noise_std=0.12, gyro_noise_std=0.008)

# imu columns: 0=ax_body_meas,1=ay_body_meas,2=yaw_rate_meas

####################
# Prepare NN Model #
####################
# The NN will predict current accelerometer bias from a short window of recent IMU readings.
WINDOW = 25  # ~0.5 s window (25 * 0.02 = 0.5s)
INPUT_DIM = 3  # ax, ay, yaw_rate measured
PRED_DIM = 2   # predict ax_bias, ay_bias

# Build dataset: for each time >= WINDOW, input = imu[t-WINDOW:t], target = accel_bias_true[t]
X = []
Y = []
for i in range(WINDOW, n):
    X.append(imu[i-WINDOW:i].flatten())  # window * 3
    Y.append(accel_bias_true[i])
X = np.array(X).astype(np.float32)
Y = np.array(Y).astype(np.float32)
# train/val split
split = int(0.8 * X.shape[0])
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
                          batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)),
                        batch_size=128, shuffle=False)

class BiasNet(nn.Module):
    def __init__(self, window, in_dim=3, hid=128, out_dim=2):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(window*in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, hid//2),
            nn.ReLU(),
            nn.Linear(hid//2, out_dim)
        )
    def forward(self, x):
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiasNet(WINDOW, INPUT_DIM, hid=128, out_dim=PRED_DIM).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

# Train for a small number of epochs (this is synthetic data; training is fast)
EPOCHS = 35
best_val = 1e9
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * xb.size(0)
    total_loss /= len(train_loader.dataset)
    # val
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)
            val_loss += loss_fn(pred, yb).item() * xb.size(0)
    val_loss /= len(val_loader.dataset)
    if val_loss < best_val:
        best_val = val_loss
        # Save a tiny in-memory copy (state_dict)
        best_state = model.state_dict()
    if epoch % 5 == 0 or epoch == EPOCHS-1:
        print(f"Epoch {epoch:02d} train_loss={total_loss:.6f} val_loss={val_loss:.6f}")
# load best
model.load_state_dict(best_state)
model.eval()

#########################
# Extended Kalman Filter
#########################
# State vector:
#   s = [x, y, vx, vy, yaw]
# We'll treat the corrected accelerometer (body frame) and gyro yaw_rate as control inputs.
# Process model: integrate velocity and yaw; velocities updated by rotated accel_body (corrected) into world frame.

def ekf_predict(x, P, u, dt, Q):
    """
    EKF predict step.
    x: state [5]
    P: cov 5x5
    u: control [ax_body_corr, ay_body_corr, yaw_rate_meas]
    Q: process noise cov (5x5)
    """
    ax_b, ay_b, yaw_rate = u
    yaw = x[4]
    # rotate accel body -> world
    c = math.cos(yaw); s = math.sin(yaw)
    Rbw = np.array([[c, -s],
                    [s,  c]])  # body->world (inverse of earlier)
    acc_world = Rbw.dot(np.array([ax_b, ay_b]))
    # integrate (simple Euler)
    x_pred = x.copy()
    x_pred[0] += x[2] * dt + 0.5 * acc_world[0] * dt*dt
    x_pred[1] += x[3] * dt + 0.5 * acc_world[1] * dt*dt
    x_pred[2] += acc_world[0] * dt
    x_pred[3] += acc_world[1] * dt
    x_pred[4] += yaw_rate * dt
    # Jacobian F (approx)
    F = np.eye(5)
    F[0,2] = dt
    F[1,3] = dt
    # partials from accel -> position/vel depend on yaw (through Rbw)
    # d acc_world / d yaw = d(Rbw)/d yaw * acc_body
    dR_dyaw = np.array([[-s, -c],
                        [ c, -s]])
    da_dyaw = dR_dyaw.dot(np.array([ax_b, ay_b]))
    F[0,4] += 0.5 * da_dyaw[0] * dt*dt
    F[1,4] += 0.5 * da_dyaw[1] * dt*dt
    F[2,4] += da_dyaw[0] * dt
    F[3,4] += da_dyaw[1] * dt
    # yaw influenced by yaw_rate (we treat yaw_rate as control)
    # Covariance
    P_pred = F.dot(P).dot(F.T) + Q
    return x_pred, P_pred, F

def ekf_update(x_pred, P_pred, z_gps, R_gps):
    """
    Simple position update: pretend we occasionally get a noisy position measurement (for eval).
    z_gps: [x_meas, y_meas] or None
    """
    if z_gps is None:
        return x_pred, P_pred
    H = np.zeros((2,5))
    H[0,0] = 1.0
    H[1,1] = 1.0
    y = z_gps - H.dot(x_pred)
    S = H.dot(P_pred).dot(H.T) + R_gps
    K = P_pred.dot(H.T).dot(np.linalg.inv(S))
    x_upd = x_pred + K.dot(y)
    P_upd = (np.eye(5) - K.dot(H)).dot(P_pred)
    return x_upd, P_upd

# Initialize state and covariance
x_est = np.array([pos_gt[0,0], pos_gt[0,1], vel_gt[0,0], vel_gt[0,1], yaw[0]])
P = np.diag([1.0,1.0,1.0,1.0,0.1])
# Process noise baseline
Q_base = np.diag([0.01,0.01,0.5,0.5,0.001])  # tune as needed
# measurement noise for occasional position fixes (not required by problem, used for eval)
R_gps = np.diag([1.0,1.0])

# Run EKF, using NN to predict bias online. We'll run from t=WINDOW..end
estimates = []
nn_preds = []
P_list = []
# For NN usage we need to feed windows; for first WINDOW steps we use zeros
for i in range(n):
    # prepare NN input
    if i >= WINDOW:
        x_nn = imu[i-WINDOW:i].flatten()[None,:].astype(np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(x_nn).to(device)
            pred_bias = model(x_t).cpu().numpy().ravel()
    else:
        pred_bias = np.array([0.0, 0.0])
    nn_preds.append(pred_bias.copy())
    # correct accel measurement using NN-predicted bias
    ax_meas = imu[i,0] - pred_bias[0]
    ay_meas = imu[i,1] - pred_bias[1]
    yaw_rate_meas = imu[i,2] - gyro_bias_true  # (we don't predict gyro bias here; assume known/estimated)
    # For simplicity, set process noise Q to baseline plus a term that depends on NN confidence (we'll use small const)
    Q = Q_base.copy()
    # Predict
    u = np.array([ax_meas, ay_meas, yaw_rate_meas])
    x_est, P, F = ekf_predict(x_est, P, u, dt, Q)
    # Optionally: occasional GPS-like measurement for stability: we'll use one every 1.0 s (just for eval/observability)
    if (i % int(1.0/dt)) == 0:
        zpos = pos_gt[i] + np.random.randn(2)*0.8  # noisy position
    else:
        zpos = None
    x_est, P = ekf_update(x_est, P, zpos, R_gps)
    estimates.append(x_est.copy())
    P_list.append(P.copy())

estimates = np.array(estimates)
nn_preds = np.array(nn_preds)

####################
# Evaluation & plots
####################
pos_est = estimates[:,0:2]
vel_est = estimates[:,2:4]
yaw_est = estimates[:,4]

# compute RMSE for position and velocity compared to ground truth (from i=0..n-1)
pos_rmse = np.sqrt(np.mean(np.sum((pos_est - pos_gt)**2, axis=1)))
vel_rmse = np.sqrt(np.mean(np.sum((vel_est - vel_gt)**2, axis=1)))
yaw_rmse = np.sqrt(np.mean((np.unwrap(yaw_est) - np.unwrap(yaw))**2))

print(f"\nFinal RMSE: pos={pos_rmse:.3f} m, vel={vel_rmse:.3f} m/s, yaw={yaw_rmse:.3f} rad")

# Plot trajectory
plt.figure(figsize=(10,5))
plt.subplot(1,2,1)
plt.plot(pos_gt[:,0], pos_gt[:,1], label='GT')
plt.plot(pos_est[:,0], pos_est[:,1], label='EKF+NN')
plt.axis('equal')
plt.legend(); plt.title('Trajectory (x,y)')
plt.subplot(1,2,2)
plt.plot(t, accel_bias_true[:,0], label='true bax')
plt.plot(t, nn_preds[:,0], label='nn pred bax')
plt.plot(t, accel_bias_true[:,1], label='true bay')
plt.plot(t, nn_preds[:,1], label='nn pred bay')
plt.legend(); plt.title('Accel bias true vs NN prediction')
plt.tight_layout()
plt.show()

# Optional: plot position error vs time
plt.figure(figsize=(8,4))
pos_err = np.linalg.norm(pos_est - pos_gt, axis=1)
plt.plot(t, pos_err)
plt.xlabel('time [s]'); plt.ylabel('position error [m]'); plt.title('Position Error over Time')
plt.grid(True)
plt.show()
