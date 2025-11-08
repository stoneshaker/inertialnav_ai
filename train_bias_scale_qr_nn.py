#!/usr/bin/env python3
"""
train_bias_scale_qr_nn.py

Train a neural network to estimate:
 - gyro bias (3)
 - accel bias (3)
 - gyro scale (3)
 - accel scale (3)
 - q_scale (1)  -> process noise scaling
 - r_scale (1)  -> measurement noise (GPS) scaling

from synthetic 3D IMU + GPS sequences.

Output saved: bias_scale_qr_net.pt
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

# reproducibility
np.random.seed(0)
torch.manual_seed(0)

############################
# 1) Simulation utilities
############################
def simulate_3d_motion(T=40.0, dt=0.01):
    t = np.arange(0, T, dt)
    n = len(t)
    x = 6.0 * np.sin(0.18 * t)
    y = 6.0 * np.cos(0.14 * t)
    z = 1.5 * np.sin(0.07 * t) + 0.1 * t
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    vz = np.gradient(z, dt)
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    az = np.gradient(vz, dt)
    pos = np.vstack([x, y, z]).T
    vel = np.vstack([vx, vy, vz]).T
    acc_world = np.vstack([ax, ay, az]).T

    yaw = 0.4 * np.sin(0.03 * t)
    pitch = 0.25 * np.sin(0.05 * t + 0.2)
    roll = 0.18 * np.sin(0.04 * t - 0.1)
    quats = R.from_euler('zyx', np.vstack([yaw, pitch, roll]).T).as_quat()

    omega = np.zeros((n, 3))
    for i in range(1, n):
        R1 = R.from_quat(quats[i - 1]).as_matrix()
        R2 = R.from_quat(quats[i]).as_matrix()
        Rdelta = R2 @ R1.T
        rotvec = R.from_matrix(Rdelta).as_rotvec()
        omega[i] = R2.T @ (rotvec / dt)
    omega[0] = omega[1].copy()
    return t, pos, vel, acc_world, quats, omega

def world_to_body(acc_world, quat, gravity=np.array([0, 0, -9.81])):
    Rbw = R.from_quat(quat).as_matrix()
    return Rbw.T.dot(acc_world - gravity)

####################################
# 2) Generate synthetic dataset
####################################
def generate_synthetic_imu_labels(T=40.0, dt=0.01):
    t, pos, vel, acc_world, quats, omega = simulate_3d_motion(T, dt)
    n = len(t)
    acc_body = np.array([world_to_body(acc_world[i], quats[i]) for i in range(n)])

    # Create slowly varying true biases and scale factors
    gyro_bias_true = 0.02 * np.vstack([
        np.sin(0.02 * t),
        0.7 * np.cos(0.015 * t),
        0.5 * np.sin(0.018 * t)
    ]).T  # (n,3)

    accel_bias_true = 0.04 * np.vstack([
        0.6 * np.sin(0.017 * t),
        0.9 * np.cos(0.02 * t),
        0.5 * np.sin(0.013 * t)
    ]).T  # (n,3)

    gyro_scale_true = 0.01 * np.vstack([
        np.sin(0.025 * t),
        np.cos(0.02 * t),
        np.sin(0.018 * t)
    ]).T  # (n,3)

    accel_scale_true = 0.02 * np.vstack([
        np.cos(0.019 * t),
        np.sin(0.021 * t),
        np.cos(0.017 * t)
    ]).T  # (n,3)

    # time-varying noise scale labels (scalar)
    q_scale_true = 0.2 * (0.5 + 0.5 * np.sin(0.01 * t))  # in [0,0.2]
    r_scale_true = 0.5 * (0.5 + 0.5 * np.cos(0.008 * t))  # in [0,0.5]

    # base noise stds
    base_accel_noise = 0.05
    base_gyro_noise = 0.005
    base_gps_noise = 1.0

    # Compose IMU measurements using true bias/scale and noise that depends on q_scale_true
    imu = np.zeros((n, 6))
    labels = np.zeros((n, 14))  # 3+3+3+3 + q + r = 14
    for i in range(n):
        qs = q_scale_true[i]
        rs = r_scale_true[i]
        # measurement noise stds modulated by q_scale
        accel_noise_std = base_accel_noise * (1.0 + qs)
        gyro_noise_std = base_gyro_noise * (1.0 + qs)
        # apply scale and bias, add noise
        acc_meas = (1.0 + accel_scale_true[i]) * acc_body[i] + accel_bias_true[i] + \
                   np.random.randn(3) * accel_noise_std
        gyro_meas = (1.0 + gyro_scale_true[i]) * omega[i] + gyro_bias_true[i] + \
                    np.random.randn(3) * gyro_noise_std
        imu[i, :3] = acc_meas
        imu[i, 3:] = gyro_meas
        # labels
        labels[i, 0:3] = gyro_bias_true[i]
        labels[i, 3:6] = accel_bias_true[i]
        labels[i, 6:9] = gyro_scale_true[i]
        labels[i, 9:12] = accel_scale_true[i]
        labels[i, 12] = qs   # q_scale (scalar)
        labels[i, 13] = rs   # r_scale (scalar)
    return imu, labels, t

# Generate dataset
print("Generating synthetic dataset...")
imu, labels, t = generate_synthetic_imu_labels(T=60.0, dt=0.01)
n = imu.shape[0]
print(f"Samples: {n}")

####################################
# 3) Create sliding-window dataset
####################################
WINDOW = 50  # ~0.5s window if dt=0.01
X, Y = [], []
for i in range(WINDOW, n):
    X.append(imu[i - WINDOW:i].flatten())
    Y.append(labels[i])
X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.float32)
print("Prepared sliding-window data:", X.shape, Y.shape)

# train/val split
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]

batch_size = 256
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
                          batch_size=batch_size, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)),
                        batch_size=batch_size, shuffle=False)

####################################
# 4) Define the NN
####################################
class BiasScaleQRNet(nn.Module):
    def __init__(self, window=WINDOW, in_dim=6, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(window * in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 14)  # output 14 values
        )

    def forward(self, x):
        return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BiasScaleQRNet().to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss(reduction='none')  # we'll weight components manually

####################################
# 5) Training loop with weighted loss
####################################
EPOCHS = 30

# loss weights: biases/scales have different typical magnitudes -> normalize by expected stds
# approximate typical ranges from sim: gyro_bias ~ 0.02, accel_bias ~ 0.04, scale ~ 0.02, q ~ 0.2, r ~ 0.5
w_gyro_bias = 1.0 / (0.02**2)
w_accel_bias = 1.0 / (0.04**2)
w_gyro_scale = 1.0 / (0.01**2)
w_accel_scale = 1.0 / (0.02**2)
w_q = 1.0 / (0.1**2)   # encourage matching q_scale (scale ~0.2)
w_r = 1.0 / (0.2**2)   # encourage matching r_scale (scale ~0.5)

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0
    for xb, yb in train_loader:
        xb = xb.to(device); yb = yb.to(device)
        pred = model(xb)
        # compute per-component MSE
        per_elem = criterion(pred, yb)  # shape [B,14]
        # weight components
        # indices:
        # 0:2 gyro bias (3) -> weight w_gyro_bias
        # 3:5 accel bias (3) -> w_accel_bias
        # 6:8 gyro scale (3) -> w_gyro_scale
        # 9:11 accel scale (3) -> w_accel_scale
        # 12 q_scale (1) -> w_q
        # 13 r_scale (1) -> w_r
        weights = torch.tensor([w_gyro_bias]*3 + [w_accel_bias]*3 + [w_gyro_scale]*3 + [w_accel_scale]*3 + [w_q, w_r],
                               dtype=torch.float32, device=device)
        loss = (per_elem * weights).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(train_loader.dataset)

    # validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            per_elem = criterion(pred, yb)
            weights = torch.tensor([w_gyro_bias]*3 + [w_accel_bias]*3 + [w_gyro_scale]*3 + [w_accel_scale]*3 + [w_q, w_r],
                                   dtype=torch.float32, device=device)
            loss = (per_elem * weights).mean()
            val_loss += loss.item() * xb.size(0)
    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch:02d}  TrainLoss={train_loss:.6e}  ValLoss={val_loss:.6e}")

# Save model
torch.save(model.state_dict(), "bias_scale_qr_net.pt")
print("Saved model: bias_scale_qr_net.pt")

####################################
# 6) Evaluate on validation set & plot
####################################
model.eval()
with torch.no_grad():
    preds = model(torch.from_numpy(X_val).to(device)).cpu().numpy()
Y_true = Y_val

# helper plotting
def plot_compare(true, pred, idxs, labels, title):
    plt.figure(figsize=(10, 3))
    for j, idx in enumerate(idxs):
        plt.plot(true[:, idx], label=f"true {labels[j]}")
        plt.plot(pred[:, idx], '--', label=f"pred {labels[j]}")
    plt.title(title)
    plt.legend(loc='upper right', fontsize='small')
    plt.tight_layout()
    plt.show()

# gyro bias
plot_compare(Y_true, preds, [0,1,2], ['g_bx','g_by','g_bz'], 'Gyro Bias')
# accel bias
plot_compare(Y_true, preds, [3,4,5], ['a_bx','a_by','a_bz'], 'Accel Bias')
# gyro scale
plot_compare(Y_true, preds, [6,7,8], ['g_sx','g_sy','g_sz'], 'Gyro Scale')
# accel scale
plot_compare(Y_true, preds, [9,10,11], ['a_sx','a_sy','a_sz'], 'Accel Scale')
# q,r
plot_compare(Y_true, preds, [12,13], ['q_scale','r_scale'], 'Q & R scales')

# quick RMSE printout
rmse = np.sqrt(np.mean((preds - Y_true)**2, axis=0))
names = ['g_bx','g_by','g_bz','a_bx','a_by','a_bz','g_sx','g_sy','g_sz','a_sx','a_sy','a_sz','q_scale','r_scale']
print("Per-parameter RMSE:")
for n, r in zip(names, rmse):
    print(f"  {n:8s}: {r:.6f}")

print("Done.")
