#!/usr/bin/env python3
"""
hybrid_ins_3d_quat_gyro_bias_gps.py

- 3D drone simulation (quaternions)
- IMU: accel (3) + gyro (3) with time-varying gyro bias and small accel bias
- NN predicts gyro bias from IMU window
- EKF state: [pos(3), vel(3), quat(4)]
- GPS position updates every 1s

Dependencies:
    numpy, scipy, matplotlib, torch

Notes:
- This demo uses a numeric Jacobian for the EKF. That is clear & robust for prototyping
  but slow; for production swap to an analytic Jacobian or use UKF/other filter.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import math, time
np.random.seed(0)
torch.manual_seed(0)

#########################
# Simulation (3D drone) #
#########################

def simulate_3d_trajectory(T=60.0, dt=0.02):
    t = np.arange(0, T, dt)
    n = len(t)
    # smooth 3D trajectory: helix + wiggles
    x = 5.0 * np.sin(0.2 * t)
    y = 4.0 * np.sin(0.15 * t) * np.cos(0.05*t)
    z = 0.5 * t - 1.5 * np.cos(0.1*t)
    vx = np.gradient(x, dt)
    vy = np.gradient(y, dt)
    vz = np.gradient(z, dt)
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    az = np.gradient(vz, dt)
    pos = np.vstack([x,y,z]).T
    vel = np.vstack([vx,vy,vz]).T
    acc_world = np.vstack([ax,ay,az]).T
    # time-varying orientation (yaw, pitch, roll)
    yaw = 0.5 * np.sin(0.05*t)
    pitch = 0.2 * np.sin(0.07*t + 0.3)
    roll = 0.15 * np.sin(0.03*t - 0.2)
    rots = R.from_euler('zyx', np.vstack([yaw,pitch,roll]).T)
    quats = rots.as_quat()  # scipy ordering: (x,y,z,w)
    # angular rates: numeric diff of quaternion -> body rates approx
    omega = np.zeros((n,3))
    for i in range(1,n):
        R1 = R.from_quat(quats[i-1]).as_matrix()
        R2 = R.from_quat(quats[i]).as_matrix()
        Rdelta = R2.dot(R1.T)
        r = R.from_matrix(Rdelta)
        ang = r.as_rotvec() / dt
        omega[i] = R2.T.dot(ang)
    omega[0] = omega[1]
    return t, pos, vel, acc_world, quats, omega

def body_acc_from_world_full(acc_world, quats, gravity=np.array([0,0,-9.81])):
    n = acc_world.shape[0]
    acc_body = np.zeros((n,3))
    for i in range(n):
        rot = R.from_quat(quats[i]).as_matrix()  # body->world
        acc_body[i] = rot.T.dot(acc_world[i] - gravity)
    return acc_body

# simulate
T = 60.0
dt = 0.02
t, pos_gt, vel_gt, acc_world, quats_gt, omega_gt = simulate_3d_trajectory(T=T, dt=dt)
n = len(t)

# true biases
gyro_bias_true = 0.01 * np.vstack([np.sin(0.03*t), np.cos(0.02*t), 0.5*np.sin(0.015*t)]).T
accel_bias_true = 0.02 * np.ones((n,3)) * np.array([1.0, 0.5, 0.3])

acc_body_ideal = body_acc_from_world_full(acc_world, quats_gt)
accel_noise_std = 0.12
gyro_noise_std = 0.008
imu = np.zeros((n,6))
for i in range(n):
    imu[i,:3] = acc_body_ideal[i] + accel_bias_true[i] + np.random.randn(3)*accel_noise_std
    imu[i,3:] = omega_gt[i] + gyro_bias_true[i] + np.random.randn(3)*gyro_noise_std

# GPS positions every 1s
gps_period = int(1.0/dt)
gps_noise_std = 1.0

#########################
# Neural net to predict #
# gyro bias from IMU    #
#########################
WINDOW = 50  # 1.0 s window
INPUT_DIM = 6
PRED_DIM = 3

X = []
Y = []
for i in range(WINDOW, n):
    X.append(imu[i-WINDOW:i].flatten())
    Y.append(gyro_bias_true[i])
X = np.array(X).astype(np.float32)
Y = np.array(Y).astype(np.float32)
split = int(0.8 * X.shape[0])
X_train, X_val = X[:split], X[split:]
Y_train, Y_val = Y[:split], Y[split:]
train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(Y_train)),
                          batch_size=128, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(Y_val)),
                        batch_size=256, shuffle=False)

class GyroBiasNet(nn.Module):
    def __init__(self, window, in_dim=6, hid=256, out_dim=3):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(window*in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, hid//2),
            nn.ReLU(),
            nn.Linear(hid//2, out_dim)
        )
    def forward(self,x):
        return self.fc(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GyroBiasNet(WINDOW, INPUT_DIM, hid=256, out_dim=PRED_DIM).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

EPOCHS = 20
best_val = 1e9
start = time.time()
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0
    for xb,yb in train_loader:
        xb = xb.to(device); yb = yb.to(device)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item() * xb.size(0)
    total_loss /= len(train_loader.dataset)
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb,yb in val_loader:
            xb = xb.to(device); yb = yb.to(device)
            pred = model(xb)
            val_loss += loss_fn(pred, yb).item() * xb.size(0)
    val_loss /= len(val_loader.dataset)
    if val_loss < best_val:
        best_val = val_loss; best_state = model.state_dict()
    if epoch % 5 == 0 or epoch == EPOCHS-1:
        print(f"Epoch {epoch:02d} train_loss={total_loss:.6e} val_loss={val_loss:.6e}")
end = time.time()
print(f"Training took {end-start:.1f}s, best val {best_val:.6e}")
model.load_state_dict(best_state)
model.eval()

#########################
# EKF with quaternion   #
#########################
STATE_DIM = 10  # pos(3), vel(3), quat(4)

def quat_mul(q, r):
    qv = q[:3]; qw = q[3]
    rv = r[:3]; rw = r[3]
    v = qw*rv + rw*qv + np.cross(qv, rv)
    w = qw*rw - np.dot(qv, rv)
    return np.hstack([v, w])

def quat_normalize(q):
    return q / np.linalg.norm(q)

def integrate_quat(q, omega, dt):
    theta = np.linalg.norm(omega*dt)
    if theta < 1e-8:
        dq = np.hstack([0.5*omega*dt, 1.0])
    else:
        axis = (omega*dt)/theta
        dq = np.hstack([axis*np.sin(theta/2.0), np.cos(theta/2.0)])
    q_new = quat_mul(dq, q)
    return quat_normalize(q_new)

def state_propagation(x, imu_meas, dt):
    pos = x[0:3].copy()
    vel = x[3:6].copy()
    q = x[6:10].copy()
    acc_b = imu_meas[0:3]
    omega = imu_meas[3:6]
    Rbw = R.from_quat(q).as_matrix()
    acc_world = Rbw.dot(acc_b) + np.array([0,0,-9.81])
    pos_new = pos + vel*dt + 0.5*acc_world*(dt**2)
    vel_new = vel + acc_world*dt
    q_new = integrate_quat(q, omega, dt)
    return np.hstack([pos_new, vel_new, q_new])

def numerical_jacobian(f, x, u, dt, eps=1e-6):
    fx = f(x, u, dt)
    n = x.size
    F = np.zeros((n,n))
    for i in range(n):
        xp = x.copy(); xp[i] += eps
        fp = f(xp, u, dt)
        F[:,i] = (fp - fx)/eps
    return F

# init
x_est = np.zeros(STATE_DIM)
x_est[0:3] = pos_gt[0]
x_est[3:6] = vel_gt[0]
x_est[6:10] = quats_gt[0]
P = np.diag([1.0]*3 + [1.0]*3 + [0.01]*4)
Q_base = np.diag([0.01]*3 + [0.1]*3 + [1e-5]*4)
R_gps = np.diag([gps_noise_std**2]*3)

est_hist = []
nn_preds = []
P_hist = []

for i in range(n):
    if i >= WINDOW:
        x_nn = imu[i-WINDOW:i].flatten()[None,:].astype(np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(x_nn).to(device)
            pred_bias = model(x_t).cpu().numpy().ravel()
    else:
        pred_bias = np.zeros(3)
    nn_preds.append(pred_bias.copy())
    imu_corr = imu[i].copy()
    imu_corr[3:6] = imu[i,3:6] - pred_bias
    imu_corr[0:3] = imu[i,0:3] - accel_bias_true[i]  # in sim we subtract true accel bias to keep a clean demo
    x_pred = state_propagation(x_est, imu_corr, dt)
    F = numerical_jacobian(state_propagation, x_est, imu_corr, dt, eps=1e-6)
    P = F.dot(P).dot(F.T) + Q_base
    x_est = x_pred.copy()
    x_est[6:10] = quat_normalize(x_est[6:10])
    if (i % gps_period) == 0:
        z = pos_gt[i] + np.random.randn(3)*gps_noise_std
        H = np.zeros((3,STATE_DIM))
        H[0,0]=1; H[1,1]=1; H[2,2]=1
        y = z - H.dot(x_est)
        S = H.dot(P).dot(H.T) + R_gps
        K = P.dot(H.T).dot(np.linalg.inv(S))
        x_est = x_est + K.dot(y)
        P = (np.eye(STATE_DIM) - K.dot(H)).dot(P)
        x_est[6:10] = quat_normalize(x_est[6:10])
    est_hist.append(x_est.copy())
    P_hist.append(P.copy())

est_hist = np.array(est_hist)
nn_preds = np.array(nn_preds)

# Evaluate
pos_est = est_hist[:,0:3]
vel_est = est_hist[:,3:6]
quat_est = est_hist[:,6:10]

pos_rmse = np.sqrt(np.mean(np.sum((pos_est - pos_gt)**2, axis=1)))
vel_rmse = np.sqrt(np.mean(np.sum((vel_est - vel_gt)**2, axis=1)))
ang_err = np.zeros(n)
for i in range(n):
    rq = R.from_quat(quat_est[i])
    rg = R.from_quat(quats_gt[i])
    r_err = rg * rq.inv()
    ang_err[i] = np.linalg.norm(r_err.as_rotvec())
att_rmse = np.sqrt(np.mean(ang_err**2))

print(f"\nFinal RMSE: pos={pos_rmse:.3f} m, vel={vel_rmse:.3f} m/s, attitude={att_rmse:.4f} rad")

# Plots
plt.figure(figsize=(12,6))
ax=plt.subplot(1,2,1,projection='3d')
ax.plot(pos_gt[:,0], pos_gt[:,1], pos_gt[:,2], label='GT')
ax.plot(pos_est[:,0], pos_est[:,1], pos_est[:,2], label='EKF+NN')
ax.set_title('3D Trajectory (GT vs EKF+NN)'); ax.legend()
ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z')

plt.subplot(1,2,2)
plt.plot(t, np.linalg.norm(pos_est-pos_gt,axis=1))
plt.title('Position error over time'); plt.xlabel('time [s]'); plt.ylabel('error [m]')
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,4))
plt.plot(t, gyro_bias_true[:,0], label='true gx_bias')
plt.plot(t, nn_preds[:,0], label='nn pred gx_bias')
plt.plot(t, gyro_bias_true[:,1], label='true gy_bias', alpha=0.7)
plt.plot(t, nn_preds[:,1], label='nn pred gy_bias', alpha=0.7)
plt.legend(); plt.title('Gyro bias true vs NN predictions (first two axes)')
plt.show()
