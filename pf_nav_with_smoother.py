#!/usr/bin/env python3
"""
pf_nav_with_smoother.py

Particle-filter 3D navigation demo with bias estimation and RTS Kalman smoother.

Requirements:
    numpy, matplotlib

Usage:
    python3 pf_nav_with_smoother.py
"""

import math
import numpy as np
from numpy.random import default_rng
import matplotlib.pyplot as plt

rng = default_rng(2025)

# ------------------------------
# Quaternion utilities
# ------------------------------
def quat_mul(q, r):
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([
        w0*w1 - x0*x1 - y0*y1 - z0*z1,
        w0*x1 + x0*w1 + y0*z1 - z0*y1,
        w0*y1 - x0*z1 + y0*w1 + z0*x1,
        w0*z1 + x0*y1 - y0*x1 + z0*w1
    ])

def quat_conj(q):
    w, x, y, z = q
    return np.array([w, -x, -y, -z])

def quat_rotate(q, v):
    qv = np.concatenate(([0.0], v))
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:]

def quat_from_omega(omega, dt):
    mag = np.linalg.norm(omega)
    if mag == 0:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = omega / mag
    theta = mag * dt
    w = math.cos(theta/2.0)
    xyz = axis * math.sin(theta/2.0)
    return np.concatenate(([w], xyz))

def normalize_quat(q):
    n = np.linalg.norm(q)
    if n == 0:
        return np.array([1.0,0.0,0.0,0.0])
    return q / n

# ------------------------------
# Truth trajectory generator
# ------------------------------
def simulate_truth(T=800, dt=0.05):
    times = np.arange(0, T*dt, dt)
    N = len(times)
    pos = np.zeros((N,3))
    vel = np.zeros((N,3))
    quat = np.zeros((N,4))
    quat[0] = np.array([1.,0.,0.,0.])
    for k in range(1,N):
        t = times[k]
        vel[k] = np.array([1.0*np.cos(0.02*t), 0.8*np.sin(0.015*t), 0.1*np.sin(0.01*t)])
        pos[k] = pos[k-1] + vel[k]*dt
        omega = np.array([0.01*np.sin(0.01*t), 0.02*np.cos(0.005*t), 0.015])
        dq = quat_from_omega(omega, dt)
        quat[k] = normalize_quat(quat_mul(quat[k-1], dq))
    return times, pos, vel, quat

# ------------------------------
# Sensor error models
# ------------------------------
class IMUErrorModel:
    def __init__(self,
                 true_gyro_bias=np.array([0.01, -0.02, 0.005]),
                 true_gyro_sf=np.array([1.0005, 0.999, 1.0012]),
                 gyro_noise_std=0.002,
                 true_acc_bias=np.array([0.05, -0.03, 0.08]),
                 true_acc_sf=np.array([1.001, 0.9995, 1.0008]),
                 acc_noise_std=0.05):
        self.true_gyro_bias = true_gyro_bias
        self.true_gyro_sf = true_gyro_sf
        self.gyro_noise_std = gyro_noise_std
        self.true_acc_bias = true_acc_bias
        self.true_acc_sf = true_acc_sf
        self.acc_noise_std = acc_noise_std

    def sample_gyro(self, true_omega):
        return self.true_gyro_sf * true_omega + self.true_gyro_bias + rng.normal(0, self.gyro_noise_std, 3)

    def sample_acc(self, true_specific_force):
        return self.true_acc_sf * true_specific_force + self.true_acc_bias + rng.normal(0, self.acc_noise_std, 3)

class GPSErrorModel:
    def __init__(self, pos_bias=np.array([1.0, -0.5, 0.2]), pos_noise_std=3.0):
        self.pos_bias = pos_bias
        self.pos_noise_std = pos_noise_std

    def sample_pos(self, true_pos):
        return true_pos + self.pos_bias + rng.normal(0, self.pos_noise_std, 3)

# ------------------------------
# Particle filter with bias states
# ------------------------------
class ParticleFilterWithBias:
    def __init__(self, Np, init_pos_mean, init_pos_std, init_vel_std, init_quat_std,
                 init_gyro_bias_std, init_acc_bias_std, imu_err_model, bias_rw_std):
        self.Np = Np
        self.p = np.zeros((Np,3))
        self.v = np.zeros((Np,3))
        self.q = np.zeros((Np,4))
        self.gyro_bias = np.zeros((Np,3))
        self.acc_bias = np.zeros((Np,3))
        self.w = np.ones(Np) / Np
        for i in range(Np):
            self.p[i] = init_pos_mean + rng.normal(0, init_pos_std, 3)
            self.v[i] = rng.normal(0, init_vel_std, 3)
            delta_omega = rng.normal(0, init_quat_std, 3)
            self.q[i] = normalize_quat(quat_from_omega(delta_omega, 1.0))
            self.gyro_bias[i] = rng.normal(0, init_gyro_bias_std, 3)
            self.acc_bias[i] = rng.normal(0, init_acc_bias_std, 3)
        self.imu_err_model = imu_err_model
        self.bias_rw_std = bias_rw_std

    def predict(self, imu_gyro_meas, imu_acc_meas, dt):
        for i in range(self.Np):
            # bias random walk
            self.gyro_bias[i] += rng.normal(0, self.bias_rw_std[0], 3) * math.sqrt(dt)
            self.acc_bias[i] += rng.normal(0, self.bias_rw_std[1], 3) * math.sqrt(dt)
            # correct measured gyro by particle's bias and integrate orientation
            omega = imu_gyro_meas - self.gyro_bias[i] + rng.normal(0, self.imu_err_model.gyro_noise_std, 3)
            dq = quat_from_omega(omega, dt)
            self.q[i] = normalize_quat(quat_mul(self.q[i], dq))
            # correct accel by particle's accel bias and integrate
            acc_b = imu_acc_meas - self.acc_bias[i] + rng.normal(0, self.imu_err_model.acc_noise_std, 3)
            acc_w = quat_rotate(self.q[i], acc_b)
            gravity = np.array([0.0, 0.0, -9.80665])
            accel_world = acc_w + gravity
            self.v[i] = self.v[i] + accel_world * dt
            self.p[i] = self.p[i] + self.v[i] * dt

    def update_with_gps(self, gps_pos, gps_std):
        diffs = self.p - gps_pos
        errsq = np.sum(diffs**2, axis=1)
        var = gps_std**2
        # weight update (Gaussian)
        self.w *= np.exp(-0.5 * errsq / var)
        s = np.sum(self.w)
        if s <= 0 or not np.isfinite(s):
            self.w = np.ones(self.Np) / self.Np
        else:
            self.w /= s
        neff = 1.0 / np.sum(self.w**2)
        return neff

    def resample(self):
        Np = self.Np
        positions = (np.arange(Np) + rng.random()) / Np
        cumw = np.cumsum(self.w)
        idx = np.searchsorted(cumw, positions)
        self.p = self.p[idx].copy()
        self.v = self.v[idx].copy()
        self.q = self.q[idx].copy()
        self.gyro_bias = self.gyro_bias[idx].copy()
        self.acc_bias = self.acc_bias[idx].copy()
        self.w = np.ones(Np) / Np

    def estimate(self):
        pos = np.average(self.p, axis=0, weights=self.w)
        vel = np.average(self.v, axis=0, weights=self.w)
        qsum = np.average(self.q, axis=0, weights=self.w)
        qsum = normalize_quat(qsum)
        gyro_b = np.average(self.gyro_bias, axis=0, weights=self.w)
        acc_b = np.average(self.acc_bias, axis=0, weights=self.w)
        return pos, vel, qsum, gyro_b, acc_b

# ------------------------------
# RTS Kalman smoother for biases
# ------------------------------
def rts_smoother_biases(bias_obs, R_obs, Q_rw):
    """
    bias_obs: (T, n) matrix of observations (may contain NaN for missing)
    R_obs: either (n,) vector of observation variances or (n,n) observation covariance
    Q_rw: (n,n) process noise covariance for random walk
    """
    T, n = bias_obs.shape
    if R_obs.ndim == 1:
        R = np.diag(R_obs)
    else:
        R = R_obs.copy()
    Q = Q_rw.copy()
    xs = np.zeros((T, n))
    Ps = np.zeros((T, n, n))
    # Prior
    x = np.zeros(n)
    P = np.eye(n) * 1.0
    # Forward KF
    for k in range(T):
        x_pred = x.copy()
        P_pred = P + Q
        z = bias_obs[k]
        if not np.any(np.isnan(z)):
            S = P_pred + R
            K = P_pred.dot(np.linalg.inv(S))
            x = x_pred + K.dot(z - x_pred)
            P = (np.eye(n) - K).dot(P_pred)
        else:
            x = x_pred
            P = P_pred
        xs[k] = x
        Ps[k] = P
    # Backward RTS
    xs_smooth = xs.copy()
    Ps_smooth = Ps.copy()
    for k in range(T-2, -1, -1):
        P_pred = Ps[k] + Q
        # Avoid singularity by small regularization if needed
        inv = np.linalg.inv(P_pred)
        C = Ps[k].dot(inv)
        xs_smooth[k] = xs[k] + C.dot(xs_smooth[k+1] - xs[k])
        Ps_smooth[k] = Ps[k] + C.dot(Ps_smooth[k+1] - P_pred).dot(C.T)
    return xs_smooth, Ps_smooth

# ------------------------------
# Demo run + plotting
# ------------------------------
def run_demo_and_plot():
    T = 800
    dt = 0.05
    times, pos_truth, vel_truth, quat_truth = simulate_truth(T=T, dt=dt)

    # compute true specific force and approximate omega
    true_omega = np.zeros((T,3))
    true_specific_force = np.zeros((T,3))
    for k in range(1, T):
        a_world = (vel_truth[k] - vel_truth[k-1]) / dt
        gravity = np.array([0.0, 0.0, -9.80665])
        specific_world = a_world - gravity
        qk = quat_truth[k]
        true_specific_force[k] = quat_rotate(quat_conj(qk), specific_world)
        dq = quat_mul(quat_truth[k], quat_conj(quat_truth[k-1]))
        omega_est = 2.0 * dq[1:] / dt
        true_omega[k] = omega_est

    imu_err = IMUErrorModel()
    gps_err = GPSErrorModel(pos_noise_std=2.5)

    imu_gyro_meas = np.zeros_like(true_omega)
    imu_acc_meas = np.zeros_like(true_specific_force)
    for k in range(T):
        imu_gyro_meas[k] = imu_err.sample_gyro(true_omega[k])
        imu_acc_meas[k] = imu_err.sample_acc(true_specific_force[k])

    gps_rate = 1.0
    gps_dt = 1.0 / gps_rate
    gps_steps = int(round(gps_dt / dt))
    gps_measurements = {}
    for k in range(0, T, gps_steps):
        gps_measurements[k] = gps_err.sample_pos(pos_truth[k])

    # Particle filter
    Np = 600
    pf = ParticleFilterWithBias(
        Np=Np,
        init_pos_mean=pos_truth[0],
        init_pos_std=2.0,
        init_vel_std=0.5,
        init_quat_std=0.1,
        init_gyro_bias_std=0.05,
        init_acc_bias_std=0.2,
        imu_err_model=imu_err,
        bias_rw_std=(0.001, 0.005)
    )

    est_positions = np.zeros((T,3))
    est_gyro_bias = np.zeros((T,3))
    est_acc_bias = np.zeros((T,3))
    neff_history = np.zeros(T)

    for k in range(T):
        gyro = imu_gyro_meas[k]
        acc = imu_acc_meas[k]
        pf.predict(gyro, acc, dt)
        if k in gps_measurements:
            gps = gps_measurements[k]
            neff = pf.update_with_gps(gps, gps_err.pos_noise_std)
            neff_history[k] = neff
            if neff < Np/2.0:
                pf.resample()
        pos_e, vel_e, q_e, gb_e, ab_e = pf.estimate()
        est_positions[k] = pos_e
        est_gyro_bias[k] = gb_e
        est_acc_bias[k] = ab_e

    pos_errors = est_positions - pos_truth
    pos_rmse = math.sqrt(np.mean(np.sum(pos_errors**2, axis=1)))
    print("PF Final position RMSE: {:.3f} m".format(pos_rmse))

    # Build bias observations (PF estimates) and run RTS smoother
    bias_obs = np.hstack([est_gyro_bias, est_acc_bias])  # shape (T, 6)
    # Observation variance (tunable)
    R_vec = np.ones(6) * 0.02
    Q_rw = np.eye(6) * 0.0005

    xs_smooth, Ps_smooth = rts_smoother_biases(bias_obs, R_vec, Q_rw)

    # Plot 1: 3D Trajectory
    fig1 = plt.figure()
    ax = fig1.add_subplot(111, projection='3d')
    ax.plot(pos_truth[:,0], pos_truth[:,1], pos_truth[:,2], label='Truth')
    ax.plot(est_positions[:,0], est_positions[:,1], est_positions[:,2], label='PF estimate')
    ax.set_title('3D Trajectory')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.legend()

    # Plot 2: Position error norm vs time
    fig2 = plt.figure()
    err_norm = np.linalg.norm(pos_errors, axis=1)
    plt.plot(times, err_norm)
    plt.title('Position error (norm) vs time')
    plt.xlabel('Time (s)')
    plt.ylabel('Position error (m)')

    # Plot 3: Gyro bias components (true, PF estimate, smoothed)
    fig3 = plt.figure(figsize=(10,6))
    for i in range(3):
        plt.subplot(3,1,i+1)
        plt.plot(times, np.full_like(times, imu_err.true_gyro_bias[i]), label='True gyro bias')
        plt.plot(times, est_gyro_bias[:,i], label='PF gyro bias estimate')
        plt.plot(times, xs_smooth[:,i], label='Smoothed gyro bias')
        plt.ylabel('gyro b[{}] (rad/s)'.format(i))
        if i == 0:
            plt.title('Gyro bias components: true vs PF estimate vs RTS-smoothed')
        if i == 2:
            plt.xlabel('Time (s)')
        plt.legend()

    # Plot 4: Accel bias components (true, PF estimate, smoothed)
    fig4 = plt.figure(figsize=(10,6))
    for i in range(3):
        plt.subplot(3,1,i+1)
        plt.plot(times, np.full_like(times, imu_err.true_acc_bias[i]), label='True acc bias')
        plt.plot(times, est_acc_bias[:,i], label='PF acc bias estimate')
        plt.plot(times, xs_smooth[:,3+i], label='Smoothed acc bias')
        plt.ylabel('acc b[{}] (m/s^2)'.format(i))
        if i == 0:
            plt.title('Accel bias components: true vs PF estimate vs RTS-smoothed')
        if i == 2:
            plt.xlabel('Time (s)')
        plt.legend()

    plt.tight_layout()
    plt.show()

    # Return summary dict (useful if importing)
    return {
        'times': times,
        'pos_truth': pos_truth,
        'est_positions': est_positions,
        'est_gyro_bias': est_gyro_bias,
        'est_acc_bias': est_acc_bias,
        'smoothed_biases': xs_smooth,
        'pos_rmse': pos_rmse
    }

if __name__ == '__main__':
    run_demo_and_plot()
