import torch
model = torch.jit.load("streaming_lstm_stateful.pt")
model.eval()

# Simulate streaming IMU input
for t in range(1000):
    imu = torch.randn(1, 1, 6)  # accelerometer + gyro
    out = model.step(imu)
    params = out[0].numpy()
    print("Predicted:", params[:6])  # example: gyro/accel bias
