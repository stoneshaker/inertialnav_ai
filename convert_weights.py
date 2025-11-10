# Load model
device = torch.device("cpu")
base_model = BiasScaleQR_LSTM()
base_model.load_state_dict(torch.load("bias_scale_qr_lstm.pt", map_location=device))

# Wrap it for streaming
script_model = StreamingLSTMWrapper(base_model)
script_model.reset_state()

# Example single input (for tracing)
dummy_input = torch.zeros(1, 1, 6)

# Test forward pass
out = script_model.step(dummy_input)
print("Output shape:", out.shape)

# Export TorchScript
torch.jit.save(script_model, "streaming_lstm_stateful.pt")
print("✅ Exported TorchScript model: streaming_lstm_stateful.pt")
