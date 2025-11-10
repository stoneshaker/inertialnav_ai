# -----------------------------
# Stateful TorchScript Wrapper
# -----------------------------
class StreamingLSTMWrapper(torch.jit.ScriptModule):
    def __init__(self, model):
        super().__init__()
        self.model = model.eval()
        self.hidden = None

    @torch.jit.script_method
    def reset_state(self):
        self.hidden = (
            torch.zeros(self.model.num_layers, 1, self.model.hidden_dim),
            torch.zeros(self.model.num_layers, 1, self.model.hidden_dim)
        )

    @torch.jit.script_method
    def step(self, imu_sample: torch.Tensor) -> torch.Tensor:
        """
        imu_sample: tensor (1, 1, 6)
        returns: tensor (1, 14)
        """
        if self.hidden is None:
            self.reset_state()
        out, self.hidden = self.model(imu_sample, self.hidden)
        return out
