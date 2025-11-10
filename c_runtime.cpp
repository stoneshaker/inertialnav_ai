#include <torch/script.h>
#include <iostream>

int main() {
    torch::jit::script::Module module = torch::jit::load("streaming_lstm_stateful.pt");
    module.eval();

    at::Tensor imu = torch::zeros({1, 1, 6});
    auto out = module.run_method("step", imu).toTensor();
    std::cout << "Output: " << out << std::endl;
}
