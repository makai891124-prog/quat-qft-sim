#include <torch/extension.h>
#include <cstdint>

void launch_quat_1q(
    torch::Tensor state,
    int n_qubits,
    int target,
    uint64_t ctrl_mask,
    double uw, double ux, double uy, double uz,
    double phase);

void launch_quat_cphase(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double phi,
    bool is_cz);

void launch_quat_2q_cz_fused(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double aw, double ax, double ay, double az,
    double bw, double bx, double by, double bz,
    bool apply_a, bool apply_b, bool apply_cz);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quat_1q", &launch_quat_1q, "Fused in-place quaternion 1Q/controlled gate (CUDA)");
    m.def("quat_cphase", &launch_quat_cphase, "Fused in-place CZ / CPHASE gate (CUDA)");
    m.def("quat_2q_cz_fused", &launch_quat_2q_cz_fused, "Fused 2Q quaternion + CZ gate (CUDA)");
}
