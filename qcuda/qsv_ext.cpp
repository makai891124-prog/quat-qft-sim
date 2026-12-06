#include <torch/extension.h>
#include <cstdint>
#include <vector>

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

void launch_quat_2q_rzz_fused(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double aw, double ax, double ay, double az,
    double bw, double bx, double by, double bz,
    bool apply_a, bool apply_b, double theta);

void launch_batched_quat_1q(
    torch::Tensor states,
    torch::Tensor quats,
    int n_qubits,
    int target);

void launch_batched_quat_rzz(
    torch::Tensor states,
    torch::Tensor thetas,
    int n_qubits,
    int qa,
    int qb);

torch::Tensor launch_so4_scan_fwd(
    torch::Tensor qL,
    torch::Tensor qR,
    torch::Tensor lam,
    torch::Tensor b,
    torch::Tensor h0);

std::vector<torch::Tensor> launch_so4_scan_bwd(
    torch::Tensor qL,
    torch::Tensor qR,
    torch::Tensor lam,
    torch::Tensor hfwd,
    torch::Tensor h0,
    torch::Tensor gh);

torch::Tensor launch_qexp_fwd(torch::Tensor w);
torch::Tensor launch_qexp_bwd(torch::Tensor gq, torch::Tensor w);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quat_1q", &launch_quat_1q, "Fused in-place quaternion 1Q/controlled gate (CUDA)");
    m.def("quat_cphase", &launch_quat_cphase, "Fused in-place CZ / CPHASE gate (CUDA)");
    m.def("quat_2q_cz_fused", &launch_quat_2q_cz_fused, "Fused 2Q quaternion + CZ gate (CUDA)");
    m.def("quat_2q_rzz_fused", &launch_quat_2q_rzz_fused, "Fused 2Q quaternion + RZZ(theta) gate (CUDA)");
    m.def("batched_quat_1q", &launch_batched_quat_1q, "Batched in-place quaternion 1Q gate across B circuits (CUDA)");
    m.def("batched_quat_rzz", &launch_batched_quat_rzz, "Batched in-place RZZ(theta) gate across B circuits (CUDA)");
    m.def("so4_scan_fwd", &launch_so4_scan_fwd, "Fused SO(4) paired unit-quaternion affine parallel scan forward (CUDA)");
    m.def("so4_scan_bwd", &launch_so4_scan_bwd, "Fused SO(4) paired unit-quaternion affine parallel scan backward (CUDA)");
    m.def("qexp_fwd", &launch_qexp_fwd, "Fused Taylor-stabilized SU(2) quaternion exponential forward (CUDA)");
    m.def("qexp_bwd", &launch_qexp_bwd, "Fused Taylor-stabilized SU(2) quaternion exponential backward (CUDA)");
}
