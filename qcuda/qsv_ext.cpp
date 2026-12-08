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

void launch_quat_1q_dist_half(
    torch::Tensor local_chunk,
    torch::Tensor remote_chunk,
    double uw, double ux, double uy, double uz,
    double phase,
    bool is_high_half);

void launch_quat_diag_1q_phase(
    torch::Tensor state,
    int n_local_qubits,
    int local_target,
    double c0, double s0,
    double c1, double s1);

torch::Tensor launch_so4_zoh_step_fwd(
    torch::Tensor proj,
    torch::Tensor h_state,
    bool zoh,
    bool use_write_gate);

torch::Tensor launch_cptp_zoh_step_fwd(
    torch::Tensor proj,
    torch::Tensor r_state,
    bool zoh);

torch::Tensor launch_causal_conv1d_step_fwd(
    torch::Tensor x,
    torch::Tensor state,
    torch::Tensor weight,
    torch::Tensor bias,
    bool add_residual);

std::vector<torch::Tensor> launch_so4_zoh_prep_fwd(
    torch::Tensor proj,
    bool zoh,
    bool use_write_gate);

torch::Tensor launch_gated_mul_fwd(torch::Tensor h, torch::Tensor proj);
std::vector<torch::Tensor> launch_gated_mul_bwd(torch::Tensor dy, torch::Tensor h, torch::Tensor proj);

torch::Tensor launch_so4_zoh_prep_bwd(
    torch::Tensor dqL,
    torch::Tensor dqR,
    torch::Tensor dlam,
    torch::Tensor db_eff,
    torch::Tensor dgate,
    torch::Tensor proj,
    bool zoh,
    bool use_write_gate);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quat_1q", &launch_quat_1q, "Fused in-place quaternion 1Q/controlled gate (CUDA)");
    m.def("quat_cphase", &launch_quat_cphase, "Fused in-place CZ / CPHASE gate (CUDA)");
    m.def("quat_2q_cz_fused", &launch_quat_2q_cz_fused, "Fused 2Q quaternion + CZ gate (CUDA)");
    m.def("quat_2q_rzz_fused", &launch_quat_2q_rzz_fused, "Fused 2Q quaternion + RZZ(theta) gate (CUDA)");
    m.def("batched_quat_1q", &launch_batched_quat_1q, "Batched in-place quaternion 1Q gate across B circuits (CUDA)");
    m.def("batched_quat_rzz", &launch_batched_quat_rzz, "Batched in-place RZZ(theta) gate across B circuits (CUDA)");
    m.def("quat_1q_dist_half", &launch_quat_1q_dist_half, "Distributed multi-GPU quaternion 1Q remote-shard update (CUDA)");
    m.def("quat_diag_1q_phase", &launch_quat_diag_1q_phase, "Zero-comm distributed diagonal 1Q phase for cross-GPU CZ/RZZ (CUDA)");
    m.def("so4_scan_fwd", &launch_so4_scan_fwd, "Fused SO(4) paired unit-quaternion affine parallel scan forward (CUDA)");
    m.def("so4_scan_bwd", &launch_so4_scan_bwd, "Fused SO(4) paired unit-quaternion affine parallel scan backward (CUDA)");
    m.def("qexp_fwd", &launch_qexp_fwd, "Fused Taylor-stabilized SU(2) quaternion exponential forward (CUDA)");
    m.def("qexp_bwd", &launch_qexp_bwd, "Fused Taylor-stabilized SU(2) quaternion exponential backward (CUDA)");
    m.def("so4_zoh_step_fwd", &launch_so4_zoh_step_fwd, "Single-launch fused SO(4) ZOH + write-gate + SiLU-gate T=1 decode step (CUDA)");
    m.def("cptp_zoh_step_fwd", &launch_cptp_zoh_step_fwd, "Single-launch fused CPTP Bloch ZOH T=1 decode step (CUDA)");
    m.def("causal_conv1d_step_fwd", &launch_causal_conv1d_step_fwd, "Single-launch fused causal depthwise Conv1d + SiLU T=1 step (CUDA)");
    m.def("so4_zoh_prep_fwd", &launch_so4_zoh_prep_fwd, "Fused SO(4) ZOH + write-gate + qexp pre-scan forward (CUDA)");
    m.def("gated_mul_fwd", &launch_gated_mul_fwd, "Fused h * silu(gate) forward (CUDA)");
    m.def("gated_mul_bwd", &launch_gated_mul_bwd, "Fused h * silu(gate) backward (CUDA)");
    m.def("so4_zoh_prep_bwd", &launch_so4_zoh_prep_bwd, "Fused SO(4) ZOH + write-gate + qexp pre-scan backward (CUDA)");
}
