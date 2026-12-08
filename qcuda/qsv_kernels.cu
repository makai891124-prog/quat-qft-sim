#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cmath>

namespace {

template <typename scalar_t>
__global__ void quat_1q_kernel(
    scalar_t* __restrict__ state,
    const int64_t n_pairs,
    const int bit,
    const uint64_t ctrl_mask,
    const double uw,
    const double ux,
    const double uy,
    const double uz,
    const bool has_phase,
    const double pc,
    const double pe) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_pairs) return;

    const uint64_t u_tid = static_cast<uint64_t>(tid);
    const uint64_t low_mask = (1ULL << bit) - 1ULL;
    const uint64_t i0 = ((u_tid >> bit) << (bit + 1)) | (u_tid & low_mask);
    if ((i0 & ctrl_mask) != ctrl_mask) return;
    const uint64_t i1 = i0 | (1ULL << bit);

    const int64_t p0 = static_cast<int64_t>(i0) << 1;
    const int64_t p1 = static_cast<int64_t>(i1) << 1;

    const double a0 = static_cast<double>(state[p0]);
    const double a1 = static_cast<double>(state[p0 + 1]);
    const double b0 = static_cast<double>(state[p1]);
    const double b1 = static_cast<double>(state[p1 + 1]);

    // Quaternion amplitude encoding: s = (Re a, -Im b, Re b, -Im a)
    const double s0 = a0;
    const double s1 = -b1;
    const double s2 = b0;
    const double s3 = -a1;

    double n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3;
    double n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2;
    double n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1;
    double n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0;

    if (has_phase) {
        const double t0 = n0 * pc - n3 * pe;
        const double t1 = n1 * pc + n2 * pe;
        const double t2 = n2 * pc - n1 * pe;
        const double t3 = n0 * pe + n3 * pc;
        n0 = t0; n1 = t1; n2 = t2; n3 = t3;
    }

    state[p0]     = static_cast<scalar_t>(n0);
    state[p0 + 1] = static_cast<scalar_t>(-n3);
    state[p1]     = static_cast<scalar_t>(n2);
    state[p1 + 1] = static_cast<scalar_t>(-n1);
}

template <typename scalar_t>
__global__ void quat_cphase_kernel(
    scalar_t* __restrict__ state,
    const int64_t n_quads,
    const int bit_lo,
    const int bit_hi,
    const double c,
    const double sn,
    const bool is_cz) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_quads) return;

    uint64_t x = static_cast<uint64_t>(tid);
    const uint64_t m_lo = (1ULL << bit_lo) - 1ULL;
    x = ((x >> bit_lo) << (bit_lo + 1)) | (1ULL << bit_lo) | (x & m_lo);
    const uint64_t m_hi = (1ULL << bit_hi) - 1ULL;
    const uint64_t i11 = ((x >> bit_hi) << (bit_hi + 1)) | (1ULL << bit_hi) | (x & m_hi);

    const int64_t p = static_cast<int64_t>(i11) << 1;
    if (is_cz) {
        state[p]     = -state[p];
        state[p + 1] = -state[p + 1];
    } else {
        const double s0 = static_cast<double>(state[p]);
        const double s1 = static_cast<double>(state[p + 1]);
        state[p]     = static_cast<scalar_t>(s0 * c - s1 * sn);
        state[p + 1] = static_cast<scalar_t>(s0 * sn + s1 * c);
    }
}

template <typename scalar_t>
__global__ void quat_2q_cz_fused_kernel(
    scalar_t* __restrict__ state,
    const int64_t n_quads,
    const int bit_lo,
    const int bit_hi,
    const double aw, const double ax, const double ay, const double az,
    const double bw, const double bx, const double by, const double bz,
    const bool apply_a, const bool apply_b, const bool apply_cz) {
    // bit_hi corresponds to first qubit, bit_lo to second qubit (bit_hi > bit_lo)
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_quads) return;

    uint64_t x = static_cast<uint64_t>(tid);
    const uint64_t m_lo = (1ULL << bit_lo) - 1ULL;
    x = ((x >> bit_lo) << (bit_lo + 1)) | (x & m_lo);
    const uint64_t m_hi = (1ULL << bit_hi) - 1ULL;
    const uint64_t i00 = ((x >> bit_hi) << (bit_hi + 1)) | (x & m_hi);
    const uint64_t i01 = i00 | (1ULL << bit_lo);
    const uint64_t i10 = i00 | (1ULL << bit_hi);
    const uint64_t i11 = i10 | (1ULL << bit_lo);

    double r00 = static_cast<double>(state[i00 << 1]);
    double m00 = static_cast<double>(state[(i00 << 1) + 1]);
    double r01 = static_cast<double>(state[i01 << 1]);
    double m01 = static_cast<double>(state[(i01 << 1) + 1]);
    double r10 = static_cast<double>(state[i10 << 1]);
    double m10 = static_cast<double>(state[(i10 << 1) + 1]);
    double r11 = static_cast<double>(state[i11 << 1]);
    double m11 = static_cast<double>(state[(i11 << 1) + 1]);

    auto ham = [](double uw, double ux, double uy, double uz,
                  double& ar, double& ai, double& br, double& bi) {
        const double s0 = ar, s1 = -bi, s2 = br, s3 = -ai;
        const double n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3;
        const double n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2;
        const double n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1;
        const double n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0;
        ar = n0; ai = -n3; br = n2; bi = -n1;
    };

    if (apply_a) {
        ham(aw, ax, ay, az, r00, m00, r10, m10);
        ham(aw, ax, ay, az, r01, m01, r11, m11);
    }
    if (apply_b) {
        ham(bw, bx, by, bz, r00, m00, r01, m01);
        ham(bw, bx, by, bz, r10, m10, r11, m11);
    }
    if (apply_cz) {
        r11 = -r11;
        m11 = -m11;
    }

    state[i00 << 1] = static_cast<scalar_t>(r00); state[(i00 << 1) + 1] = static_cast<scalar_t>(m00);
    state[i01 << 1] = static_cast<scalar_t>(r01); state[(i01 << 1) + 1] = static_cast<scalar_t>(m01);
    state[i10 << 1] = static_cast<scalar_t>(r10); state[(i10 << 1) + 1] = static_cast<scalar_t>(m10);
    state[i11 << 1] = static_cast<scalar_t>(r11); state[(i11 << 1) + 1] = static_cast<scalar_t>(m11);
}

template <typename scalar_t>
__global__ void quat_2q_rzz_fused_kernel(
    scalar_t* __restrict__ state,
    const int64_t n_quads,
    const int bit_lo,
    const int bit_hi,
    const double aw, const double ax, const double ay, const double az,
    const double bw, const double bx, const double by, const double bz,
    const bool apply_a, const bool apply_b,
    const double c_half, const double s_half) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_quads) return;

    uint64_t x = static_cast<uint64_t>(tid);
    const uint64_t m_lo = (1ULL << bit_lo) - 1ULL;
    x = ((x >> bit_lo) << (bit_lo + 1)) | (x & m_lo);
    const uint64_t m_hi = (1ULL << bit_hi) - 1ULL;
    const uint64_t i00 = ((x >> bit_hi) << (bit_hi + 1)) | (x & m_hi);
    const uint64_t i01 = i00 | (1ULL << bit_lo);
    const uint64_t i10 = i00 | (1ULL << bit_hi);
    const uint64_t i11 = i10 | (1ULL << bit_lo);

    double r00 = static_cast<double>(state[i00 << 1]);
    double m00 = static_cast<double>(state[(i00 << 1) + 1]);
    double r01 = static_cast<double>(state[i01 << 1]);
    double m01 = static_cast<double>(state[(i01 << 1) + 1]);
    double r10 = static_cast<double>(state[i10 << 1]);
    double m10 = static_cast<double>(state[(i10 << 1) + 1]);
    double r11 = static_cast<double>(state[i11 << 1]);
    double m11 = static_cast<double>(state[(i11 << 1) + 1]);

    auto ham = [](double uw, double ux, double uy, double uz,
                  double& ar, double& ai, double& br, double& bi) {
        const double s0 = ar, s1 = -bi, s2 = br, s3 = -ai;
        const double n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3;
        const double n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2;
        const double n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1;
        const double n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0;
        ar = n0; ai = -n3; br = n2; bi = -n1;
    };

    if (apply_a) {
        ham(aw, ax, ay, az, r00, m00, r10, m10);
        ham(aw, ax, ay, az, r01, m01, r11, m11);
    }
    if (apply_b) {
        ham(bw, bx, by, bz, r00, m00, r01, m01);
        ham(bw, bx, by, bz, r10, m10, r11, m11);
    }

    // Rzz(theta) = exp(-i theta/2 Z_a Z_b): |00>,|11> get exp(-i theta/2); |01>,|10> get exp(+i theta/2)
    auto rot_neg = [c_half, s_half](double& re, double& im) {
        double nr = re * c_half + im * s_half;
        double ni = im * c_half - re * s_half;
        re = nr; im = ni;
    };
    auto rot_pos = [c_half, s_half](double& re, double& im) {
        double nr = re * c_half - im * s_half;
        double ni = im * c_half + re * s_half;
        re = nr; im = ni;
    };
    rot_neg(r00, m00);
    rot_pos(r01, m01);
    rot_pos(r10, m10);
    rot_neg(r11, m11);

    state[i00 << 1] = static_cast<scalar_t>(r00); state[(i00 << 1) + 1] = static_cast<scalar_t>(m00);
    state[i01 << 1] = static_cast<scalar_t>(r01); state[(i01 << 1) + 1] = static_cast<scalar_t>(m01);
    state[i10 << 1] = static_cast<scalar_t>(r10); state[(i10 << 1) + 1] = static_cast<scalar_t>(m10);
    state[i11 << 1] = static_cast<scalar_t>(r11); state[(i11 << 1) + 1] = static_cast<scalar_t>(m11);
}

template <typename scalar_t>
__global__ void batched_quat_1q_kernel(
    scalar_t* __restrict__ states,
    const scalar_t* __restrict__ quats,
    const int64_t B,
    const int64_t n_pairs,
    const int64_t stride,
    const int bit) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * n_pairs;
    if (tid >= total) return;
    const int64_t b = tid / n_pairs;
    const uint64_t u_pair = static_cast<uint64_t>(tid % n_pairs);

    const uint64_t low_mask = (1ULL << bit) - 1ULL;
    const uint64_t i0 = ((u_pair >> bit) << (bit + 1)) | (u_pair & low_mask);
    const uint64_t i1 = i0 | (1ULL << bit);

    scalar_t* st = states + b * stride;
    const int64_t p0 = static_cast<int64_t>(i0) << 1;
    const int64_t p1 = static_cast<int64_t>(i1) << 1;

    const double uw = static_cast<double>(quats[b * 4 + 0]);
    const double ux = static_cast<double>(quats[b * 4 + 1]);
    const double uy = static_cast<double>(quats[b * 4 + 2]);
    const double uz = static_cast<double>(quats[b * 4 + 3]);

    const double s0 = static_cast<double>(st[p0]);
    const double s3 = -static_cast<double>(st[p0 + 1]);
    const double s2 = static_cast<double>(st[p1]);
    const double s1 = -static_cast<double>(st[p1 + 1]);

    const double n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3;
    const double n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2;
    const double n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1;
    const double n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0;

    st[p0]     = static_cast<scalar_t>(n0);
    st[p0 + 1] = static_cast<scalar_t>(-n3);
    st[p1]     = static_cast<scalar_t>(n2);
    st[p1 + 1] = static_cast<scalar_t>(-n1);
}

template <typename scalar_t>
__global__ void batched_quat_rzz_kernel(
    scalar_t* __restrict__ states,
    const scalar_t* __restrict__ thetas,
    const int64_t B,
    const int64_t n_quads,
    const int64_t stride,
    const int bit_lo,
    const int bit_hi) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = B * n_quads;
    if (tid >= total) return;
    const int64_t b = tid / n_quads;
    uint64_t x = static_cast<uint64_t>(tid % n_quads);

    const uint64_t m_lo = (1ULL << bit_lo) - 1ULL;
    x = ((x >> bit_lo) << (bit_lo + 1)) | (x & m_lo);
    const uint64_t m_hi = (1ULL << bit_hi) - 1ULL;
    const uint64_t i00 = ((x >> bit_hi) << (bit_hi + 1)) | (x & m_hi);
    const uint64_t i01 = i00 | (1ULL << bit_lo);
    const uint64_t i10 = i00 | (1ULL << bit_hi);
    const uint64_t i11 = i10 | (1ULL << bit_lo);

    const double half = 0.5 * static_cast<double>(thetas[b]);
    const double ch = cos(half), sh = sin(half);

    scalar_t* st = states + b * stride;
    auto rot_neg = [ch, sh](scalar_t* p) {
        double re = static_cast<double>(p[0]), im = static_cast<double>(p[1]);
        p[0] = static_cast<scalar_t>(re * ch + im * sh);
        p[1] = static_cast<scalar_t>(im * ch - re * sh);
    };
    auto rot_pos = [ch, sh](scalar_t* p) {
        double re = static_cast<double>(p[0]), im = static_cast<double>(p[1]);
        p[0] = static_cast<scalar_t>(re * ch - im * sh);
        p[1] = static_cast<scalar_t>(im * ch + re * sh);
    };
    rot_neg(st + (i00 << 1));
    rot_pos(st + (i01 << 1));
    rot_pos(st + (i10 << 1));
    rot_neg(st + (i11 << 1));
}

template <typename scalar_t>
__global__ void quat_1q_dist_half_kernel(
    scalar_t* __restrict__ local_chunk,
    const scalar_t* __restrict__ remote_chunk,
    const int64_t n_amps,
    const double uw,
    const double ux,
    const double uy,
    const double uz,
    const bool has_phase,
    const double pc,
    const double pe,
    const bool is_high_half) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_amps) return;
    const int64_t p = tid << 1;

    double a0, a1, b0, b1;
    if (!is_high_half) {
        a0 = static_cast<double>(local_chunk[p]);
        a1 = static_cast<double>(local_chunk[p + 1]);
        b0 = static_cast<double>(remote_chunk[p]);
        b1 = static_cast<double>(remote_chunk[p + 1]);
    } else {
        a0 = static_cast<double>(remote_chunk[p]);
        a1 = static_cast<double>(remote_chunk[p + 1]);
        b0 = static_cast<double>(local_chunk[p]);
        b1 = static_cast<double>(local_chunk[p + 1]);
    }

    // Quaternion amplitude encoding: s = (Re a, -Im b, Re b, -Im a)
    const double s0 = a0;
    const double s1 = -b1;
    const double s2 = b0;
    const double s3 = -a1;

    double n0 = uw * s0 - ux * s1 - uy * s2 - uz * s3;
    double n1 = uw * s1 + ux * s0 + uy * s3 - uz * s2;
    double n2 = uw * s2 - ux * s3 + uy * s0 + uz * s1;
    double n3 = uw * s3 + ux * s2 - uy * s1 + uz * s0;

    if (has_phase) {
        const double t0 = n0 * pc - n3 * pe;
        const double t1 = n1 * pc + n2 * pe;
        const double t2 = n2 * pc - n1 * pe;
        const double t3 = n0 * pe + n3 * pc;
        n0 = t0; n1 = t1; n2 = t2; n3 = t3;
    }

    if (!is_high_half) {
        local_chunk[p]     = static_cast<scalar_t>(n0);
        local_chunk[p + 1] = static_cast<scalar_t>(-n3);
    } else {
        local_chunk[p]     = static_cast<scalar_t>(n2);
        local_chunk[p + 1] = static_cast<scalar_t>(-n1);
    }
}

template <typename scalar_t>
__global__ void quat_diag_1q_phase_kernel(
    scalar_t* __restrict__ state,
    const int64_t n_amps,
    const int local_bit,
    const double c0,
    const double s0,
    const double c1,
    const double s1) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= n_amps) return;
    const bool bit_set = ((static_cast<uint64_t>(tid) >> local_bit) & 1ULL) != 0ULL;
    const double c = bit_set ? c1 : c0;
    const double s = bit_set ? s1 : s0;
    if (c == 1.0 && s == 0.0) return;
    const int64_t p = tid << 1;
    if (c == -1.0 && s == 0.0) {
        state[p]     = -state[p];
        state[p + 1] = -state[p + 1];
    } else {
        const double re = static_cast<double>(state[p]);
        const double im = static_cast<double>(state[p + 1]);
        state[p]     = static_cast<scalar_t>(re * c - im * s);
        state[p + 1] = static_cast<scalar_t>(re * s + im * c);
    }
}

}  // namespace

void launch_quat_1q_dist_half(
    torch::Tensor local_chunk,
    torch::Tensor remote_chunk,
    double uw, double ux, double uy, double uz,
    double phase,
    bool is_high_half) {
    const int64_t n_amps = local_chunk.numel() / 2;
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_amps + threads - 1) / threads);
    const bool has_phase = (phase != 0.0);
    const double pc = has_phase ? std::cos(phase) : 1.0;
    const double pe = has_phase ? -std::sin(phase) : 0.0;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(local_chunk.scalar_type(), "quat_1q_dist_half_cuda", ([&] {
        quat_1q_dist_half_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            local_chunk.data_ptr<scalar_t>(), remote_chunk.data_ptr<scalar_t>(),
            n_amps, uw, ux, uy, uz, has_phase, pc, pe, is_high_half);
    }));
}

void launch_quat_diag_1q_phase(
    torch::Tensor state,
    int n_local_qubits,
    int local_target,
    double c0, double s0,
    double c1, double s1) {
    const int local_bit = n_local_qubits - 1 - local_target;
    const int64_t n_amps = 1LL << n_local_qubits;
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_amps + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "quat_diag_1q_phase_cuda", ([&] {
        quat_diag_1q_phase_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            state.data_ptr<scalar_t>(), n_amps, local_bit, c0, s0, c1, s1);
    }));
}

void launch_quat_1q(
    torch::Tensor state,
    int n_qubits,
    int target,
    uint64_t ctrl_mask,
    double uw, double ux, double uy, double uz,
    double phase) {
    const int bit = n_qubits - 1 - target;
    const int64_t n_pairs = 1LL << (n_qubits - 1);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_pairs + threads - 1) / threads);
    const bool has_phase = (phase != 0.0);
    const double pc = has_phase ? std::cos(phase) : 1.0;
    const double pe = has_phase ? -std::sin(phase) : 0.0;
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "quat_1q_cuda", ([&] {
        quat_1q_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            state.data_ptr<scalar_t>(), n_pairs, bit, ctrl_mask,
            uw, ux, uy, uz, has_phase, pc, pe);
    }));
}

void launch_quat_cphase(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double phi,
    bool is_cz) {
    const int bit_a = n_qubits - 1 - qa;
    const int bit_b = n_qubits - 1 - qb;
    const int bit_hi = bit_a > bit_b ? bit_a : bit_b;
    const int bit_lo = bit_a > bit_b ? bit_b : bit_a;
    const int64_t n_quads = 1LL << (n_qubits - 2);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_quads + threads - 1) / threads);
    const double c = is_cz ? -1.0 : std::cos(phi);
    const double sn = is_cz ? 0.0 : std::sin(phi);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "quat_cphase_cuda", ([&] {
        quat_cphase_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            state.data_ptr<scalar_t>(), n_quads, bit_lo, bit_hi, c, sn, is_cz);
    }));
}

void launch_quat_2q_cz_fused(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double aw, double ax, double ay, double az,
    double bw, double bx, double by, double bz,
    bool apply_a, bool apply_b, bool apply_cz) {
    int bit_a = n_qubits - 1 - qa;
    int bit_b = n_qubits - 1 - qb;
    int bit_hi = bit_a > bit_b ? bit_a : bit_b;
    int bit_lo = bit_a > bit_b ? bit_b : bit_a;
    // Ensure (aw..) acts on bit_hi and (bw..) acts on bit_lo
    if (bit_a < bit_b) {
        std::swap(aw, bw); std::swap(ax, bx); std::swap(ay, by); std::swap(az, bz);
        std::swap(apply_a, apply_b);
    }
    const int64_t n_quads = 1LL << (n_qubits - 2);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_quads + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "quat_2q_cz_fused_cuda", ([&] {
        quat_2q_cz_fused_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            state.data_ptr<scalar_t>(), n_quads, bit_lo, bit_hi,
            aw, ax, ay, az, bw, bx, by, bz, apply_a, apply_b, apply_cz);
    }));
}

void launch_quat_2q_rzz_fused(
    torch::Tensor state,
    int n_qubits,
    int qa,
    int qb,
    double aw, double ax, double ay, double az,
    double bw, double bx, double by, double bz,
    bool apply_a, bool apply_b, double theta) {
    int bit_a = n_qubits - 1 - qa;
    int bit_b = n_qubits - 1 - qb;
    int bit_hi = bit_a > bit_b ? bit_a : bit_b;
    int bit_lo = bit_a > bit_b ? bit_b : bit_a;
    if (bit_a < bit_b) {
        std::swap(aw, bw); std::swap(ax, bx); std::swap(ay, by); std::swap(az, bz);
        std::swap(apply_a, apply_b);
    }
    const int64_t n_quads = 1LL << (n_qubits - 2);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((n_quads + threads - 1) / threads);
    const double c_half = std::cos(0.5 * theta);
    const double s_half = std::sin(0.5 * theta);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(state.scalar_type(), "quat_2q_rzz_fused_cuda", ([&] {
        quat_2q_rzz_fused_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            state.data_ptr<scalar_t>(), n_quads, bit_lo, bit_hi,
            aw, ax, ay, az, bw, bx, by, bz, apply_a, apply_b, c_half, s_half);
    }));
}

void launch_batched_quat_1q(
    torch::Tensor states,
    torch::Tensor quats,
    int n_qubits,
    int target) {
    const int64_t B = states.size(0);
    const int bit = n_qubits - 1 - target;
    const int64_t n_pairs = 1LL << (n_qubits - 1);
    const int64_t stride = 1LL << (n_qubits + 1);
    const int64_t total = B * n_pairs;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    quats = quats.contiguous();

    AT_DISPATCH_FLOATING_TYPES(states.scalar_type(), "batched_quat_1q_cuda", ([&] {
        batched_quat_1q_kernel<scalar_t><<<blocks, threads>>>(
            states.data_ptr<scalar_t>(), quats.data_ptr<scalar_t>(),
            B, n_pairs, stride, bit);
    }));
}

void launch_batched_quat_rzz(
    torch::Tensor states,
    torch::Tensor thetas,
    int n_qubits,
    int qa,
    int qb) {
    const int64_t B = states.size(0);
    const int bit_a = n_qubits - 1 - qa;
    const int bit_b = n_qubits - 1 - qb;
    const int bit_hi = bit_a > bit_b ? bit_a : bit_b;
    const int bit_lo = bit_a > bit_b ? bit_b : bit_a;
    const int64_t n_quads = 1LL << (n_qubits - 2);
    const int64_t stride = 1LL << (n_qubits + 1);
    const int64_t total = B * n_quads;
    const int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    thetas = thetas.contiguous();

    AT_DISPATCH_FLOATING_TYPES(states.scalar_type(), "batched_quat_rzz_cuda", ([&] {
        batched_quat_rzz_kernel<scalar_t><<<blocks, threads>>>(
            states.data_ptr<scalar_t>(), thetas.data_ptr<scalar_t>(),
            B, n_quads, stride, bit_lo, bit_hi);
    }));
}
