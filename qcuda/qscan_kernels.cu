// Fused sm_89 CUDA kernels for SO(4) paired unit-quaternion associative parallel scan
// and Taylor-stabilized SU(2) Lie exponential (forward + exact analytical reverse-mode adjoint).
//
// Recurrence:
//   h_t = lam_t * (qL_t * h_{t-1} * conj(qR_t)) + b_t,   t = 0 .. T-1,  h_{-1} = h0.
//
// Associative composition of affine SO(4) operators (qL, qR, lam, b):
//   (qL2, qR2, l2, b2) o (qL1, qR1, l1, b1)
//     = (qL2 * qL1, qR2 * qR1, l2 * l1, l2 * (qL2 * b1 * conj(qR2)) + b2).
//
// Exact reverse-mode adjoint:
//   G_t = g_t + lam_{t+1} * (conj(qL_{t+1}) * G_{t+1} * qR_{t+1}),
//   db_t   = G_t,
//   dlam_t = <G_t, qL_t * h_{t-1} * conj(qR_t)>,
//   dqL_t  = lam_t * (G_t * qR_t * conj(h_{t-1})),
//   dqR_t  = lam_t * (conj(G_t) * qL_t * h_{t-1}),
//   dh0    = lam_0 * (conj(qL_0) * G_0 * qR_0).

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>

namespace qscan {
namespace {

template <typename T>
struct Q {
    T w, x, y, z;
};

template <typename T>
__device__ __forceinline__ Q<T> qzero() {
    return Q<T>{T(0), T(0), T(0), T(0)};
}

template <typename T>
__device__ __forceinline__ Q<T> qone() {
    return Q<T>{T(1), T(0), T(0), T(0)};
}

template <typename T>
__device__ __forceinline__ Q<T> qconj(const Q<T>& a) {
    return Q<T>{a.w, -a.x, -a.y, -a.z};
}

template <typename T>
__device__ __forceinline__ Q<T> qadd(const Q<T>& a, const Q<T>& b) {
    return Q<T>{a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
}

template <typename T>
__device__ __forceinline__ Q<T> qscale(T s, const Q<T>& a) {
    return Q<T>{s * a.w, s * a.x, s * a.y, s * a.z};
}

template <typename T>
__device__ __forceinline__ T qdot(const Q<T>& a, const Q<T>& b) {
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T>
__device__ __forceinline__ Q<T> qmul(const Q<T>& a, const Q<T>& b) {
    Q<T> r;
    r.w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    r.x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    r.y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    r.z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return r;
}

template <typename T>
__device__ __forceinline__ Q<T> so4_act(const Q<T>& qL, const Q<T>& h, const Q<T>& qR) {
    return qmul(qmul(qL, h), qconj(qR));
}

template <typename T>
__device__ __forceinline__ Q<T> ldq(const T* p) {
    return Q<T>{p[0], p[1], p[2], p[3]};
}

template <>
__device__ __forceinline__ Q<float> ldq<float>(const float* p) {
    float4 v = *reinterpret_cast<const float4*>(p);
    return Q<float>{v.x, v.y, v.z, v.w};
}

template <typename T>
__device__ __forceinline__ void stq(T* p, const Q<T>& q) {
    p[0] = q.w;
    p[1] = q.x;
    p[2] = q.y;
    p[3] = q.z;
}

template <>
__device__ __forceinline__ void stq<float>(float* p, const Q<float>& q) {
    *reinterpret_cast<float4*>(p) = make_float4(q.w, q.x, q.y, q.z);
}

constexpr int kBlock = 128;

// Layout for tensors: qL, qR, b, h, gh are (B, T, K, 4); lam is (B, T, K); h0 is (B, K, 4).
// Segment workspace entry per (lane, seg): 16 scalars (64B aligned for float4!)
// Layout: CL(4) | CR(4) | V(4) | LM(1) | pad(3).
template <typename T, bool BWD>
__device__ __forceinline__ void load_step(
    const T* qL, const T* qR, const T* lam, const T* u,
    int64_t base, int64_t K, int64_t Tn, int64_t i,
    Q<T>& aL, Q<T>& aR, T& al, Q<T>& in) {
    if (!BWD) {
        int64_t idx = base + i * K;
        aL = ldq<T>(qL + idx * 4);
        aR = ldq<T>(qR + idx * 4);
        al = lam[idx];
        in = ldq<T>(u + idx * 4);
    } else {
        int64_t t = Tn - 1 - i;
        if (t + 1 < Tn) {
            int64_t nxt = base + (t + 1) * K;
            aL = qconj(ldq<T>(qL + nxt * 4));
            aR = qconj(ldq<T>(qR + nxt * 4));
            al = lam[nxt];
        } else {
            aL = qzero<T>();
            aR = qzero<T>();
            al = T(0);
        }
        in = ldq<T>(u + (base + t * K) * 4);
    }
}

template <typename T, bool BWD>
__global__ void so4_seg_reduce(
    const T* __restrict__ qL, const T* __restrict__ qR,
    const T* __restrict__ lam, const T* __restrict__ u,
    T* __restrict__ seg,
    int64_t lanes, int64_t K, int64_t Tn, int S) {
    int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int m = blockIdx.y;
    int64_t L = (Tn + S - 1) / S;
    int64_t i0 = static_cast<int64_t>(m) * L;
    int64_t i1 = i0 + L < Tn ? i0 + L : Tn;
    int64_t base = (lane / K) * Tn * K + (lane % K);

    Q<T> CL = qone<T>(), CR = qone<T>(), V = qzero<T>();
    T LM = T(1);
#pragma unroll 2
    for (int64_t i = i0; i < i1; ++i) {
        Q<T> aL, aR, in;
        T al;
        load_step<T, BWD>(qL, qR, lam, u, base, K, Tn, i, aL, aR, al, in);
        CL = qmul(aL, CL);
        CR = qmul(aR, CR);
        LM = al * LM;
        V = qadd(qscale(al, so4_act(aL, V, aR)), in);
    }
    T* o = seg + (lane * S + m) * 16;
    stq<T>(o + 0, CL);
    stq<T>(o + 4, CR);
    stq<T>(o + 8, V);
    o[12] = LM;
}

template <typename T>
__global__ void so4_seg_carry(
    const T* __restrict__ init,
    const T* __restrict__ seg,
    T* __restrict__ carry,
    int64_t lanes, int S) {
    int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    Q<T> h = ldq<T>(init + lane * 4);
    for (int m = 0; m < S; ++m) {
        stq<T>(carry + (lane * S + m) * 4, h);
        const T* s = seg + (lane * S + m) * 16;
        Q<T> CL = ldq<T>(s + 0);
        Q<T> CR = ldq<T>(s + 4);
        Q<T> V = ldq<T>(s + 8);
        T LM = s[12];
        h = qadd(qscale(LM, so4_act(CL, h, CR)), V);
    }
}

template <typename T>
__global__ void so4_apply_fwd(
    const T* __restrict__ qL, const T* __restrict__ qR,
    const T* __restrict__ lam, const T* __restrict__ b,
    const T* __restrict__ carry, T* __restrict__ h,
    int64_t lanes, int64_t K, int64_t Tn, int S) {
    int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int m = blockIdx.y;
    int64_t L = (Tn + S - 1) / S;
    int64_t i0 = static_cast<int64_t>(m) * L;
    int64_t i1 = i0 + L < Tn ? i0 + L : Tn;
    int64_t base = (lane / K) * Tn * K + (lane % K);

    Q<T> s = ldq<T>(carry + (lane * S + m) * 4);
#pragma unroll 2
    for (int64_t i = i0; i < i1; ++i) {
        Q<T> aL, aR, in;
        T al;
        load_step<T, false>(qL, qR, lam, b, base, K, Tn, i, aL, aR, al, in);
        s = qadd(qscale(al, so4_act(aL, s, aR)), in);
        stq<T>(h + (base + i * K) * 4, s);
    }
}

template <typename T>
__global__ void so4_apply_bwd(
    const T* __restrict__ qL, const T* __restrict__ qR,
    const T* __restrict__ lam, const T* __restrict__ hfwd,
    const T* __restrict__ h0, const T* __restrict__ gh,
    const T* __restrict__ carry,
    T* __restrict__ dqL, T* __restrict__ dqR,
    T* __restrict__ dlam, T* __restrict__ db, T* __restrict__ dh0,
    int64_t lanes, int64_t K, int64_t Tn, int S) {
    int64_t lane = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int m = blockIdx.y;
    int64_t L = (Tn + S - 1) / S;
    int64_t i0 = static_cast<int64_t>(m) * L;
    int64_t i1 = i0 + L < Tn ? i0 + L : Tn;
    int64_t base = (lane / K) * Tn * K + (lane % K);

    Q<T> G = ldq<T>(carry + (lane * S + m) * 4);
#pragma unroll 2
    for (int64_t i = i0; i < i1; ++i) {
        Q<T> aL, aR, in;
        T al;
        load_step<T, true>(qL, qR, lam, gh, base, K, Tn, i, aL, aR, al, in);
        G = qadd(qscale(al, so4_act(aL, G, aR)), in);

        int64_t t = Tn - 1 - i;
        int64_t idx = base + t * K;
        Q<T> ql_t = ldq<T>(qL + idx * 4);
        Q<T> qr_t = ldq<T>(qR + idx * 4);
        T lam_t = lam[idx];
        Q<T> hp = (t > 0) ? ldq<T>(hfwd + (base + (t - 1) * K) * 4) : ldq<T>(h0 + lane * 4);

        Q<T> rot = so4_act(ql_t, hp, qr_t);
        stq<T>(db + idx * 4, G);
        dlam[idx] = qdot(G, rot);
        stq<T>(dqL + idx * 4, qscale(lam_t, qmul(qmul(G, qr_t), qconj(hp))));
        stq<T>(dqR + idx * 4, qscale(lam_t, qmul(qmul(qconj(G), ql_t), hp)));

        if (t == 0) {
            stq<T>(dh0 + lane * 4, qscale(lam_t, qmul(qmul(qconj(ql_t), G), qr_t)));
        }
    }
}

template <typename T>
__device__ __forceinline__ T t_sin(T x);
template <> __device__ __forceinline__ float t_sin<float>(float x) { return sinf(x); }
template <> __device__ __forceinline__ double t_sin<double>(double x) { return sin(x); }

template <typename T>
__device__ __forceinline__ T t_cos(T x);
template <> __device__ __forceinline__ float t_cos<float>(float x) { return cosf(x); }
template <> __device__ __forceinline__ double t_cos<double>(double x) { return cos(x); }

template <typename T>
__device__ __forceinline__ T t_sqrt(T x);
template <> __device__ __forceinline__ float t_sqrt<float>(float x) { return sqrtf(x); }
template <> __device__ __forceinline__ double t_sqrt<double>(double x) { return sqrt(x); }

template <typename T>
__global__ void qexp_fwd_kernel(const T* __restrict__ w, T* __restrict__ q, int64_t N) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    T x = w[i * 3 + 0], y = w[i * 3 + 1], z = w[i * 3 + 2];
    T n2 = x * x + y * y + z * z;
    T cw, s;
    if (n2 < T(1e-4)) {
        cw = T(1) - n2 * T(0.5) + n2 * n2 * T(1.0 / 24.0);
        s = T(1) - n2 * T(1.0 / 6.0) + n2 * n2 * T(1.0 / 120.0);
    } else {
        T n = t_sqrt<T>(n2);
        cw = t_cos<T>(n);
        s = t_sin<T>(n) / n;
    }
    stq<T>(q + i * 4, Q<T>{cw, s * x, s * y, s * z});
}

template <typename T>
__global__ void qexp_bwd_kernel(const T* __restrict__ gq, const T* __restrict__ w, T* __restrict__ gw, int64_t N) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    T x = w[i * 3 + 0], y = w[i * 3 + 1], z = w[i * 3 + 2];
    Q<T> u = ldq<T>(gq + i * 4);
    T n2 = x * x + y * y + z * z;
    T s, r;
    // q = (cos n, s * w), where s = sin(n)/n.
    // d(cos n)/dw = -s * w.
    // d(s)/dw = r * w, where r = (n cos n - sin n) / n^3 = -1/3 + n^2/30 - n^4/840 + ...
    if (n2 < T(1e-3)) {
        s = T(1) - n2 * T(1.0 / 6.0) + n2 * n2 * T(1.0 / 120.0) - n2 * n2 * n2 * T(1.0 / 5040.0);
        r = T(-1.0 / 3.0) + n2 * T(1.0 / 30.0) - n2 * n2 * T(1.0 / 840.0) + n2 * n2 * n2 * T(1.0 / 45360.0);
    } else {
        T n = t_sqrt<T>(n2);
        T sn = t_sin<T>(n), cn = t_cos<T>(n);
        s = sn / n;
        r = (n * cn - sn) / (n2 * n);
    }
    T dot_uv = u.x * x + u.y * y + u.z * z;
    T coeff = -u.w * s + r * dot_uv;
    gw[i * 3 + 0] = s * u.x + coeff * x;
    gw[i * 3 + 1] = s * u.y + coeff * y;
    gw[i * 3 + 2] = s * u.z + coeff * z;
}

__device__ __forceinline__ float f_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float f_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ Q<float> qexp_f32(float x, float y, float z) {
    float n2 = x * x + y * y + z * z;
    float cw, s;
    if (n2 < 1e-4f) {
        cw = 1.0f - n2 * 0.5f + n2 * n2 * (1.0f / 24.0f);
        s = 1.0f - n2 * (1.0f / 6.0f) + n2 * n2 * (1.0f / 120.0f);
    } else {
        float n = sqrtf(n2);
        cw = cosf(n);
        s = sinf(n) / n;
    }
    return Q<float>{cw, s * x, s * y, s * z};
}

__device__ __forceinline__ void qexp_vjp_f32(
    const Q<float>& u, float x, float y, float z,
    float& gx, float& gy, float& gz) {
    float n2 = x * x + y * y + z * z;
    float s, r;
    if (n2 < 1e-3f) {
        s = 1.0f - n2 * (1.0f / 6.0f) + n2 * n2 * (1.0f / 120.0f) - n2 * n2 * n2 * (1.0f / 5040.0f);
        r = (-1.0f / 3.0f) + n2 * (1.0f / 30.0f) - n2 * n2 * (1.0f / 840.0f) + n2 * n2 * n2 * (1.0f / 45360.0f);
    } else {
        float n = sqrtf(n2);
        float sn = sinf(n), cn = cosf(n);
        s = sn / n;
        r = (n * cn - sn) / (n2 * n);
    }
    float dot_uv = u.x * x + u.y * y + u.z * z;
    float coeff = -u.w * s + r * dot_uv;
    gx = s * u.x + coeff * x;
    gy = s * u.y + coeff * y;
    gz = s * u.z + coeff * z;
}

template <typename io_t>
__global__ void so4_zoh_step_fwd_kernel(
    const io_t* __restrict__ proj,
    float* __restrict__ h_state,
    io_t* __restrict__ out,
    int64_t N,
    bool zoh,
    bool use_write_gate) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const io_t* p = proj + i * 16;

    float wLx = static_cast<float>(p[0]);
    float wLy = static_cast<float>(p[1]);
    float wLz = static_cast<float>(p[2]);
    float wRx = static_cast<float>(p[3]);
    float wRy = static_cast<float>(p[4]);
    float wRz = static_cast<float>(p[5]);
    Q<float> b_raw{
        static_cast<float>(p[6]),
        static_cast<float>(p[7]),
        static_cast<float>(p[8]),
        static_cast<float>(p[9])
    };
    float lam_logit = static_cast<float>(p[10]);
    float w_logit = static_cast<float>(p[11]);
    float g0 = static_cast<float>(p[12]);
    float g1 = static_cast<float>(p[13]);
    float g2 = static_cast<float>(p[14]);
    float g3 = static_cast<float>(p[15]);

    float lam = f_sigmoid(lam_logit);
    float dt = zoh ? (1.0f - lam) : 1.0f;
    float wg = use_write_gate ? f_sigmoid(w_logit) : 1.0f;
    float sz = zoh ? sqrtf(fmaxf(1.0f - lam * lam, 1e-6f)) : 1.0f;
    float b_scale = wg * sz;

    Q<float> qL = qexp_f32(dt * wLx, dt * wLy, dt * wLz);
    Q<float> qR = qexp_f32(dt * wRx, dt * wRy, dt * wRz);
    Q<float> h_prev = ldq<float>(h_state + i * 4);
    Q<float> h_new = qadd(qscale(lam, so4_act(qL, h_prev, qR)), qscale(b_scale, b_raw));
    stq<float>(h_state + i * 4, h_new);

    io_t* o = out + i * 4;
    o[0] = static_cast<io_t>(h_new.w * f_silu(g0));
    o[1] = static_cast<io_t>(h_new.x * f_silu(g1));
    o[2] = static_cast<io_t>(h_new.y * f_silu(g2));
    o[3] = static_cast<io_t>(h_new.z * f_silu(g3));
}

template <typename io_t>
__global__ void cptp_zoh_step_fwd_kernel(
    const io_t* __restrict__ proj,
    float* __restrict__ r_state,
    io_t* __restrict__ out,
    int64_t N,
    bool zoh) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const io_t* p = proj + i * 11;

    float ox = static_cast<float>(p[0]);
    float oy = static_cast<float>(p[1]);
    float oz = static_cast<float>(p[2]);
    float k0 = static_cast<float>(p[3]);
    float k1 = static_cast<float>(p[4]);
    float k2 = static_cast<float>(p[5]);
    float k3 = static_cast<float>(p[6]);
    float damp = static_cast<float>(p[7]);
    float dx = static_cast<float>(p[8]);
    float dy = static_cast<float>(p[9]);
    float dz = static_cast<float>(p[10]);

    float m = fmaxf(fmaxf(k0, k1), fmaxf(k2, k3));
    float e0 = expf(k0 - m);
    float e1 = expf(k1 - m);
    float e2 = expf(k2 - m);
    float e3 = expf(k3 - m);
    float p_coh = e0 / (e0 + e1 + e2 + e3);

    float gamma = f_sigmoid(damp);
    float lam = (1.0f - gamma) * p_coh;
    float dt = zoh ? (1.0f - lam) : 1.0f;
    Q<float> q = qexp_f32(dt * ox, dt * oy, dt * oz);

    float dn = sqrtf(dx * dx + dy * dy + dz * dz + 1e-8f);
    float inv_d = gamma / fmaxf(dn, 1.0f);

    Q<float> r_prev = ldq<float>(r_state + i * 4);
    r_prev.w = 0.0f;  // Exact zero scalar leak invariant
    Q<float> rot = so4_act(q, r_prev, q);
    Q<float> r_new{
        0.0f,
        lam * rot.x + dx * inv_d,
        lam * rot.y + dy * inv_d,
        lam * rot.z + dz * inv_d
    };
    stq<float>(r_state + i * 4, r_new);

    io_t* o = out + i * 3;
    o[0] = static_cast<io_t>(r_new.x);
    o[1] = static_cast<io_t>(r_new.y);
    o[2] = static_cast<io_t>(r_new.z);
}

template <typename io_t>
__global__ void causal_conv1d_step_fwd_kernel(
    const io_t* __restrict__ x,
    io_t* __restrict__ state,
    const io_t* __restrict__ weight,
    const io_t* __restrict__ bias,
    io_t* __restrict__ out,
    int64_t B,
    int64_t D,
    int K_m1,
    bool add_residual) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int64_t d = idx % D;
    const int K = K_m1 + 1;
    io_t* st = state + idx * K_m1;
    const io_t* w = weight + d * K;

    float xv = static_cast<float>(x[idx]);
    float acc = bias != nullptr ? static_cast<float>(bias[d]) : 0.0f;
    for (int j = 0; j < K_m1; ++j) {
        acc += static_cast<float>(w[j]) * static_cast<float>(st[j]);
    }
    acc += static_cast<float>(w[K_m1]) * xv;

    for (int j = 0; j < K_m1 - 1; ++j) {
        st[j] = st[j + 1];
    }
    if (K_m1 > 0) {
        st[K_m1 - 1] = static_cast<io_t>(xv);
    }

    float s = f_silu(acc);
    out[idx] = static_cast<io_t>(add_residual ? (xv + s) : s);
}

template <typename io_t>
__global__ void so4_zoh_prep_fwd_kernel(
    const io_t* __restrict__ proj,
    float* __restrict__ qL_out,
    float* __restrict__ qR_out,
    float* __restrict__ lam_out,
    float* __restrict__ b_out,
    int64_t N,
    bool zoh,
    bool use_write_gate) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const io_t* p = proj + i * 16;

    float wLx = static_cast<float>(p[0]);
    float wLy = static_cast<float>(p[1]);
    float wLz = static_cast<float>(p[2]);
    float wRx = static_cast<float>(p[3]);
    float wRy = static_cast<float>(p[4]);
    float wRz = static_cast<float>(p[5]);
    float b0 = static_cast<float>(p[6]);
    float b1 = static_cast<float>(p[7]);
    float b2 = static_cast<float>(p[8]);
    float b3 = static_cast<float>(p[9]);
    float lam_logit = static_cast<float>(p[10]);
    float w_logit = static_cast<float>(p[11]);

    float lam = f_sigmoid(lam_logit);
    float dt = zoh ? (1.0f - lam) : 1.0f;
    float wg = use_write_gate ? f_sigmoid(w_logit) : 1.0f;
    float sz = zoh ? sqrtf(fmaxf(1.0f - lam * lam, 1e-6f)) : 1.0f;
    float b_scale = wg * sz;

    Q<float> qL = qexp_f32(dt * wLx, dt * wLy, dt * wLz);
    Q<float> qR = qexp_f32(dt * wRx, dt * wRy, dt * wRz);
    stq<float>(qL_out + i * 4, qL);
    stq<float>(qR_out + i * 4, qR);
    lam_out[i] = lam;
    stq<float>(b_out + i * 4, Q<float>{b_scale * b0, b_scale * b1, b_scale * b2, b_scale * b3});
}

template <typename io_t>
__global__ void gated_mul_fwd_kernel(
    const float* __restrict__ h,
    const io_t* __restrict__ proj,
    io_t* __restrict__ y,
    int64_t N) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    Q<float> hv = ldq<float>(h + i * 4);
    const io_t* g = proj + i * 16 + 12;
    io_t* o = y + i * 4;
    o[0] = static_cast<io_t>(hv.w * f_silu(static_cast<float>(g[0])));
    o[1] = static_cast<io_t>(hv.x * f_silu(static_cast<float>(g[1])));
    o[2] = static_cast<io_t>(hv.y * f_silu(static_cast<float>(g[2])));
    o[3] = static_cast<io_t>(hv.z * f_silu(static_cast<float>(g[3])));
}

template <typename io_t>
__global__ void gated_mul_bwd_kernel(
    const io_t* __restrict__ dy,
    const float* __restrict__ h,
    const io_t* __restrict__ proj,
    float* __restrict__ gh,
    float* __restrict__ dgate,
    int64_t N) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    Q<float> hv = ldq<float>(h + i * 4);
    const io_t* dyp = dy + i * 4;
    const io_t* gp = proj + i * 16 + 12;
    float hv_arr[4] = {hv.w, hv.x, hv.y, hv.z};
    float gh_arr[4], dg_arr[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float g = static_cast<float>(gp[c]);
        float dyv = static_cast<float>(dyp[c]);
        float sig = f_sigmoid(g);
        float silu_g = g * sig;
        float dsilu_g = sig * (1.0f + g * (1.0f - sig));
        gh_arr[c] = dyv * silu_g;
        dg_arr[c] = dyv * hv_arr[c] * dsilu_g;
    }
    stq<float>(gh + i * 4, Q<float>{gh_arr[0], gh_arr[1], gh_arr[2], gh_arr[3]});
    stq<float>(dgate + i * 4, Q<float>{dg_arr[0], dg_arr[1], dg_arr[2], dg_arr[3]});
}

template <typename io_t>
__global__ void so4_zoh_prep_bwd_kernel(
    const float* __restrict__ dqL,
    const float* __restrict__ dqR,
    const float* __restrict__ dlam_scan,
    const float* __restrict__ db_eff,
    const float* __restrict__ dgate,
    const io_t* __restrict__ proj,
    io_t* __restrict__ dproj,
    int64_t N,
    bool zoh,
    bool use_write_gate) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const io_t* p = proj + i * 16;

    float wLx = static_cast<float>(p[0]);
    float wLy = static_cast<float>(p[1]);
    float wLz = static_cast<float>(p[2]);
    float wRx = static_cast<float>(p[3]);
    float wRy = static_cast<float>(p[4]);
    float wRz = static_cast<float>(p[5]);
    float b0 = static_cast<float>(p[6]);
    float b1 = static_cast<float>(p[7]);
    float b2 = static_cast<float>(p[8]);
    float b3 = static_cast<float>(p[9]);
    float lam_logit = static_cast<float>(p[10]);
    float w_logit = static_cast<float>(p[11]);

    float lam = f_sigmoid(lam_logit);
    float dt = zoh ? (1.0f - lam) : 1.0f;
    float wg = use_write_gate ? f_sigmoid(w_logit) : 1.0f;
    float one_m_l2 = 1.0f - lam * lam;
    bool clamped = (one_m_l2 <= 1e-6f);
    float sz = zoh ? sqrtf(clamped ? 1e-6f : one_m_l2) : 1.0f;
    float b_scale = wg * sz;

    Q<float> gql = ldq<float>(dqL + i * 4);
    Q<float> gqr = ldq<float>(dqR + i * 4);
    Q<float> gbe = ldq<float>(db_eff + i * 4);
    Q<float> ggt = ldq<float>(dgate + i * 4);

    float dwLe_x, dwLe_y, dwLe_z;
    float dwRe_x, dwRe_y, dwRe_z;
    qexp_vjp_f32(gql, dt * wLx, dt * wLy, dt * wLz, dwLe_x, dwLe_y, dwLe_z);
    qexp_vjp_f32(gqr, dt * wRx, dt * wRy, dt * wRz, dwRe_x, dwRe_y, dwRe_z);

    float dot_db_b = gbe.w * b0 + gbe.x * b1 + gbe.y * b2 + gbe.z * b3;
    float dw_logit = use_write_gate ? (dot_db_b * sz * wg * (1.0f - wg)) : 0.0f;

    float dlam_tot = dlam_scan[i];
    if (zoh) {
        dlam_tot -= (dwLe_x * wLx + dwLe_y * wLy + dwLe_z * wLz);
        dlam_tot -= (dwRe_x * wRx + dwRe_y * wRy + dwRe_z * wRz);
        if (!clamped) {
            dlam_tot += dot_db_b * wg * (-lam / sz);
        }
    }
    float dlam_logit = dlam_tot * lam * (1.0f - lam);

    io_t* dp = dproj + i * 16;
    dp[0] = static_cast<io_t>(dt * dwLe_x);
    dp[1] = static_cast<io_t>(dt * dwLe_y);
    dp[2] = static_cast<io_t>(dt * dwLe_z);
    dp[3] = static_cast<io_t>(dt * dwRe_x);
    dp[4] = static_cast<io_t>(dt * dwRe_y);
    dp[5] = static_cast<io_t>(dt * dwRe_z);
    dp[6] = static_cast<io_t>(b_scale * gbe.w);
    dp[7] = static_cast<io_t>(b_scale * gbe.x);
    dp[8] = static_cast<io_t>(b_scale * gbe.y);
    dp[9] = static_cast<io_t>(b_scale * gbe.z);
    dp[10] = static_cast<io_t>(dlam_logit);
    dp[11] = static_cast<io_t>(dw_logit);
    dp[12] = static_cast<io_t>(ggt.w);
    dp[13] = static_cast<io_t>(ggt.x);
    dp[14] = static_cast<io_t>(ggt.y);
    dp[15] = static_cast<io_t>(ggt.z);
}

inline int pick_segments(int64_t T) {
    if (T <= 32) return 1;
    int s = static_cast<int>((T + 31) / 32);
    if (s > 64) s = 64;
    return s;
}

}  // namespace
}  // namespace qscan

torch::Tensor launch_so4_scan_fwd(
    torch::Tensor qL,
    torch::Tensor qR,
    torch::Tensor lam,
    torch::Tensor b,
    torch::Tensor h0) {
    qL = qL.contiguous();
    qR = qR.contiguous();
    lam = lam.contiguous();
    b = b.contiguous();
    h0 = h0.contiguous();

    const int64_t B = qL.size(0);
    const int64_t Tn = qL.size(1);
    const int64_t K = qL.size(2);
    const int64_t lanes = B * K;
    const int S = qscan::pick_segments(Tn);

    auto h = torch::empty_like(b);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(static_cast<unsigned>((lanes + qscan::kBlock - 1) / qscan::kBlock), static_cast<unsigned>(S));
    unsigned grid1 = static_cast<unsigned>((lanes + qscan::kBlock - 1) / qscan::kBlock);

    AT_DISPATCH_FLOATING_TYPES(qL.scalar_type(), "so4_scan_fwd_cuda", ([&] {
        if (S > 1) {
            auto ws = torch::empty({lanes * S * 20}, qL.options());
            scalar_t* seg = ws.data_ptr<scalar_t>();
            scalar_t* carry = seg + lanes * S * 16;
            qscan::so4_seg_reduce<scalar_t, false><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                seg, lanes, K, Tn, S);
            qscan::so4_seg_carry<scalar_t><<<grid1, qscan::kBlock, 0, stream>>>(
                h0.data_ptr<scalar_t>(), seg, carry, lanes, S);
            qscan::so4_apply_fwd<scalar_t><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                carry, h.data_ptr<scalar_t>(), lanes, K, Tn, S);
        } else {
            qscan::so4_apply_fwd<scalar_t><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                h0.data_ptr<scalar_t>(), h.data_ptr<scalar_t>(), lanes, K, Tn, 1);
        }
    }));
    return h;
}

std::vector<torch::Tensor> launch_so4_scan_bwd(
    torch::Tensor qL,
    torch::Tensor qR,
    torch::Tensor lam,
    torch::Tensor hfwd,
    torch::Tensor h0,
    torch::Tensor gh) {
    qL = qL.contiguous();
    qR = qR.contiguous();
    lam = lam.contiguous();
    hfwd = hfwd.contiguous();
    h0 = h0.contiguous();
    gh = gh.contiguous();

    const int64_t B = qL.size(0);
    const int64_t Tn = qL.size(1);
    const int64_t K = qL.size(2);
    const int64_t lanes = B * K;
    const int S = qscan::pick_segments(Tn);

    auto dqL = torch::empty_like(qL);
    auto dqR = torch::empty_like(qR);
    auto dlam = torch::empty_like(lam);
    auto db = torch::empty_like(gh);
    auto dh0 = torch::empty_like(h0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    dim3 grid(static_cast<unsigned>((lanes + qscan::kBlock - 1) / qscan::kBlock), static_cast<unsigned>(S));
    unsigned grid1 = static_cast<unsigned>((lanes + qscan::kBlock - 1) / qscan::kBlock);

    AT_DISPATCH_FLOATING_TYPES(qL.scalar_type(), "so4_scan_bwd_cuda", ([&] {
        auto zero_init = torch::zeros({lanes * 4}, qL.options());
        if (S > 1) {
            auto ws = torch::empty({lanes * S * 20}, qL.options());
            scalar_t* seg = ws.data_ptr<scalar_t>();
            scalar_t* carry = seg + lanes * S * 16;
            qscan::so4_seg_reduce<scalar_t, true><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), gh.data_ptr<scalar_t>(),
                seg, lanes, K, Tn, S);
            qscan::so4_seg_carry<scalar_t><<<grid1, qscan::kBlock, 0, stream>>>(
                zero_init.data_ptr<scalar_t>(), seg, carry, lanes, S);
            qscan::so4_apply_bwd<scalar_t><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), hfwd.data_ptr<scalar_t>(),
                h0.data_ptr<scalar_t>(), gh.data_ptr<scalar_t>(),
                carry, dqL.data_ptr<scalar_t>(), dqR.data_ptr<scalar_t>(),
                dlam.data_ptr<scalar_t>(), db.data_ptr<scalar_t>(), dh0.data_ptr<scalar_t>(),
                lanes, K, Tn, S);
        } else {
            qscan::so4_apply_bwd<scalar_t><<<grid, qscan::kBlock, 0, stream>>>(
                qL.data_ptr<scalar_t>(), qR.data_ptr<scalar_t>(),
                lam.data_ptr<scalar_t>(), hfwd.data_ptr<scalar_t>(),
                h0.data_ptr<scalar_t>(), gh.data_ptr<scalar_t>(),
                zero_init.data_ptr<scalar_t>(), dqL.data_ptr<scalar_t>(), dqR.data_ptr<scalar_t>(),
                dlam.data_ptr<scalar_t>(), db.data_ptr<scalar_t>(), dh0.data_ptr<scalar_t>(),
                lanes, K, Tn, 1);
        }
    }));
    return {dqL, dqR, dlam, db, dh0};
}

torch::Tensor launch_qexp_fwd(torch::Tensor w) {
    w = w.contiguous();
    auto sizes = w.sizes().vec();
    sizes.back() = 4;
    auto q = torch::empty(sizes, w.options());
    const int64_t N = w.numel() / 3;
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "qexp_fwd_cuda", ([&] {
        qscan::qexp_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            w.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), N);
    }));
    return q;
}

torch::Tensor launch_qexp_bwd(torch::Tensor gq, torch::Tensor w) {
    gq = gq.contiguous();
    w = w.contiguous();
    auto gw = torch::empty_like(w);
    const int64_t N = w.numel() / 3;
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(w.scalar_type(), "qexp_bwd_cuda", ([&] {
        qscan::qexp_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            gq.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), gw.data_ptr<scalar_t>(), N);
    }));
    return gw;
}

torch::Tensor launch_so4_zoh_step_fwd(
    torch::Tensor proj,
    torch::Tensor h_state,
    bool zoh,
    bool use_write_gate) {
    proj = proj.contiguous();
    TORCH_CHECK(h_state.is_contiguous() && h_state.scalar_type() == at::kFloat, "h_state must be contiguous float32");
    const int64_t B = proj.size(0);
    const int64_t K = proj.size(1);
    const int64_t N = B * K;
    auto out = torch::empty({B, K * 4}, proj.options());
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "so4_zoh_step_fwd_cuda", ([&] {
        qscan::so4_zoh_step_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            proj.data_ptr<scalar_t>(), h_state.data_ptr<float>(), out.data_ptr<scalar_t>(),
            N, zoh, use_write_gate);
    }));
    return out;
}

torch::Tensor launch_cptp_zoh_step_fwd(
    torch::Tensor proj,
    torch::Tensor r_state,
    bool zoh) {
    proj = proj.contiguous();
    TORCH_CHECK(r_state.is_contiguous() && r_state.scalar_type() == at::kFloat, "r_state must be contiguous float32");
    const int64_t B = proj.size(0);
    const int64_t K = proj.size(1);
    const int64_t N = B * K;
    auto out = torch::empty({B, K * 3}, proj.options());
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "cptp_zoh_step_fwd_cuda", ([&] {
        qscan::cptp_zoh_step_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            proj.data_ptr<scalar_t>(), r_state.data_ptr<float>(), out.data_ptr<scalar_t>(),
            N, zoh);
    }));
    return out;
}

torch::Tensor launch_causal_conv1d_step_fwd(
    torch::Tensor x,
    torch::Tensor state,
    torch::Tensor weight,
    torch::Tensor bias,
    bool add_residual) {
    x = x.contiguous();
    weight = weight.contiguous();
    TORCH_CHECK(state.is_contiguous(), "conv state must be contiguous");
    const int64_t B = x.size(0);
    const int64_t D = x.size(1);
    const int K_m1 = static_cast<int>(state.size(2));
    auto out = torch::empty_like(x);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((B * D + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, x.scalar_type(), "causal_conv1d_step_fwd_cuda", ([&] {
        const scalar_t* b_ptr = bias.defined() && bias.numel() > 0 ? bias.contiguous().data_ptr<scalar_t>() : nullptr;
        qscan::causal_conv1d_step_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            x.data_ptr<scalar_t>(), state.data_ptr<scalar_t>(), weight.data_ptr<scalar_t>(),
            b_ptr, out.data_ptr<scalar_t>(), B, D, K_m1, add_residual);
    }));
    return out;
}

std::vector<torch::Tensor> launch_so4_zoh_prep_fwd(
    torch::Tensor proj,
    bool zoh,
    bool use_write_gate) {
    proj = proj.contiguous();
    const int64_t B = proj.size(0);
    const int64_t Tn = proj.size(1);
    const int64_t K = proj.size(2);
    const int64_t N = B * Tn * K;
    auto f32_opts = proj.options().dtype(at::kFloat);
    auto qL = torch::empty({B, Tn, K, 4}, f32_opts);
    auto qR = torch::empty({B, Tn, K, 4}, f32_opts);
    auto lam = torch::empty({B, Tn, K}, f32_opts);
    auto b_eff = torch::empty({B, Tn, K, 4}, f32_opts);

    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "so4_zoh_prep_fwd_cuda", ([&] {
        qscan::so4_zoh_prep_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            proj.data_ptr<scalar_t>(), qL.data_ptr<float>(), qR.data_ptr<float>(),
            lam.data_ptr<float>(), b_eff.data_ptr<float>(), N, zoh, use_write_gate);
    }));
    return {qL, qR, lam, b_eff};
}

torch::Tensor launch_gated_mul_fwd(torch::Tensor h, torch::Tensor proj) {
    h = h.contiguous();
    proj = proj.contiguous();
    const int64_t B = proj.size(0);
    const int64_t Tn = proj.size(1);
    const int64_t K = proj.size(2);
    const int64_t N = B * Tn * K;
    auto y = torch::empty({B, Tn, K, 4}, proj.options());
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "gated_mul_fwd_cuda", ([&] {
        qscan::gated_mul_fwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            h.data_ptr<float>(), proj.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), N);
    }));
    return y;
}

std::vector<torch::Tensor> launch_gated_mul_bwd(torch::Tensor dy, torch::Tensor h, torch::Tensor proj) {
    dy = dy.contiguous();
    h = h.contiguous();
    proj = proj.contiguous();
    const int64_t B = proj.size(0);
    const int64_t Tn = proj.size(1);
    const int64_t K = proj.size(2);
    const int64_t N = B * Tn * K;
    auto f32_opts = proj.options().dtype(at::kFloat);
    auto gh = torch::empty({B, Tn, K, 4}, f32_opts);
    auto dgate = torch::empty({B, Tn, K, 4}, f32_opts);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "gated_mul_bwd_cuda", ([&] {
        qscan::gated_mul_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dy.data_ptr<scalar_t>(), h.data_ptr<float>(), proj.data_ptr<scalar_t>(),
            gh.data_ptr<float>(), dgate.data_ptr<float>(), N);
    }));
    return {gh, dgate};
}

torch::Tensor launch_so4_zoh_prep_bwd(
    torch::Tensor dqL,
    torch::Tensor dqR,
    torch::Tensor dlam,
    torch::Tensor db_eff,
    torch::Tensor dgate,
    torch::Tensor proj,
    bool zoh,
    bool use_write_gate) {
    dqL = dqL.contiguous();
    dqR = dqR.contiguous();
    dlam = dlam.contiguous();
    db_eff = db_eff.contiguous();
    dgate = dgate.contiguous();
    proj = proj.contiguous();
    const int64_t B = proj.size(0);
    const int64_t Tn = proj.size(1);
    const int64_t K = proj.size(2);
    const int64_t N = B * Tn * K;
    auto dproj = torch::empty_like(proj);
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((N + threads - 1) / threads);
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, proj.scalar_type(), "so4_zoh_prep_bwd_cuda", ([&] {
        qscan::so4_zoh_prep_bwd_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
            dqL.data_ptr<float>(), dqR.data_ptr<float>(), dlam.data_ptr<float>(),
            db_eff.data_ptr<float>(), dgate.data_ptr<float>(),
            proj.data_ptr<scalar_t>(), dproj.data_ptr<scalar_t>(),
            N, zoh, use_write_gate);
    }));
    return dproj;
}
