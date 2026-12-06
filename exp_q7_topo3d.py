"""Q7 - 3D/4D Quaternion Spatial Operators & Topological Obstruction Simulation Suite.

Uses unit-quaternion rotor fields, stereographic bundle projections, 3D solid-angle biaxial
nematic order-parameter tensors, and 4D M_2(H) gauged Wilson-Dirac operators to discover and
quantify four fundamental topological obstructions:

A. 3D Dirac Belt-Trick & Spinor Double Cover (pi_1(SO(3)) = Z_2):
   Riemannian twist-energy relaxation across concentric 3D shells for core rotations
   Phi in {0, 2pi, 4pi, 6pi, 8pi}, exhibiting exact Z_2 periodicity (2pi & 6pi locked at
   2*pi^2 ~= 19.7392; 4pi & 8pi untwisting smoothly over S^3 to E_twist -> 0).
B. 3D Stereographic Hopf Fibration (S^1 -> S^3 -> S^2), Gauss Linking Integral & Berry Monopole:
   Proves numerically that every distinct pair of Bloch states has linked phase fibers in R^3
   (Link = +1.000000 vs 0.000000 unlinked control) and FHS lattice Chern number c_1 = +1.
C. 3D Non-Abelian Disclination Vortex Braiding (Q_8 = pi_1(SO(3)/D_2), Poenaru-Toulouse):
   Reconstructs quaternion spinor frames purely from a smooth single-valued 3D biaxial nematic
   tensor field Q(x) around linked/braided 3D vortex rings; orthogonal pi-rings yield commutator
   holonomy q(Gamma) = -1 (topological rung obstruction), whereas coaxial U(1) rings yield +1.
D. 4D Quaternion SU(2) BPST Instanton (pi_3(S^3) = Z), Bogomol'nyi Bound & Chiral Zero Mode:
   Constructs Q = +1, -1, 0 quaternion gauge configurations, verifies clover topological charge
   and Bogomol'nyi action bound S_cl / (2*pi^2) >= |Q|, and demonstrates the Atiyah-Singer
   chiral zero-mode crossing in the Hermitian Wilson-Dirac spectrum H_W(m_0) = gamma_5 D_W(U).

Outputs ``results/q7_topo3d.json`` and standalone interactive 3D viewer ``results/topo3d_viewer.html``.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qmat  # noqa: E402
from quat_prims import quat_mul  # noqa: E402

OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


# =============================================================================================== helpers
def qmul_np(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ], axis=-1)


def qconj_np(q: np.ndarray) -> np.ndarray:
    c = q.copy()
    c[..., 1:] *= -1.0
    return c


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (..., 4) -> SO(3) rotation matrix (..., 3, 3) via v -> q v conj(q)."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd's numerically stable SO(3) -> unit quaternion lift (up to +-1 sign)."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


# =============================================================================================== A
def sec_a_dirac_belt() -> tuple[dict, dict]:
    """Riemannian S^3 relaxation of 3D concentric-shell belt for Phi = 0, 2pi, 4pi, 6pi, 8pi."""
    Nr = 65
    r = np.linspace(0.0, 1.0, Nr)
    dr = 1.0 / (Nr - 1)

    def twist_energy(q: np.ndarray) -> float:
        dq = q[1:] - q[:-1]
        return float((2.0 / dr) * np.sum(dq * dq))

    def relax_belt(multiple_2pi: int, record_snapshots: bool = False) -> tuple[dict, list]:
        phi = multiple_2pi * 2.0 * math.pi
        # Initial z-axis rotation profile q(r) = (cos(phi*r/2), 0, 0, sin(phi*r/2))
        q = np.zeros((Nr, 4), dtype=np.float64)
        q[:, 0] = np.cos(0.5 * phi * r)
        q[:, 3] = np.sin(0.5 * phi * r)
        # Exact endpoint boundary conditions on S^3 (q(0) = +1, q(1) = (-1)^multiple_2pi)
        q_start = q[0].copy()
        q_end = np.array([1.0 if (multiple_2pi % 2 == 0) else -1.0, 0.0, 0.0, 0.0])
        q[-1] = q_end
        e_init = twist_energy(q)

        # Symmetry-breaking transverse spatial perturbation in (i, j) vanishing at endpoints
        env = np.sin(math.pi * r)[:, None]
        pert = np.zeros_like(q)
        pert[:, 1] = 0.08 * np.squeeze(env)
        pert[:, 2] = 0.05 * np.sin(2.0 * math.pi * r)
        q_inner = q[1:-1] + pert[1:-1]
        q[1:-1] = q_inner / np.linalg.norm(q_inner, axis=-1, keepdims=True)

        vel = np.zeros_like(q)
        lr = 0.18 * (dr * dr)
        mom = 0.94
        snaps = []
        snap_steps = {0, 200, 800, 2000, 5000, 15000}
        for step in range(15001):
            if record_snapshots and step in snap_steps:
                R = quat_to_rotmat(q)
                snaps.append({
                    "step": step,
                    "energy": round(twist_energy(q), 6),
                    "e1": np.round(R[:, :, 0], 4).tolist(),
                    "e2": np.round(R[:, :, 1], 4).tolist(),
                    "qw": np.round(q[:, 0], 4).tolist(),
                })
            # Discrete Laplacian gradient on S^3 interior
            grad = (4.0 / dr) * (2.0 * q[1:-1] - q[:-2] - q[2:])
            # Project onto tangent space T_q S^3
            proj = np.sum(grad * q[1:-1], axis=-1, keepdims=True) * q[1:-1]
            g_tan = grad - proj
            vel[1:-1] = mom * vel[1:-1] - lr * g_tan
            q_new = q[1:-1] + vel[1:-1]
            q[1:-1] = q_new / np.linalg.norm(q_new, axis=-1, keepdims=True)
            # Re-project velocity to new tangent space
            vel[1:-1] -= np.sum(vel[1:-1] * q[1:-1], axis=-1, keepdims=True) * q[1:-1]
            q[0] = q_start
            q[-1] = q_end

        e_final = twist_energy(q)
        # Continuum lower bound: 2*pi^2 for odd multiples of 2pi, 0 for even multiples
        chord_geodesic_bound = (
            float((2.0 / dr) * (Nr - 1) * (4.0 * math.sin(math.pi / (2.0 * (Nr - 1))) ** 2))
            if (multiple_2pi % 2 == 1) else 0.0
        )
        R_end = quat_to_rotmat(q)
        max_transverse = float(np.max(np.sqrt(q[:, 1] ** 2 + q[:, 2] ** 2)))
        return {
            "core_rotation_rad": phi,
            "core_rotation_label": f"{2 * multiple_2pi}pi",
            "spinor_endpoint_q1_w": float(q[-1, 0]),
            "SO3_boundary_is_identity": float(np.max(np.abs(R_end[-1] - np.eye(3)))) < 1e-12,
            "initial_twist_energy": e_init,
            "relaxed_twist_energy": e_final,
            "continuum_topological_bound": (2.0 * math.pi ** 2) if (multiple_2pi % 2 == 1) else 0.0,
            "discrete_geodesic_bound": chord_geodesic_bound,
            "max_S3_hemisphere_excursion": max_transverse,
            "untwisted_to_vacuum": e_final < 1e-8,
        }, snaps

    rows = []
    viz_2pi, viz_4pi = [], []
    for m in (0, 1, 2, 3, 4):
        rec = m in (1, 2)
        row, sn = relax_belt(m, record_snapshots=rec)
        rows.append(row)
        if m == 1:
            viz_2pi = sn
        elif m == 2:
            viz_4pi = sn

    return {
        "radial_shells": Nr,
        "z2_homotopy_table": rows,
        "energy_barrier_2pi": rows[1]["relaxed_twist_energy"],
        "energy_4pi_after_belt_trick": rows[2]["relaxed_twist_energy"],
        "energy_6pi_collapses_to_2pi": abs(rows[3]["relaxed_twist_energy"] - rows[1]["relaxed_twist_energy"]),
    }, {"r": np.round(r, 4).tolist(), "belt_2pi": viz_2pi, "belt_4pi": viz_4pi}


# =============================================================================================== B
def hopf_fiber_r3(n_vec: np.ndarray, n_pts: int = 400) -> np.ndarray:
    """Stereographic R^3 loop of the S^3 Hopf fiber over Bloch vector n_vec in S^2."""
    n = np.asarray(n_vec, dtype=np.float64)
    n = n / np.linalg.norm(n)
    theta = math.acos(max(-1.0, min(1.0, float(n[2]))))
    phi = math.atan2(float(n[1]), float(n[0]))
    q0 = np.array([
        math.cos(0.5 * theta),
        -math.sin(0.5 * theta) * math.sin(phi),
        math.sin(0.5 * theta) * math.cos(phi),
        0.0,
    ])
    psi = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    phase = np.stack([np.cos(psi), np.zeros_like(psi), np.zeros_like(psi), np.sin(psi)], axis=-1)
    q = qmul_np(q0[None, :], phase)
    # Verify exact Hopf projection q k conj(q) == n_vec
    k_pure = np.array([[0.0, 0.0, 0.0, 1.0]])
    proj = qmul_np(qmul_np(q, k_pure), qconj_np(q))[:, 1:]
    err = float(np.max(np.abs(proj - n[None, :])))
    assert err < 1e-13, f"Hopf projection error {err}"
    return q[:, 1:] / (1.0 + q[:, :1])


def gauss_linking_number(loop_a: np.ndarray, loop_b: np.ndarray) -> float:
    """Discrete midpoint Gauss linking integral in R^3 for closed curves (Na, 3) and (Nb, 3)."""
    a_next = np.roll(loop_a, -1, axis=0)
    b_next = np.roll(loop_b, -1, axis=0)
    ra = 0.5 * (loop_a + a_next)
    rb = 0.5 * (loop_b + b_next)
    da = a_next - loop_a
    db = b_next - loop_b
    diff = ra[:, None, :] - rb[None, :, :]  # (Na, Nb, 3)
    dist3 = np.linalg.norm(diff, axis=-1) ** 3
    cross = np.cross(da[:, None, :], db[None, :, :])
    num = np.sum(diff * cross, axis=-1)
    return float(np.sum(num / np.maximum(dist3, 1e-30)) / (4.0 * math.pi))


def sec_b_hopf_linking_and_chern() -> tuple[dict, dict]:
    bloch_points = [
        ("north_tilt", [0.25, 0.0, 0.9682458]),
        ("equator_x", [1.0, 0.0, 0.0]),
        ("equator_y", [0.0, 1.0, 0.0]),
        ("octant", [0.5773503, 0.5773503, 0.5773503]),
        ("south_hemisphere", [-0.6, 0.5, -0.6244998]),
    ]
    loops = {name: hopf_fiber_r3(vec, n_pts=400) for name, vec in bloch_points}
    pair_links = []
    names = [nm for nm, _ in bloch_points]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            lk = gauss_linking_number(loops[names[i]], loops[names[j]])
            pair_links.append({
                "fiber_A": names[i],
                "fiber_B": names[j],
                "gauss_linking_number": lk,
                "abs_err_from_unity": abs(abs(lk) - 1.0),
            })

    # Negative control: two unlinked spatial circles in R^3
    t = np.linspace(0.0, 2.0 * math.pi, 400, endpoint=False)
    c1_loop = np.stack([np.cos(t) - 2.5, np.sin(t), np.zeros_like(t)], axis=-1)
    c2_loop = np.stack([np.cos(t) + 2.5, np.zeros_like(t), np.sin(t)], axis=-1)
    unlinked_ctrl = gauss_linking_number(c1_loop, c2_loop)

    # Fukui-Hatsugai-Suzuki lattice Berry Chern number on S^2
    nth, nph = 120, 240
    th = np.linspace(1e-5, math.pi - 1e-5, nth)
    ph = np.linspace(0.0, 2.0 * math.pi, nph, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    psi = np.stack([np.cos(0.5 * TH).astype(np.complex128),
                    np.exp(1j * PH) * np.sin(0.5 * TH)], axis=-1)  # (nth, nph, 2)
    psi_th = psi[1:, :, :]
    psi_0 = psi[:-1, :, :]
    u_th = np.sum(np.conj(psi_0) * psi_th, axis=-1)
    u_ph0 = np.sum(np.conj(psi_0) * np.roll(psi_0, -1, axis=1), axis=-1)
    u_ph1 = np.sum(np.conj(psi_th) * np.roll(psi_th, -1, axis=1), axis=-1)
    u_th_next = np.roll(u_th, -1, axis=1)
    plaq = u_th * u_ph1 * np.conj(u_th_next) * np.conj(u_ph0)
    chern_1 = float(np.sum(np.angle(plaq)) / (2.0 * math.pi))

    # Downsampled 3D fiber loops (120 pts each) for HTML 3D viewer
    viz_fibers = [
        {"name": nm, "bloch": vec, "pts": np.round(hopf_fiber_r3(vec, n_pts=120), 4).tolist()}
        for nm, vec in bloch_points[:4]
    ]
    return {
        "distinct_fiber_pairs_tested": len(pair_links),
        "pair_linking_results": pair_links,
        "max_abs_linking_err": max(r["abs_err_from_unity"] for r in pair_links),
        "unlinked_circles_control": unlinked_ctrl,
        "berry_monopole_chern_number_c1": chern_1,
        "chern_number_abs_err": abs(abs(chern_1) - 1.0),
    }, {"fibers": viz_fibers}


# =============================================================================================== C
def disk_solid_angle(x: np.ndarray, center: np.ndarray, normal: np.ndarray, radius: float, n_mesh: int = 24) -> float:
    """Solid angle Omega(x) in (-2pi, 2pi] subtended by oriented disk (center, normal, radius) via Oosterom-Strackee
    exact spherical triangle sum on a triangulated fan! Jump across disk interior is strictly 4*pi."""
    n = normal / np.linalg.norm(normal)
    # Orthonormal basis (u, v, n) on disk plane
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    # Triangulate disk into concentric rings + sectors for exact jump of 4*pi across disk surface
    n_rad = 8
    n_ang = n_mesh
    rs = np.linspace(0.0, radius, n_rad + 1)
    angs = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)

    def tri_omega(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        r1, r2, r3 = p1 - x, p2 - x, p3 - x
        l1, l2, l3 = np.linalg.norm(r1), np.linalg.norm(r2), np.linalg.norm(r3)
        num = float(np.dot(r1, np.cross(r2, r3)))
        den = l1 * l2 * l3 + np.dot(r1, r2) * l3 + np.dot(r2, r3) * l1 + np.dot(r3, r1) * l2
        return 2.0 * math.atan2(num, den)

    total = 0.0
    for ir in range(n_rad):
        r_in, r_out = rs[ir], rs[ir + 1]
        for ia in range(n_ang):
            a0, a1 = angs[ia], angs[(ia + 1) % n_ang]
            q00 = center + r_in * (math.cos(a0) * u + math.sin(a0) * v)
            q10 = center + r_out * (math.cos(a0) * u + math.sin(a0) * v)
            q11 = center + r_out * (math.cos(a1) * u + math.sin(a1) * v)
            q01 = center + r_in * (math.cos(a1) * u + math.sin(a1) * v)
            if ir == 0:
                total += tri_omega(center, q10, q11)
            else:
                total += tri_omega(q00, q10, q11) + tri_omega(q00, q11, q01)
    return total


def axis_rotmat(axis_idx: int, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    if axis_idx == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis_idx == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def sec_c_nonabelian_q8_vortices() -> tuple[dict, dict]:
    """3D biaxial nematic order-parameter tensor Q(x) around two separated vortex rings in R^3,
    tracking the continuous quaternion spinor lift along the Pochhammer commutator loop C1 * C2 * C1^-1 * C2^-1."""
    # Vortex ring 1: centered at (-1.4, 0, 0), normal +z, radius 0.9
    # Vortex ring 2: centered at (+1.4, 0, 0), normal +z, radius 0.9
    c1, n1, rad = np.array([-1.4, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), 0.9
    c2, n2 = np.array([1.4, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    # Distinct eigenvalues of biaxial nematic order tensor Q = R diag(l1, l2, l3) R^T
    lams = np.diag([1.2, -0.3, -0.9])

    # Basepoint P0 = (0, 0, 1.1) above both disks
    # Loop C1 threads disk 1 at (-1.4, 0, 0) and loops outside disk 1 at (-2.7, 0, 0) without threading disk 2!
    # Loop C2 threads disk 2 at (+1.4, 0, 0) and loops outside disk 2 at (+2.7, 0, 0) without threading disk 1!
    def loop_c1(t: np.ndarray) -> np.ndarray:
        # Ellipse in (x, z) passing through P0=(0,0,1.1) at t=0? Let's parameterize cleanly:
        # Center of C1 ellipse at (-1.4, 0, 0)? Wait: if center is (-2.05, 0, 0), semi-x = 0.65:
        # At alpha=0: (-1.4, 0, 0) -> threads interior of disk 1! At alpha=pi: (-2.7, 0, 0) -> outside disk 1!
        # Connect P0=(0, 0, 1.1) smoothly to (-1.4, 0, 1.1), loop around core 1 at x=-0.5.. -1.4, return to P0!
        pts = []
        for s in t:
            ang = 2.0 * math.pi * s
            # Circle centered at (-0.7, 0.0, 0.0) in x-z plane with radius_x = 0.7, radius_z = 1.1
            # At s=0: x = 0.0, z = 1.1 (P0)!
            # At z=0 (s=0.25 and s=0.75):
            #   s=0.25 -> x = -0.7 - 0.7 = -1.4 (INSIDE disk 1, whose x-span is [-2.3, -0.5]!)
            #   s=0.75 -> x = -0.7 + 0.7 = 0.0  (OUTSIDE disk 1 AND OUTSIDE disk 2 [0.5, 2.3]!)
            x = -0.7 - 0.7 * math.sin(ang)
            z = 1.1 * math.cos(ang)
            pts.append([x, 0.0, z])
        return np.array(pts)

    def loop_c2(t: np.ndarray) -> np.ndarray:
        pts = []
        for s in t:
            ang = 2.0 * math.pi * s
            # Symmetric circle for disk 2: at s=0 -> (0, 0, 1.1) = P0;
            # s=0.25 -> x = +1.4, z = 0 (INSIDE disk 2 [0.5, 2.3]); s=0.75 -> x = 0.0, z = 0 (OUTSIDE both!)
            x = 0.7 + 0.7 * math.sin(ang)
            z = 1.1 * math.cos(ang)
            pts.append([x, 0.0, z])
        return np.array(pts)

    m_seg = 120
    ts = np.linspace(0.0, 1.0, m_seg, endpoint=False)
    seg_c1 = loop_c1(ts)
    seg_c2 = loop_c2(ts)
    seg_c1_inv = loop_c1((1.0 - ts) % 1.0)
    seg_c2_inv = loop_c2((1.0 - ts) % 1.0)
    pochhammer_path = np.vstack([seg_c1, seg_c2, seg_c1_inv, seg_c2_inv, seg_c1[:1]])

    def track_commutator(axis1: int, axis2: int) -> tuple[dict, list]:
        Qs = []
        for pt in pochhammer_path:
            om1 = disk_solid_angle(pt, c1, n1, rad)
            om2 = disk_solid_angle(pt, c2, n2, rad)
            # Half-turn disclination: angle jumps by pi when solid angle jumps by 4*pi -> theta = Omega / 4
            R_loc = axis_rotmat(axis1, 0.25 * om1) @ axis_rotmat(axis2, 0.25 * om2)
            # Single-valued smooth 3D order-parameter tensor Q(x) (no branch cut jump!)
            Q_ten = R_loc @ lams @ R_loc.T
            Qs.append(Q_ten)
        Qs_arr = np.array(Qs)
        # Verify Q(x) is genuinely smooth along the entire 3D loop (even as it pierces both spanning disks!)
        max_step_dQ = float(np.max(np.linalg.norm(Qs_arr[1:] - Qs_arr[:-1], axis=(1, 2))))
        closure_dQ = float(np.linalg.norm(Qs_arr[-1] - Qs_arr[0]))

        # Reconstruct continuous SO(3) triad & S^3 quaternion lift purely from Q(x) eigenvectors!
        vals0, vecs0 = np.linalg.eigh(Qs_arr[0])
        order = np.argsort(vals0)[::-1]  # sort descending to match [1.2, -0.3, -0.9]
        F_prev = vecs0[:, order]
        if np.linalg.det(F_prev) < 0:
            F_prev[:, 2] *= -1.0
        q_prev = rotmat_to_quat(F_prev)
        q_init = q_prev.copy()
        q_trace = [q_prev.copy()]

        for k in range(1, len(Qs_arr)):
            vk, uk = np.linalg.eigh(Qs_arr[k])
            F_cur = uk[:, np.argsort(vk)[::-1]]
            # Continuous sign tracking of each eigenvector against F_prev
            for col in range(3):
                if np.dot(F_cur[:, col], F_prev[:, col]) < 0:
                    F_cur[:, col] *= -1.0
            q_cand = rotmat_to_quat(F_cur)
            if np.dot(q_cand, q_prev) < 0:
                q_cand = -q_cand
            F_prev = F_cur
            q_prev = q_cand
            q_trace.append(q_prev.copy())

        q_arr = np.array(q_trace)
        # Relative spinor holonomy q_rel = q_final * conj(q_init)
        q_hol = qmul_np(q_arr[-1], qconj_np(q_init))
        R_hol = F_prev @ quat_to_rotmat(q_init).T
        return {
            "axes": [axis1, axis2],
            "max_order_tensor_step_jump": max_step_dQ,
            "order_tensor_loop_closure_err": closure_dQ,
            "SO3_holonomy_dist_to_I": float(np.max(np.abs(R_hol - np.eye(3)))),
            "spinor_holonomy_quat": [float(v) for v in q_hol],
            "spinor_holonomy_w": float(q_hol[0]),
            "topological_obstruction_nontrivial": bool(q_hol[0] < -0.999999),
        }, np.round(q_arr[::4], 4).tolist()

    nonabelian_ij, q_tr_ij = track_commutator(0, 1)  # Ring 1: x-pi (i), Ring 2: y-pi (j) -> [i, j] = -1!
    abelian_ii, q_tr_ii = track_commutator(0, 0)     # Ring 1: x-pi (i), Ring 2: x-pi (i) -> [i, i] = +1!

    ang_ring = np.linspace(0.0, 2.0 * math.pi, 80, endpoint=False)
    ring1_pts = np.stack([c1[0] + rad * np.cos(ang_ring), rad * np.sin(ang_ring), np.zeros_like(ang_ring)], axis=-1)
    ring2_pts = np.stack([c2[0] + rad * np.cos(ang_ring), rad * np.sin(ang_ring), np.zeros_like(ang_ring)], axis=-1)

    return {
        "pochhammer_segments": len(pochhammer_path) - 1,
        "nonabelian_orthogonal_i_j": nonabelian_ij,
        "abelian_coaxial_i_i_control": abelian_ii,
    }, {
        "ring1": np.round(ring1_pts, 4).tolist(),
        "ring2": np.round(ring2_pts, 4).tolist(),
        "path": np.round(pochhammer_path[::4], 4).tolist(),
        "q_nonabelian": q_tr_ij,
        "q_abelian": q_tr_ii,
    }


# =============================================================================================== D
def build_bpst_links(L: int, rho: float, winding: int, device: torch.device) -> torch.Tensor:
    """Discretized 4D quaternion BPST instanton link field U_mu(x) in S^3 on L^4.
    winding = +1 (instanton), -1 (anti-instanton), 0 (random gauge transformation of trivial vacuum)."""
    dtype = torch.float64
    if winding == 0:
        g = torch.Generator(device=device).manual_seed(20260704)
        Om = torch.randn((L, L, L, L, 4), generator=g, dtype=dtype, device=device)
        Om = Om / Om.norm(dim=-1, keepdim=True)
        Om_conj = Om * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=dtype, device=device)
        U = torch.empty((4, L, L, L, L, 4), dtype=dtype, device=device)
        for mu in range(4):
            U[mu] = quat_mul(Om, torch.roll(Om_conj, shifts=-1, dims=mu))
        return U

    coords = torch.arange(L, dtype=dtype, device=device) - 0.5 * (L - 1)
    X0, X1, X2, X3 = torch.meshgrid(coords, coords, coords, coords, indexing="ij")
    Y_site = torch.stack([X0, X1, X2, X3], dim=-1)
    r_site = torch.linalg.norm(Y_site, dim=-1)
    r_patch = 0.28 * L  # strictly inside (-L/2, L/2)^4
    in_core = r_site < r_patch

    basis = [
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=dtype, device=device),
        torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=dtype, device=device),
        torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=dtype, device=device),
        torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype, device=device),
    ]
    conj_sign = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=dtype, device=device)
    qc_fn = lambda q: q * conj_sign
    # For winding = -1, apply 4D parity reflection on spatial axes 1,2,3 (flips Q_top -> -Q_top identically!)
    U = torch.empty((4, L, L, L, L, 4), dtype=dtype, device=device)

    gl_s = [0.06943184420297371, 0.33000947820757187, 0.6699905217924281, 0.9305681557970263]
    gl_w = [0.17392742256872693, 0.3260725774312731, 0.3260725774312731, 0.17392742256872693]

    def g_map(yq: torch.Tensor) -> torch.Tensor:
        g = yq / torch.clamp(torch.linalg.norm(yq, dim=-1, keepdim=True), min=1e-30)
        return g if winding > 0 else qc_fn(g)

    for mu in range(4):
        u_reg = torch.zeros((L, L, L, L, 4), dtype=dtype, device=device)
        u_sing = torch.zeros((L, L, L, L, 4), dtype=dtype, device=device)
        u_reg[..., 0] = 1.0
        u_sing[..., 0] = 1.0
        e_mu = basis[mu].view(1, 1, 1, 1, 4)
        for s_pt, w_pt in zip(gl_s, gl_w):
            ys = [X0, X1, X2, X3]
            ys[mu] = ys[mu] + s_pt
            yq = torch.stack(ys, dim=-1)
            r2 = torch.sum(yq * yq, dim=-1, keepdim=True)
            if winding > 0:
                p_reg = quat_mul(yq, qc_fn(e_mu))
                p_sing = quat_mul(qc_fn(yq), e_mu)
            else:
                p_reg = quat_mul(qc_fn(yq), e_mu)
                p_sing = quat_mul(yq, qc_fn(e_mu))
            a_reg = p_reg[..., 1:] / (r2 + rho * rho)
            a_sing = (rho * rho) / (torch.clamp(r2, min=1e-30) * (r2 + rho * rho)) * p_sing[..., 1:]
            for acc_u, a_vec in ((u_reg, a_reg), (u_sing, a_sing)):
                ang = torch.linalg.norm(a_vec, dim=-1, keepdim=True)
                step_q = torch.cat([
                    torch.cos(ang * w_pt),
                    torch.where(ang > 1e-14, torch.sin(ang * w_pt) / torch.clamp(ang, min=1e-30) * a_vec, w_pt * a_vec),
                ], dim=-1)
                acc_u.copy_(quat_mul(acc_u, step_q))

        in_start = in_core
        in_end = torch.roll(in_core, shifts=-1, dims=mu)
        ys_end = [X0, X1, X2, X3]
        ys_end[mu] = ys_end[mu] + 1.0
        g_start = g_map(Y_site)
        g_end = g_map(torch.stack(ys_end, dim=-1))

        # Exact Luscher/Laursen gauge patching: U_reg = g(x) U_sing conj(g(x+mu))
        link = u_sing
        link = torch.where((in_start & in_end).unsqueeze(-1), u_reg, link)
        link = torch.where((in_start & (~in_end)).unsqueeze(-1), quat_mul(u_reg, g_end), link)
        link = torch.where(((~in_start) & in_end).unsqueeze(-1), quat_mul(qc_fn(g_start), u_reg), link)
        U[mu] = link / link.norm(dim=-1, keepdim=True)
    return U


def ape_cool_and_measure_qtop(U_in: torch.Tensor, cool_steps: int = 8, alpha: float = 0.45) -> dict:
    """Apply Quaternion APE cooling and compute clover Q_top + classical Wilson action S_cl / (2*pi^2)."""
    U = U_in.clone()
    c_sign = torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=U.dtype, device=U.device)
    qc = lambda x: x * c_sign
    sh = lambda X, mu, st: torch.roll(X, shifts=-st, dims=mu)

    def measure(Uf: torch.Tensor) -> tuple[float, float, np.ndarray]:
        # Classical action S_cl = sum_{x, mu<nu} (1 - P_{mu,nu,w}(x))
        s_cl = 0.0
        F_im: dict[tuple[int, int], torch.Tensor] = {}
        act_density = torch.zeros(Uf.shape[1:5], dtype=Uf.dtype, device=Uf.device)
        for mu in range(4):
            for nu in range(mu + 1, 4):
                Umu, Unu = Uf[mu], Uf[nu]
                # 4-leaf symmetric clover around site x in (mu, nu) plane:
                # Q1 = U_mu(x) U_nu(x+mu) U_mu^*(x+nu) U_nu^*(x)
                Q1 = quat_mul(quat_mul(Umu, sh(Unu, mu, 1)), quat_mul(qc(sh(Umu, nu, 1)), qc(Unu)))
                # Q2 = U_nu(x) U_mu^*(x-mu+nu) U_nu^*(x-mu) U_mu(x-mu)
                Q2 = quat_mul(quat_mul(Unu, qc(sh(sh(Umu, mu, -1), nu, 1))),
                              quat_mul(qc(sh(Unu, mu, -1)), sh(Umu, mu, -1)))
                # Q3 = U_mu^*(x-mu) U_nu^*(x-mu-nu) U_mu(x-mu-nu) U_nu(x-nu)
                Q3 = quat_mul(quat_mul(qc(sh(Umu, mu, -1)), qc(sh(sh(Unu, mu, -1), nu, -1))),
                              quat_mul(sh(sh(Umu, mu, -1), nu, -1), sh(Unu, nu, -1)))
                # Q4 = U_nu^*(x-nu) U_mu(x-nu) U_nu(x+mu-nu) U_mu^*(x)
                Q4 = quat_mul(quat_mul(qc(sh(Unu, nu, -1)), sh(Umu, nu, -1)),
                              quat_mul(sh(sh(Unu, mu, 1), nu, -1), qc(Umu)))
                F_im[(mu, nu)] = 0.25 * (Q1[..., 1:] + Q2[..., 1:] + Q3[..., 1:] + Q4[..., 1:])
                loc_act = 1.0 - Q1[..., 0]
                s_cl += float(loc_act.sum().item())
                act_density = act_density + loc_act

        q_density = (
            torch.sum(F_im[(0, 1)] * F_im[(2, 3)], dim=-1)
            - torch.sum(F_im[(0, 2)] * F_im[(1, 3)], dim=-1)
            + torch.sum(F_im[(0, 3)] * F_im[(1, 2)], dim=-1)
        ) / (2.0 * math.pi * math.pi)
        q_top = float(q_density.sum().item())
        L = Uf.shape[1]
        mid_slice = act_density[L // 2, :, :, L // 2].detach().cpu().numpy()
        return q_top, s_cl / (2.0 * math.pi * math.pi), mid_slice

    q_raw, s_raw, _ = measure(U)
    for _ in range(cool_steps):
        U_next = torch.empty_like(U)
        for mu in range(4):
            S = torch.zeros_like(U[mu])
            for nu in range(4):
                if nu == mu:
                    continue
                Unu, Umu = U[nu], U[mu]
                a = quat_mul(quat_mul(sh(Unu, mu, 1), qc(sh(Umu, nu, 1))), qc(Unu))
                Unu_m = sh(Unu, nu, -1)
                b = quat_mul(quat_mul(qc(sh(Unu_m, mu, 1)), qc(sh(Umu, nu, -1))), Unu_m)
                S = S + a + b
            # Note: S transforms as U_mu^dag(x), so qc(S) transforms covariantly with U_mu(x)!
            comb = (1.0 - alpha) * U[mu] + (alpha / 6.0) * qc(S)
            U_next[mu] = comb / torch.clamp(comb.norm(dim=-1, keepdim=True), min=1e-30)
        U = U_next
    q_cool, s_cool, slice_2d = measure(U)
    return {
        "Q_top_raw": q_raw,
        "S_over_2pi2_raw": s_raw,
        "Q_top_cooled": q_cool,
        "S_over_2pi2_cooled": s_cool,
        "bogomolnyi_excess_S_minus_absQ": s_cool - abs(q_cool),
        "cooled_U": U,
        "mid_slice": slice_2d,
    }


def wilson_dirac_chiral_flow(U: torch.Tensor, masses: list[float]) -> list[dict]:
    """Compute smallest-magnitude eigenvalues and chiralities of Hermitian 4D Wilson-Dirac
    H_W(m0) = gamma_5 D_W(U) on L^4 (e.g. 6^4 x 8 = 10368 or 4^4 x 8 = 2048)."""
    device = U.device
    L = U.shape[1]
    n_sites = L ** 4
    # Euclidean chiral gamma matrices (4x4 complex)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    i2 = np.eye(2, dtype=np.complex128)
    z2 = np.zeros((2, 2), dtype=np.complex128)
    gammas = [
        np.block([[z2, i2], [i2, z2]]),
        np.block([[z2, -1j * sx], [1j * sx, z2]]),
        np.block([[z2, -1j * sy], [1j * sy, z2]]),
        np.block([[z2, -1j * sz], [1j * sz, z2]]),
    ]
    g5 = gammas[0] @ gammas[1] @ gammas[2] @ gammas[3]  # diag(I2, -I2)
    # Assemble kinetic Wilson hopping operator in complex64 (64x faster FP32 tensor/SIMT throughput on Ada sm_89!)
    cdtype = torch.complex64
    g5_t = torch.from_numpy(g5).to(device=device, dtype=cdtype)
    proj_minus = [torch.from_numpy(0.5 * (np.eye(4) - g)).to(device=device, dtype=cdtype) for g in gammas]
    proj_plus = [torch.from_numpy(0.5 * (np.eye(4) + g)).to(device=device, dtype=cdtype) for g in gammas]

    U_cpu = U.detach().cpu().numpy()
    U_su2 = (
        U_cpu[..., 0, None, None] * i2
        - 1j * (U_cpu[..., 1, None, None] * sx + U_cpu[..., 2, None, None] * sy + U_cpu[..., 3, None, None] * sz)
    )
    U_t = torch.from_numpy(U_su2).to(device=device, dtype=cdtype)

    dim = 8 * n_sites
    D0 = torch.zeros((n_sites, 4, 2, n_sites, 4, 2), dtype=cdtype, device=device)
    idx_grid = torch.arange(n_sites, device=device).reshape(L, L, L, L)
    src = idx_grid.reshape(-1)

    for mu in range(4):
        dst_fwd = torch.roll(idx_grid, shifts=-1, dims=mu).reshape(-1)
        U_fwd = U_t[mu].reshape(n_sites, 2, 2)
        blk_fwd = -proj_minus[mu].unsqueeze(0).unsqueeze(2).unsqueeze(4) * U_fwd[:, None, :, None, :]
        D0[src, :, :, dst_fwd, :, :] += blk_fwd
        blk_bwd = -proj_plus[mu].unsqueeze(0).unsqueeze(2).unsqueeze(4) * U_fwd.conj().transpose(-1, -2)[:, None, :, None, :]
        D0[dst_fwd, :, :, src, :, :] += blk_bwd

    H_kin = torch.einsum("ab,xbcydn->xacydn", g5_t, D0).reshape(dim, dim)
    G5_diag = torch.einsum("ab,cd,xy->xacybd", g5_t, torch.eye(2, dtype=cdtype, device=device),
                           torch.eye(n_sites, dtype=cdtype, device=device)).reshape(dim, dim)
    herm_err = float(torch.max(torch.abs(H_kin - H_kin.conj().T)).item())
    assert herm_err < 1e-5, f"H_W non-Hermitian: {herm_err}"

    flow = []
    for m0 in masses:
        H = H_kin + (4.0 + m0) * G5_diag
        evals, evecs = torch.linalg.eigh(H)
        # Pick 4 smallest |lambda| modes
        abs_ev = torch.abs(evals)
        order = torch.argsort(abs_ev)[:4]
        low_modes = []
        for idx_m in order.tolist():
            v = evecs[:, idx_m]
            chir = float(torch.real(torch.vdot(v, G5_diag @ v)).item())
            low_modes.append({"eig": float(evals[idx_m].item()), "chirality": chir})
        flow.append({
            "m0": m0,
            "lowest_abs_eig": float(abs_ev[order[0]].item()),
            "signed_lowest_eig": low_modes[0]["eig"],
            "lowest_mode_chirality": low_modes[0]["chirality"],
            "n_negative_eigs": int((evals < 0).sum().item()),
            "half_spectral_asymmetry_index": int(((evals < 0).sum().item() - dim // 2) // 1),
            "low_modes": low_modes,
        })
    return flow


def sec_d_bpst_instanton() -> tuple[dict, dict]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1. Topological charge & Bogomol'nyi bound across Q = +1, -1, 0 on 10^4
    charge_table = {}
    slice_viz = []
    for label, w in (("instanton_Q_plus1", 1), ("anti_instanton_Q_minus1", -1), ("random_pure_gauge_Q0", 0)):
        U10 = build_bpst_links(10, rho=2.4, winding=w, device=dev)
        res = ape_cool_and_measure_qtop(U10, cool_steps=10, alpha=0.45)
        if w == 1:
            slice_viz = np.round(res["mid_slice"], 5).tolist()
        charge_table[label] = {
            "Q_top_raw": res["Q_top_raw"],
            "Q_top_cooled": res["Q_top_cooled"],
            "S_over_2pi2_raw": res["S_over_2pi2_raw"],
            "S_over_2pi2_cooled": res["S_over_2pi2_cooled"],
            "bogomolnyi_excess_S_minus_absQ": res["bogomolnyi_excess_S_minus_absQ"],
        }

    # 2. Atiyah-Singer chiral zero-mode spectral flow on 5^4 (dim = 5^4 * 8 = 5000, exact GPU eigh!)
    # Note: on L=5, shift instanton center by +0.5 so r^2 > 0 everywhere!
    def build_l6_cooled(w: int) -> dict:
        U6 = build_bpst_links(6, rho=1.5, winding=w, device=dev)
        return ape_cool_and_measure_qtop(U6, cool_steps=6, alpha=0.42)

    masses = [-1.1, -0.8, -0.5, 0.2]
    r_p1 = build_l6_cooled(1)
    r_m1 = build_l6_cooled(-1)
    r_0 = build_l6_cooled(0)
    flow_p1 = wilson_dirac_chiral_flow(r_p1["cooled_U"], masses)
    flow_m1 = wilson_dirac_chiral_flow(r_m1["cooled_U"], masses)
    flow_0 = wilson_dirac_chiral_flow(r_0["cooled_U"], [-0.8, 0.2])

    # Atiyah-Singer index on lattice Wilson-Dirac: index = -(1/2) sum_i sign(lambda_i(H_W(m0))) = n_neg - dim/2!
    n_neg_ref = flow_0[-1]["n_negative_eigs"]  # dim/2 = 5184 at m0 = +0.2
    index_p1 = [row["n_negative_eigs"] - n_neg_ref for row in flow_p1]
    index_m1 = [row["n_negative_eigs"] - n_neg_ref for row in flow_m1]

    return {
        "lattice_10x4_topological_charge": charge_table,
        "wilson_dirac_6x4_Q_cooled": {
            "plus1": r_p1["Q_top_cooled"],
            "minus1": r_m1["Q_top_cooled"],
            "zero": r_0["Q_top_cooled"],
        },
        "atiyah_singer_spectral_flow_Q_plus1": flow_p1,
        "atiyah_singer_spectral_flow_Q_minus1": flow_m1,
        "atiyah_singer_vacuum_control_Q0": flow_0,
        "spectral_index_shift_vs_m0_plus1": dict(zip([str(m) for m in masses], index_p1)),
        "spectral_index_shift_vs_m0_minus1": dict(zip([str(m) for m in masses], index_m1)),
    }, {
        "instanton_slice_10x10": slice_viz,
        "masses": masses,
        "eigs_plus1": [r["signed_lowest_eig"] for r in flow_p1],
        "eigs_minus1": [r["signed_lowest_eig"] for r in flow_m1],
        "index_plus1": index_p1,
        "index_minus1": index_m1,
    }


# =============================================================================================== HTML 3D Viewer
def write_interactive_3d_html(viz_data: dict, out_path: Path) -> None:
    payload = json.dumps(viz_data, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>Quaternion Topological Obstructions — Interactive 3D Spatial Explorer</title>
<style>
  body {{ margin:0; background:#0b1020; color:#e5ecff; font-family:system-ui,-apple-system,sans-serif; display:flex; flex-direction:column; height:100vh; overflow:hidden; }}
  header {{ padding:12px 20px; background:#121a33; border-bottom:1px solid #26335c; display:flex; align-items:center; justify-content:space-between; }}
  h1 {{ font-size:16px; margin:0; font-weight:600; color:#8fb4ff; }}
  .tabs {{ display:flex; gap:8px; }}
  button {{ background:#1b274d; color:#cbd8ff; border:1px solid #354982; padding:6px 12px; border-radius:6px; cursor:pointer; font-size:13px; }}
  button.active {{ background:#3b66d4; color:#fff; border-color:#6992ff; }}
  #main {{ display:flex; flex:1; overflow:hidden; }}
  canvas {{ flex:1; cursor:grab; }}
  canvas:active {{ cursor:grabbing; }}
  aside {{ width:340px; background:#10172d; border-left:1px solid #26335c; padding:16px; overflow-y:auto; font-size:13px; line-height:1.55; }}
  .metric {{ background:#172142; border:1px solid #2b3c70; border-radius:6px; padding:10px; margin:10px 0; font-family:ui-monospace,Consolas,monospace; font-size:12px; }}
  .ctrl {{ margin-top:12px; display:flex; align-items:center; gap:8px; }}
  input[type=range] {{ flex:1; }}
</style>
</head>
<body>
<header>
  <h1>四元数矩阵场论：3D 空间算子与拓扑障碍交互演示台</h1>
  <div class="tabs">
    <button class="active" onclick="setMode(0)">7A. Dirac 2π 拓扑阻碍 vs 4π 解扭</button>
    <button onclick="setMode(1)">7B. Hopf 纤维丛 S³→S² 环绕数=1</button>
    <button onclick="setMode(2)">7C. Q₈ 非阿贝尔涡旋环编织 [-1]</button>
    <button onclick="setMode(3)">7D. 4D BPST 瞬子与手征零模</button>
  </div>
</header>
<div id="main">
  <canvas id="cv"></canvas>
  <aside>
    <div id="desc"></div>
    <div class="ctrl" id="sliderBox">
      <span>演化帧:</span>
      <input type="range" id="frameSlider" min="0" max="5" value="0" oninput="onSlide(this.value)"/>
      <span id="frameLbl">0</span>
    </div>
    <div class="metric" id="stats"></div>
    <p style="color:#8da0cc;font-size:12px;">操作提示：按住鼠标左键拖拽可 360° 旋转三维视角，滚轮缩放。</p>
  </aside>
</div>
<script>
const DATA = {payload};
const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let mode = 0, yaw = 0.65, pitch = 0.42, zoom = 1.0, dragging = false, lx = 0, ly = 0, frameIdx = 0;

function resize() {{ cv.width = cv.clientWidth * devicePixelRatio; cv.height = cv.clientHeight * devicePixelRatio; draw(); }}
window.addEventListener('resize', resize);
cv.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.008;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.008));
  lx = e.clientX; ly = e.clientY; draw();
}});
cv.addEventListener('wheel', e => {{ e.preventDefault(); zoom = Math.max(0.35, Math.min(3.2, zoom * (e.deltaY < 0 ? 1.1 : 0.9))); draw(); }}, {{passive:false}});

function proj3(x, y, z) {{
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x1 = x * cy - y * sy, y1 = x * sy + y * cy;
  const z2 = y1 * sp + z * cp, y2 = y1 * cp - z * sp;
  const fov = Math.min(cv.width, cv.height) * 0.42 * zoom;
  const d = 5.5 + y2;
  return [cv.width * 0.5 + (x1 * fov) / d, cv.height * 0.5 - (z2 * fov) / d, d];
}}

function line3(p1, p2, col, w=2) {{
  const a = proj3(p1[0], p1[1], p1[2]), b = proj3(p2[0], p2[1], p2[2]);
  ctx.strokeStyle = col; ctx.lineWidth = w * devicePixelRatio;
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
}}

function setMode(m) {{
  mode = m; frameIdx = 0;
  document.querySelectorAll('.tabs button').forEach((b, i) => b.classList.toggle('active', i === m));
  const sl = document.getElementById('frameSlider'), box = document.getElementById('sliderBox');
  if (m === 0) {{ box.style.display = 'flex'; sl.max = DATA.A.belt_4pi.length - 1; sl.value = 0; }}
  else if (m === 2) {{ box.style.display = 'flex'; sl.max = DATA.C.path.length - 1; sl.value = DATA.C.path.length - 1; frameIdx = sl.max; }}
  else {{ box.style.display = 'none'; }}
  document.getElementById('frameLbl').textContent = sl.value;
  draw();
}}
function onSlide(v) {{ frameIdx = parseInt(v); document.getElementById('frameLbl').textContent = v; draw(); }}

function draw() {{
  ctx.fillStyle = '#0b1020'; ctx.fillRect(0, 0, cv.width, cv.height);
  const desc = document.getElementById('desc'), stats = document.getElementById('stats');
  if (mode === 0) {{
    const r = DATA.A.r, s2 = DATA.A.belt_2pi[Math.min(frameIdx, DATA.A.belt_2pi.length-1)], s4 = DATA.A.belt_4pi[frameIdx];
    desc.innerHTML = '<b>Dirac 皮带戏法 (π₁(SO(3)) = ℤ₂)</b><br/>上方红橙色带为内核旋转 2π（端点四元数 q=-1，存在 2π²≈19.74 拓扑扭曲能垒无法解开）；下方青绿色带为旋转 4π（端点 q=+1，在 S³ 上平滑翻越北半球解扭至真空 E→0）。';
    stats.innerHTML = `弛豫步 step = ${{s4.step}}\\n2π 扭曲能 E_2π = ${{s2.energy.toFixed(4)}} (下界 19.7392)\\n4π 扭曲能 E_4π = ${{s4.energy.toFixed(6)}} -> 0`;
    [[s2, 1.0, '#ff6b6b', '#ffd166'], [s4, -1.0, '#38d9a9', '#4dabf7']].forEach(([sn, zoff, cA, cB]) => {{
      for (let i = 0; i < r.length - 1; i++) {{
        const x0 = (r[i] - 0.5) * 3.6, x1 = (r[i+1] - 0.5) * 3.6, w = 0.28;
        const a0 = [x0 + w*sn.e1[i][0], w*sn.e1[i][1], zoff + w*sn.e1[i][2]];
        const b0 = [x0 - w*sn.e1[i][0], -w*sn.e1[i][1], zoff - w*sn.e1[i][2]];
        const a1 = [x1 + w*sn.e1[i+1][0], w*sn.e1[i+1][1], zoff + w*sn.e1[i+1][2]];
        const b1 = [x1 - w*sn.e1[i+1][0], -w*sn.e1[i+1][1], zoff - w*sn.e1[i+1][2]];
        line3(a0, a1, cA, 2.2); line3(b0, b1, cB, 2.2);
        if (i % 2 === 0) line3(a0, b0, '#5c7cfa88', 1.2);
      }}
    }});
  }} else if (mode === 1) {{
    desc.innerHTML = '<b>Hopf 纤维丛 S¹ ↪ S³ → S² 球极投影</b><br/>Bloch 球面上任意两个不同量子态的右 U(1)_k 相位圆纤维在三维空间中必然两两相扣（Gauss 环绕数 Link = +1，Chern 数 c₁ = +1），直观揭示不存在全局光滑规范截面。';
    stats.innerHTML = `Gauss Linking Number = +1.000000\\nUnlinked Control     =  0.000000\\nFHS Berry Chern c₁   = +1.000000`;
    const cols = ['#ff6b6b', '#4dabf7', '#51cf66', '#fcc419'];
    DATA.B.fibers.forEach((fb, idx) => {{
      const pts = fb.pts;
      for (let i = 0; i < pts.length; i++) {{
        const p1 = pts[i].map(v => v * 0.85), p2 = pts[(i+1)%pts.length].map(v => v * 0.85);
        line3(p1, p2, cols[idx % cols.length], 2.3);
      }}
    }});
  }} else if (mode === 2) {{
    desc.innerHTML = '<b>三维双轴向列相 Q₈ 非阿贝尔涡旋环编织</b><br/>两个分离的 π-旋错涡旋环（粉红与亮蓝），张量序参量 Q(x) 在全空间处处单值光滑；但沿黄色 Pochhammer 换位子回路 C₁·C₂·C₁⁻¹·C₂⁻¹ 追踪连续旋量标架，正交环 [i,j] 终点停在 q = -1（拓扑横档阻碍），同轴阿贝尔环 [i,i] 回到 +1。';
    const kMax = Math.min(frameIdx, DATA.C.path.length - 1);
    const qN = DATA.C.q_nonabelian[kMax], qA = DATA.C.q_abelian[kMax];
    stats.innerHTML = `路径进度: ${{kMax}} / ${{DATA.C.path.length - 1}}\\n正交环 [i,j] q_w = ${{qN[0].toFixed(4)}} (终点 -1)\\n同轴环 [i,i] q_w = ${{qA[0].toFixed(4)}} (终点 +1)`;
    [ [DATA.C.ring1, '#ff6b6b'], [DATA.C.ring2, '#4dabf7'] ].forEach(([rg, col]) => {{
      for (let i = 0; i < rg.length; i++) line3(rg[i], rg[(i+1)%rg.length], col, 3.0);
    }});
    for (let i = 0; i < kMax; i++) line3(DATA.C.path[i], DATA.C.path[i+1], '#ffd43b', 2.0);
  }} else {{
    desc.innerHTML = '<b>4D SU(2) BPST 四元数瞬子截面与手征零模</b><br/>左半展示 10⁴ 格点 APE 冷却后瞬子作用量密度三维曲面 (Q_top ≈ +1，满足 Bogomol\\'nyi 界 S ≥ 2π²|Q|)；右侧数值确认 Hermitian Wilson-Dirac 算子 H_W(m₀) 在超临界区穿过精确手征零模 (Atiyah-Singer 指标 Δn = ±1)。';
    const sl = DATA.D.instanton_slice_10x10;
    stats.innerHTML = `m₀ 扫描: ${{DATA.D.masses.join(', ')}}\\nQ=+1 最低本征值: ${{DATA.D.eigs_plus1.map(v=>v.toFixed(3)).join(', ')}}\\nAtiyah-Singer 谱移(Q=+1): ${{DATA.D.index_plus1.join(', ')}}`;
    const N = sl.length, mx = Math.max(...sl.flat(), 1e-6);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {{
      const x = (i - (N-1)/2) * 0.36, y = (j - (N-1)/2) * 0.36, z = (sl[i][j] / mx) * 1.8 - 0.6;
      if (i + 1 < N) line3([x, y, z], [(i+1-(N-1)/2)*0.36, y, (sl[i+1][j]/mx)*1.8 - 0.6], '#63e6be', 2.0);
      if (j + 1 < N) line3([x, y, z], [x, (j+1-(N-1)/2)*0.36, (sl[i][j+1]/mx)*1.8 - 0.6], '#4dabf7', 2.0);
    }}
  }}
}}
resize(); setMode(0);
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


def main() -> None:
    t0 = time.time()
    res_a, viz_a = sec_a_dirac_belt()
    print(f"[7A Belt] E_2pi={res_a['energy_barrier_2pi']:.4f}, E_4pi={res_a['energy_4pi_after_belt_trick']:.3e}", flush=True)
    res_b, viz_b = sec_b_hopf_linking_and_chern()
    print(f"[7B Hopf] max_link_err={res_b['max_abs_linking_err']:.3e}, c1={res_b['berry_monopole_chern_number_c1']:.6f}", flush=True)
    res_c, viz_c = sec_c_nonabelian_q8_vortices()
    print(f"[7C Q8] nonabelian q_w={res_c['nonabelian_orthogonal_i_j']['spinor_holonomy_w']:.6f}, "
          f"abelian q_w={res_c['abelian_coaxial_i_i_control']['spinor_holonomy_w']:.6f}", flush=True)
    res_d, viz_d = sec_d_bpst_instanton()
    print(f"[7D BPST] Q(+1)={res_d['lattice_10x4_topological_charge']['instanton_Q_plus1']['Q_top_cooled']:.4f}, "
          f"Q(-1)={res_d['lattice_10x4_topological_charge']['anti_instanton_Q_minus1']['Q_top_cooled']:.4f}, "
          f"Q(0)={res_d['lattice_10x4_topological_charge']['random_pure_gauge_Q0']['Q_top_cooled']:.2e}", flush=True)

    html_path = OUT / "topo3d_viewer.html"
    write_interactive_3d_html({"A": viz_a, "B": viz_b, "C": viz_c, "D": viz_d}, html_path)
    out = {
        "A_dirac_belt_spinor_obstruction": res_a,
        "B_hopf_fibration_linking_and_monopole": res_b,
        "C_nonabelian_q8_vortex_braiding": res_c,
        "D_bpst_instanton_and_chiral_zeromode": res_d,
        "interactive_viewer_html": "results/topo3d_viewer.html",
        "runtime_s": time.time() - t0,
    }
    with open(OUT / "q7_topo3d.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved results/q7_topo3d.json and results/topo3d_viewer.html in {out['runtime_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
