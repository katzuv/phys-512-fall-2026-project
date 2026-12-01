"""Aerodynamics calculations for Northern Bald Ibis flocking using a continuous vortex sheet.

Coordinate axes: +x downstream, +y along right wing, +z upward.
"""

from functools import partial

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize

RHO = 1.225  # Standard sea-level air density (kg/m^3)
G = 9.81  # Gravitational acceleration (m/s^2)

# Northern Bald Ibis parameters
MASS = 1.3  # kg
SPAN = 1.2  # wingspan b (m)
AR = 7.2  # aspect ratio b^2 / S
SPEED = 14.0  # cruise speed V (m/s)
CORE_RADIUS = 0.05  # vortex core radius r_c (m)

WEIGHT = MASS * G
GAMMA_0 = 4 * WEIGHT / (np.pi * RHO * SPEED * SPAN)
SOLO_DRAG = (np.pi / 8) * RHO * GAMMA_0**2


def induced_velocity(
    x,
    y,
    z,
    bird_pos: tuple[float, float, float],
    rc: float = CORE_RADIUS,
    n_wing: int = 50,
):
    """Vertical induced velocity w(x, y, z) from a continuous trailing vortex sheet.

    w > 0 is upwash (tilts follower lift forward, reducing drag),
    w < 0 is downwash (tilts follower lift backward, adding drag).
    """
    xb, yb, zb = bird_pos
    x, y, z = np.broadcast_arrays(x, y, z)
    dx = x - xb
    dz = z - zb

    # Trapezoidal quadrature over phi in [0, pi], where s = (b/2) * cos(phi)
    phi = np.linspace(0, np.pi, n_wing + 1)
    y_wing = yb + 0.5 * SPAN * np.cos(phi)

    dy = y[..., None] - y_wing
    r2 = dy**2 + dz[..., None] ** 2 + rc**2

    # Exact closed-form 3D Biot-Savart integral along t in [0, inf)
    denom = np.sqrt(dx[..., None] ** 2 + r2)
    dx_term = np.divide(
        dx[..., None], denom, out=np.zeros_like(denom), where=denom > 0
    )
    line_int = (dy / r2) * (1 + dx_term)

    w = (GAMMA_0 / (4 * np.pi)) * trapezoid(
        line_int * np.cos(phi), x=phi, axis=-1
    )
    return float(w) if w.ndim == 0 else w


def calc_follower_drag(
    follower_pos: tuple[float, float, float],
    velocity_func,
    n_span: int = 50,
) -> float:
    """Integrate induced drag change Delta D from other wings across the span."""
    xf, yf, zf = follower_pos

    # Trapezoidal quadrature in theta in [0, pi], where s = (b/2) * cos(theta)
    theta = np.linspace(0, np.pi, n_span + 1)
    s = 0.5 * SPAN * np.cos(theta)

    w = velocity_func(np.full_like(theta, xf), yf + s, np.full_like(theta, zf))
    return -RHO * (0.5 * GAMMA_0 * SPAN) * float(trapezoid(w * np.sin(theta) ** 2, x=theta))


def flock_induced_velocity(
    x,
    y,
    z,
    positions,
    skip_index: int | None = None,
    n_wing: int = 50,
):
    """Superpose vertical induced velocity w(x, y, z) from all birds (except skip_index)."""
    positions = np.asarray(positions, dtype=float)
    x, y, z = np.broadcast_arrays(x, y, z)
    w_total = np.zeros_like(x, dtype=float)

    for j, pos in enumerate(positions):
        if j != skip_index:
            w_total += induced_velocity(x, y, z, tuple(pos), n_wing=n_wing)

    return float(w_total) if w_total.ndim == 0 else w_total


def flock_drag(
    positions,
    n_wing: int = 50,
    n_span: int = 50,
) -> dict:
    """Compute per-bird and collective induced drag for an N-bird 3D flock."""
    positions = np.asarray(positions, dtype=float)
    n_birds = len(positions)
    delta_drags = np.zeros(n_birds)

    for k in range(n_birds):
        w_others = partial(
            flock_induced_velocity, positions=positions, skip_index=k, n_wing=n_wing
        )
        delta_drags[k] = calc_follower_drag(
            tuple(positions[k]), w_others, n_span=n_span
        )

    total_drags = SOLO_DRAG + delta_drags
    solo_sum = n_birds * SOLO_DRAG
    total_sum = float(np.sum(total_drags))
    savings_pct = (1.0 - total_sum / solo_sum) * 100.0 if solo_sum > 0 else 0.0

    return {
        "solo_drags": np.full(n_birds, SOLO_DRAG),
        "delta_drags": delta_drags,
        "total_drags": total_drags,
        "solo_total_drag": solo_sum,
        "total_drag": total_sum,
        "savings_pct": savings_pct,
    }


def optimize_flock(
    n_birds: int = 5,
    d_safe: float = 0.5,
    n_wing: int = 50,
    n_span: int = 50,
) -> dict:
    """Optimise 3D flock positions to minimise total induced drag.

    The leader (bird 0) is pinned at the origin. Followers are free in
    (x, y, z), subject to minimum pairwise separation d_safe.
    """
    if n_birds < 2:
        raise ValueError("Need at least 2 birds to optimise.")

    # Initial guess: simple V-formation (+x is downstream behind leader)
    x0_full = np.zeros((n_birds, 3))
    for k in range(1, n_birds):
        side = 1 if k % 2 == 1 else -1
        row = (k + 1) // 2
        x0_full[k] = [row * SPAN, side * row * 0.9 * SPAN, 0.0]

    def _unpack(flat):
        pos = np.zeros((n_birds, 3))
        pos[1:] = flat.reshape(n_birds - 1, 3)
        return pos

    def objective(flat):
        return flock_drag(_unpack(flat), n_wing=n_wing, n_span=n_span)["total_drag"]

    pairs = [(i, j) for i in range(n_birds) for j in range(i + 1, n_birds)]

    def separation_constraint(flat):
        pos = _unpack(flat)
        return np.array([np.linalg.norm(pos[i] - pos[j]) - d_safe for i, j in pairs])

    result = minimize(
        objective,
        x0_full[1:].ravel(),
        method="SLSQP",
        constraints={"type": "ineq", "fun": separation_constraint},
        options={"ftol": 1e-8, "maxiter": 500, "disp": False},
    )

    opt_pos = _unpack(result.x)
    drag_result = flock_drag(opt_pos, n_wing=n_wing, n_span=n_span)
    min_sep = float(min(np.linalg.norm(opt_pos[i] - opt_pos[j]) for i, j in pairs))

    return {
        "positions": opt_pos,
        "total_drag": drag_result["total_drag"],
        "solo_total_drag": drag_result["solo_total_drag"],
        "savings_pct": drag_result["savings_pct"],
        "per_bird_savings_pct": -drag_result["delta_drags"] / SOLO_DRAG * 100.0,
        "delta_drags": drag_result["delta_drags"],
        "min_separation": min_sep,
        "constraint_active": min_sep <= d_safe + 1e-3,
        "nit": int(result.nit),
        "success": result.success,
        "message": result.message,
    }
