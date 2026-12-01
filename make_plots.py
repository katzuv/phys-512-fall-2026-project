"""Generate report figures for Northern Bald Ibis flocking."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
from aerodynamics import (
    SOLO_DRAG,
    SPAN,
    calc_follower_drag,
    flock_induced_velocity,
    induced_velocity,
    optimize_flock,
)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
        "legend.facecolor": "#ffffff",
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
    }
)


def _plot_upwash_field(fig, ax, x_norm, y_norm, w, vmax):
    """Plot a symmetric RdBu upwash/downwash colormesh with a shared colorbar."""
    im = ax.pcolormesh(
        x_norm,
        y_norm,
        w,
        cmap="RdBu",
        vmin=-vmax,
        vmax=vmax,
        shading="gouraud",
        rasterized=True,
    )
    fig.colorbar(
        im,
        ax=ax,
        extend="both",
        label="Upwash $w$ [m/s] (blue = upwash, red = downwash)",
    )


def _save_fig(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def make_figures(out_dir="project/report/figures"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b = SPAN

    # 1. Cross-flow upwash heatmap 10 m downstream
    y = np.linspace(-2 * b, 2 * b, 400)
    z = np.linspace(-b, b, 300)
    yy, zz = np.meshgrid(y, z)
    w = induced_velocity(10.0, yy, zz, (0, 0, 0), n_wing=120)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=400)
    _plot_upwash_field(fig, ax, yy / b, zz / b, w, vmax=1.0)
    ax.plot([-0.5, 0.5], [0, 0], "k-", lw=3, label="Leader Wing")
    ax.set(
        xlabel="Lateral offset $y / b$",
        ylabel="Vertical offset $z / b$",
        title=r"Cross-Flow Velocity Field $10\,\mathrm{m}$ Downstream",
    )
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.25)
    _save_fig(fig, out / "upwash_map.svg")

    # 2. Follower drag savings vs lateral offset at x = 10 m
    y_offsets = np.linspace(-2 * b, 2 * b, 300)
    savings = [
        -calc_follower_drag(
            (10.0, dy, 0.0),
            lambda x, y_val, z_val: induced_velocity(x, y_val, z_val, (0, 0, 0), n_wing=80),
        )
        / SOLO_DRAG
        * 100
        for dy in y_offsets
    ]

    fig, ax = plt.subplots(figsize=(7, 4), dpi=400)
    ax.plot(y_offsets / b, savings, color="#16a34a", lw=2)
    ax.axhline(0, color="gray", linestyle="--")
    ax.axvline(
        -1.0, color="red", linestyle=":", label=r"Wingtips Aligned ($y/b = \pm 1$)"
    )
    ax.axvline(1.0, color="red", linestyle=":")
    ax.set(
        xlabel="Follower Position ($y / b$)",
        ylabel="Drag Savings [%]",
        title=r"Follower Drag Savings $10\,\mathrm{m}$ Downstream",
    )
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.3)
    _save_fig(fig, out / "drag_savings.svg")

    # 3. Top-down (x, y) wake superposition for SLSQP-optimised 5-bird formation
    opt = optimize_flock(n_birds=5, d_safe=0.5)
    pos = opt["positions"]
    savings_pct = opt["savings_pct"]

    xg = np.linspace(-1.0 * b, 5.0 * b, 320)
    yg = np.linspace(-2.8 * b, 2.8 * b, 280)
    xx, yy_top = np.meshgrid(xg, yg)
    w_flock = flock_induced_velocity(xx, yy_top, 0.0, pos, n_wing=60)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=400)
    _plot_upwash_field(fig, ax, xx / b, yy_top / b, w_flock, vmax=1.5)
    for k, (xb, yb, _) in enumerate(pos):
        ax.plot(
            [xb / b, xb / b],
            [(yb - 0.5 * b) / b, (yb + 0.5 * b) / b],
            "k-",
            lw=3.0,
            label="Bird Wings" if k == 0 else None,
        )
    ax.set(
        xlabel="Downstream Offset $x / b$",
        ylabel="Spanwise Offset $y / b$",
        title=f"SLSQP-Optimised 5-Bird V-Formation Wake ($z = 0$, Drag Saving: {savings_pct:.2f}%)",
    )
    ax.legend(loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.25)
    _save_fig(fig, out / "v_formation_wake.svg")

    best = int(np.argmax(savings))
    print(
        f"Saved 3 figures to {out} (peak: {savings[best]:.2f}% at Y/b={y_offsets[best] / b:.3f}; "
        f"SLSQP V-wake: {savings_pct:.2f}%)"
    )


if __name__ == "__main__":
    make_figures()
