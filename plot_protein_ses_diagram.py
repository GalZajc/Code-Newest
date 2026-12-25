"""Generate Figure 1: Pedagogical 2D geometric diagrams of SES construction and volume compensation."""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from scipy.spatial import cKDTree

# =============================================================================
# Centralized plot style constants
# =============================================================================
BASE_LW = 1.0          #LINETHICKNESS
BASE_MS = 3.2          #DOT SIZE

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.0,
    "axes.titlesize": 9.8,
    "axes.labelsize": 9.0,
    "legend.fontsize": 7.6,
    "mathtext.fontset": "cm",
})

PROJECT_ROOT = Path(__file__).resolve().parent
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def compute_2d_ses_contour(centers: np.ndarray, radii: np.ndarray, rp: float, xlim, ylim, res: int = 420):
    """Exact 2D continuous SAS & SES signed distance fields for pedagogical cross-section."""
    from scipy import ndimage

    xs = np.linspace(xlim[0], xlim[1], res)
    ys = np.linspace(ylim[0], ylim[1], res)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]

    # Exact vdW SDF and SAS SDF
    phi_vdw = np.full_like(X, 1e6)
    phi_sas = np.full_like(X, 1e6)
    for (cx, cy), r in zip(centers, radii):
        d = np.hypot(X - cx, Y - cy)
        phi_vdw = np.minimum(phi_vdw, d - r)
        phi_sas = np.minimum(phi_sas, d - (r + rp))

    # Exterior flood fill of accessible probe centers (phi_sas > 0)
    free = phi_sas > 0.0
    seeds = np.zeros_like(free)
    seeds[0, :] = free[0, :]
    seeds[-1, :] = free[-1, :]
    seeds[:, 0] |= free[:, 0]
    seeds[:, -1] |= free[:, -1]
    accessible = ndimage.binary_propagation(seeds, structure=ndimage.generate_binary_structure(2, 1), mask=free)
    trapped = free & ~accessible

    # Extract dense exterior SAS boundary points via contour of masked phi_sas
    phi_sas_ext = np.where(trapped, -np.abs(phi_sas) - 1e-3, phi_sas)
    # Sample boundary pixels and refine to zero crossing along gradient
    fig_tmp, ax_tmp = plt.subplots()
    cs = ax_tmp.contour(X, Y, phi_sas_ext, levels=[0.0])
    sas_pts = np.vstack([seg for seg in cs.allsegs[0] if len(seg) > 2])
    plt.close(fig_tmp)

    tree = cKDTree(sas_pts)
    pts_all = np.column_stack((X.ravel(), Y.ravel()))
    d_sas, _ = tree.query(pts_all)
    d_sas = d_sas.reshape(X.shape)
    # phi_ses > 0 inside protein, < 0 in water
    phi_ses = np.where(accessible, -d_sas - rp, d_sas - rp)
    return X, Y, phi_vdw, phi_sas_ext, phi_ses, trapped, sas_pts


def main() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35))

    # =========================================================================
    # Panel (a): 2D Molecular Surface Construction (vdW vs SAS vs SES + probe)
    # =========================================================================
    # 6 atoms arranged in a ring with a small internal trapped cavity + one exterior cleft
    atoms_xy = np.array([
        [-2.2,  1.2],
        [ 0.6,  2.1],
        [ 2.9,  0.5],
        [ 2.1, -1.9],
        [-0.8, -2.0],
        [-2.7, -1.0],
    ])
    atoms_r = np.array([1.75, 1.85, 1.70, 1.80, 1.75, 1.65])
    rp = 1.40

    X, Y, phi_vdw, phi_sas, phi_ses, trapped, sas_pts = compute_2d_ses_contour(
        atoms_xy, atoms_r, rp, xlim=(-6.2, 6.5), ylim=(-5.2, 5.4), res=380
    )

    # Shaded SES interior (dielectric epsilon_in)
    ax1.contourf(X, Y, phi_ses, levels=[0.0, 100.0], colors=["#dcebf7"], alpha=0.85, zorder=1)
    # Highlight trapped internal cavity (unreachable by water probe)
    ax1.contourf(X, Y, (phi_vdw > 0.0) & (phi_ses > 0.0), levels=[0.5, 1.5], colors=["#f9e2b3"], alpha=0.85, zorder=2)

    # Draw atom circles (vdW)
    for idx, ((cx, cy), r) in enumerate(zip(atoms_xy, atoms_r)):
        circ = patches.Circle((cx, cy), r, facecolor="#b8d4ea", edgecolor="#557799",
                              linewidth=BASE_LW * 0.75, linestyle=":", alpha=0.85, zorder=3)
        ax1.add_patch(circ)
        # Put representative partial charges inside 4 atoms
        if idx in (0, 2, 3, 5):
            col_q = "#d62728" if idx in (0, 3) else "#1f77b4"
            sym = r"$-$" if idx in (0, 3) else r"$+$"
            ax1.plot(cx, cy, "o", color=col_q, ms=BASE_MS * 1.5, zorder=6)
            ax1.text(cx + 0.28, cy + 0.12, sym, color=col_q, fontsize=8.5, fontweight="bold", zorder=7)

    # SAS (dashed green) and SES / Connolly (solid dark blue)
    ax1.contour(X, Y, phi_sas, levels=[0.0], colors=["#2ca02c"], linewidths=BASE_LW * 1.15, linestyles="--", zorder=5)
    ax1.contour(X, Y, phi_ses, levels=[0.0], colors=["#0b4f8c"], linewidths=BASE_LW * 2.0, zorder=6)

    # Draw rolling water probe sitting nicely in top-right re-entrant cleft between atoms 1 & 2
    # Exact center tangent to atom 1 (R1+rp) and atom 2 (R2+rp)
    c1, r1 = atoms_xy[1], atoms_r[1] + rp
    c2, r2 = atoms_xy[2], atoms_r[2] + rp
    d12 = np.linalg.norm(c2 - c1)
    a_p = (r1**2 - r2**2 + d12**2) / (2.0 * d12)
    h_p = math.sqrt(max(r1**2 - a_p**2, 0.0))
    u12 = (c2 - c1) / d12
    perp = np.array([-u12[1], u12[0]])  # outward normal
    probe_c = c1 + a_p * u12 + h_p * perp

    probe_circle = patches.Circle(probe_c, rp, facecolor="#8fd3fe", edgecolor="#0077b6",
                                  linewidth=BASE_LW * 1.2, alpha=0.55, zorder=7)
    ax1.add_patch(probe_circle)
    ax1.plot(probe_c[0], probe_c[1], "o", color="#2ca02c", ms=BASE_MS * 1.2, zorder=8)
    ax1.annotate("", xy=probe_c + rp * np.array([0.72, 0.69]), xytext=probe_c,
                 arrowprops=dict(arrowstyle="->", color="#005580", lw=BASE_LW * 0.9), zorder=8)
    ax1.text(probe_c[0] + 0.15, probe_c[1] + 0.72, r"$R_p$", fontsize=8.0, color="#005580", zorder=9)

    # Clean annotations
    ax1.annotate("Sonda vode\n" + r"($R_p = 1{,}4\,\mathrm{\AA}$)", xy=(probe_c[0] + 0.9, probe_c[1] + 1.05),
                 xytext=(4.95, 5.25), fontsize=7.5, color="#005580", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#005580"))
    ax1.annotate("Ujeta votlina\n" + r"($\to \varepsilon_{\mathrm{in}}$)", xy=(0.15, 0.05),
                 xytext=(-3.8, -4.9), fontsize=7.5, color="#8a5a00", ha="center",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#8a5a00"))
    ax1.text(-5.85, 5.55, r"Topilo ($\varepsilon_{\mathrm{out}} = 78{,}5$)", fontsize=7.8, color="#335577")
    ax1.text(-2.1, 0.15, r"$\varepsilon_{\mathrm{in}} = 4$", fontsize=8.2, color="#0b4f8c", fontweight="bold")

    # Legend proxies
    leg_h = [
        plt.Line2D([], [], color="#0b4f8c", lw=BASE_LW * 2.0, label="SES (Connolly, meja BEM)"),
        plt.Line2D([], [], color="#2ca02c", lw=BASE_LW * 1.15, ls="--", label="SAS (pot središča sonde)"),
        plt.Line2D([], [], color="#557799", lw=BASE_LW * 0.9, ls=":", label="vdW krogle atomov"),
    ]
    ax1.legend(handles=leg_h, loc="lower right", fontsize=7.1, frameon=True, framealpha=0.94)
    ax1.set_xlim(-6.2, 6.8)
    ax1.set_ylim(-5.6, 6.2)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ [$\mathrm{\AA}$]")
    ax1.set_ylabel(r"$y$ [$\mathrm{\AA}$]")
    ax1.set_title("(a) Definicija SES: kotaljenje sonde vode okoli atomov")

    # =========================================================================
    # Panel (b): Chordal volume sag + curvature-weighted volume compensation + charge guard
    # =========================================================================
    # Smooth wavy boundary: convex bump (left) + concave groove (middle) + convex bump (right)
    t_fine = np.linspace(0.0, 2.0 * math.pi, 400)
    y_true = 1.15 * np.sin(t_fine) + 0.35 * np.sin(2.0 * t_fine - 0.5)
    # Interior below curve
    ax2.fill_between(t_fine, -2.6, y_true, color="#dcebf7", alpha=0.80, zorder=1)
    ax2.plot(t_fine, y_true, "-", color="#0b4f8c", lw=BASE_LW * 1.9, label="Prava gladka SES", zorder=4)

    # Coarse inscribed flat segments (8 nodes) -> visibly cut INSIDE convex bumps & OUTSIDE concave grooves!
    t_nodes = np.linspace(0.15, 2.0 * math.pi - 0.15, 8)
    y_nodes = 1.15 * np.sin(t_nodes) + 0.35 * np.sin(2.0 * t_nodes - 0.5)
    ax2.plot(t_nodes, y_nodes, "--o", color="#d62728", lw=BASE_LW * 1.25, ms=BASE_MS * 1.1,
             label="Groba včrtana mreža (krčenje volumna)", zorder=5)

    # Compute local outward normals and mean curvature (sign: + on convex peak, - in concave trough)
    dy_dt = 1.15 * np.cos(t_nodes) + 0.70 * np.cos(2.0 * t_nodes - 0.5)
    d2y_dt2 = -1.15 * np.sin(t_nodes) - 1.40 * np.sin(2.0 * t_nodes - 0.5)
    nx_n = -dy_dt / np.hypot(1.0, dy_dt)
    ny_n = 1.0 / np.hypot(1.0, dy_dt)
    # Curvature H = -y'' / (1 + y'^2)^(3/2) > 0 at convex peaks, < 0 at concave valleys
    H_n = -d2y_dt2 / (1.0 + dy_dt**2) ** 1.5
    shift = 0.17 * H_n
    t_comp = t_nodes + shift * nx_n
    y_comp = y_nodes + shift * ny_n

    ax2.plot(t_comp, y_comp, "-s", color="#2ca02c", lw=BASE_LW * 1.35, ms=BASE_MS * 1.0,
             label=r"Kompenzacija ukrivljenosti ($\Delta\mathbf{v}_i = \beta A_i H_i \mathbf{n}_i$)", zorder=6)

    # Draw displacement arrows from coarse nodes to compensated nodes
    for x0, y0, x1, y1 in zip(t_nodes, y_nodes, t_comp, y_comp):
        if math.hypot(x1 - x0, y1 - y0) > 0.03:
            ax2.annotate("", xy=(x1, y1), xytext=(x0, y0),
                         arrowprops=dict(arrowstyle="->", color="#1a6e1a", lw=BASE_LW * 1.0), zorder=7)

    # Shallow charge inside the left convex bump! Shows how raw chord approaches/clips it!
    qx, qy = 1.28, 0.88
    ax2.plot(qx, qy, "o", color="#d62728", ms=BASE_MS * 1.7, zorder=8)
    ax2.text(qx + 0.14, qy - 0.08, r"$q_a$", fontsize=9.0, color="#a01010", fontweight="bold", zorder=8)
    ax2.annotate("Plitev naboj: groba tetiva\nse mu nevarno približa", xy=(qx, qy), xytext=(0.45, -1.65),
                 fontsize=7.3, color="#a01010", ha="left",
                 arrowprops=dict(arrowstyle="->", lw=0.75, color="#a01010"))

    ax2.text(1.45, 1.92, r"Konveksna izboklina ($H > 0$)" + "\npomik rahlo navzven", fontsize=7.3, color="#1a6e1a", ha="center")
    ax2.text(4.75, -2.18, r"Konkavna vdolbina ($H < 0$)" + "\npomik rahlo navznoter", fontsize=7.3, color="#1a6e1a", ha="center")

    ax2.set_xlim(0.0, 2.0 * math.pi)
    ax2.set_ylim(-2.55, 2.55)
    ax2.set_xlabel(r"Lokalna koordinata vzdolž površine $s$ [$\mathrm{\AA}$]")
    ax2.set_ylabel(r"Normalna višina $n$ [$\mathrm{\AA}$]")
    ax2.set_title("(b) Tetivno krčenje volumna in lokalna kompenzacija ukrivljenosti")
    ax2.legend(loc="upper right", fontsize=7.1, frameon=True, framealpha=0.94)

    fig.tight_layout()
    out_path = IMG_DIR / "fig_prot_ses_construction.png"
    fig.savefig(out_path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
