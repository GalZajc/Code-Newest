from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# Plot style parameters (codex.md: thin lines, small dots, LaTeX math labels)
# =============================================================================
BASE_LINE = 1.0  #LINETHICKNESS
BASE_DOT = 3.2   #DOT SIZE

PROJECT_ROOT = Path(__file__).resolve().parent
IMG_DIR = PROJECT_ROOT.parent / "Razumevanje" / "Images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.5,
        "mathtext.fontset": "stixsans",
    })


def _blob_polygon(cx: float, cy: float, rx: float, ry: float, n_pts: int, phase: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth non-spherical closed contour (general body / molecule shape)."""
    t = np.linspace(0.0, 2.0 * math.pi, n_pts + 1)
    mod = 1.0 + 0.14 * np.cos(2.0 * t + phase) + 0.09 * np.sin(3.0 * t - 0.5 * phase)
    xs = cx + rx * mod * np.cos(t)
    ys = cy + ry * mod * np.sin(t)
    return xs, ys


def make_fig0_conductor_vs_dielectric() -> None:
    """Intuitive side-by-side bridge from Modelska analiza (conductor) to dielectric body in salt water."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.75), dpi=240)

    # Polygonal approximation of a general smooth 2D body (14 panels)
    n_pan = 14
    xs, ys = _blob_polygon(0.0, 0.18, 1.02, 0.92, n_pan, phase=0.4)

    # --- Panel (a): Conductor (Modelska analiza) ---
    ax1.set_xlim(-2.25, 2.25)
    ax1.set_ylim(-2.05, 1.85)
    ax1.set_aspect("equal")
    ax1.axis("off")

    ax1.fill(xs, ys, color="#d5dbdb", alpha=0.85)
    ax1.plot(xs, ys, color="#2c3e50", linewidth=1.35 * BASE_LINE)
    ax1.plot(xs[:-1], ys[:-1], "o", color="#2c3e50", markersize=0.8 * BASE_DOT)

    # Highlight panel j and panel i
    ax1.plot([xs[1], xs[2]], [ys[1], ys[2]], color="#c0392b", linewidth=2.6 * BASE_LINE)
    mx_j, my_j = 0.5 * (xs[1] + xs[2]), 0.5 * (ys[1] + ys[2])
    ax1.text(mx_j + 0.45, my_j + 0.28, "panel $j$\n(naboj $\\sigma_j$)", fontsize=8.3, color="#922b21", ha="center")

    ax1.plot([xs[8], xs[9]], [ys[8], ys[9]], color="#1f618d", linewidth=2.6 * BASE_LINE)
    mx_i, my_i = 0.5 * (xs[8] + xs[9]), 0.5 * (ys[8] + ys[9])
    ax1.plot(mx_i, my_i, "s", color="#1f618d", markersize=1.3 * BASE_DOT, zorder=5)
    ax1.annotate("", xy=(mx_i, my_i), xytext=(mx_j, my_j),
                 arrowprops=dict(arrowstyle="->", color="#555555", lw=0.95 * BASE_LINE, ls="--"))
    ax1.text(-0.24, 0.54, "Prevodnik\n($\\phi = V_0$)", ha="center", va="center",
             fontsize=8.8, color="#1c2833", fontweight="bold")
    ax1.text(mx_i - 0.55, my_i - 0.25, "panel $i$\n(tu se mora\niziti $\\phi = V_0$)", fontsize=8.0, color="#154360", ha="center")

    box1 = (
        "1 neznanka / panel: gostota naboja $\\sigma_j$\n"
        "1 pogoj / panel: vsota vseh panelov = $V_0$\n"
        "$\\Rightarrow\\ N$ enačb za $N$ neznank"
    )
    ax1.text(0.0, -1.55, box1, ha="center", va="center", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9f9", edgecolor="#bdc3c7", linewidth=0.7 * BASE_LINE))
    ax1.set_title("(a) Prevodnik (Modelska analiza)", pad=4)

    # --- Panel (b): Dielectric body in salt water ---
    ax2.set_xlim(-2.25, 2.25)
    ax2.set_ylim(-2.05, 1.85)
    ax2.set_aspect("equal")
    ax2.axis("off")

    bg = patches.FancyBboxPatch((-2.15, -1.05), 4.3, 2.55, boxstyle="round,pad=0.05",
                                facecolor="#eef6fb", edgecolor="#85c1e9", linewidth=0.8 * BASE_LINE)
    ax2.add_patch(bg)
    ax2.text(1.48, 1.24, "Slana voda\n($\\varepsilon_{\\mathrm{out}},\\ \\kappa$)", ha="center", fontsize=8.1, color="#1b4f72")

    ax2.fill(xs, ys, color="#d6eaf8", alpha=0.95)
    ax2.plot(xs, ys, color="#1f618d", linewidth=1.35 * BASE_LINE)
    ax2.plot(xs[:-1], ys[:-1], "o", color="#1f618d", markersize=0.8 * BASE_DOT)

    for (cx, cy, sgn, col) in [(-0.38, 0.34, "+", "#c0392b"), (0.34, -0.04, "$-$", "#1f618d"), (-0.08, -0.26, "+", "#c0392b")]:
        ax2.plot(cx, cy, "o", color=col, markersize=2.3 * BASE_DOT, markeredgecolor="white", markeredgewidth=0.5)
        ax2.text(cx, cy, sgn, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
    ax2.text(-0.08, 0.72, "Notranjost ($\\varepsilon_{\\mathrm{in}}$)", ha="center", fontsize=8.2, color="#154360")

    # Highlight one panel with outward normal and both unknowns
    ax2.plot([xs[1], xs[2]], [ys[1], ys[2]], color="#c0392b", linewidth=2.6 * BASE_LINE)
    tx, ty = xs[2] - xs[1], ys[2] - ys[1]
    tlen = math.hypot(tx, ty)
    nx, ny = ty / tlen, -tx / tlen
    ax2.annotate("", xy=(mx_j + 0.56 * nx, my_j + 0.56 * ny), xytext=(mx_j, my_j),
                 arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.25 * BASE_LINE))
    ax2.annotate("", xy=(mx_j - 0.45 * nx, my_j - 0.45 * ny), xytext=(mx_j, my_j),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.25 * BASE_LINE))
    ax2.text(mx_j + 0.72, my_j - 0.14, "na panelu:\n$\\phi_j$ in $\\frac{\\partial\\phi_{\\mathrm{in}}}{\\partial n}$",
             fontsize=8.2, color="#922b21", ha="center", fontweight="bold")

    box2 = (
        "2 neznanki / panel: potencial $\\phi_j$ in odvod $q_j$\n"
        "2 pogoja / panel: znotraj IN zunaj se mora iziti\n"
        "$\\Rightarrow\\ 2N$ enačb za $2N$ neznank"
    )
    ax2.text(0.0, -1.55, box2, ha="center", va="center", fontsize=8.1,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9f9", edgecolor="#bdc3c7", linewidth=0.7 * BASE_LINE))
    ax2.set_title("(b) Poljubno dielektrično telo v slani vodi", pad=4)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_conductor_vs_dielectric.png", dpi=240)
    plt.close(fig)


def make_fig_two_worlds() -> None:
    """Three-panel diagram: Real problem -> World 1 (inside real, outside 0) + World 2 (outside real, inside 0)."""
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(9.8, 3.45), dpi=240)
    bx, by = _blob_polygon(0.0, 0.12, 0.92, 0.80, 100, phase=0.35)

    # --- Panel (a): Real problem ---
    ax0.set_xlim(-1.75, 1.75); ax0.set_ylim(-1.65, 1.45); ax0.set_aspect("equal"); ax0.axis("off")
    ax0.add_patch(patches.FancyBboxPatch((-1.65, -0.98), 3.3, 2.25, boxstyle="round,pad=0.05",
                                         facecolor="#eef6fb", edgecolor="#7fb3d5", linewidth=0.8 * BASE_LINE))
    ax0.fill(bx, by, color="#d6eaf8", alpha=0.95)
    ax0.plot(bx, by, color="#1f618d", linewidth=1.35 * BASE_LINE)
    for (cx, cy, sgn, col) in [(-0.32, 0.28, "+", "#c0392b"), (0.30, -0.06, "$-$", "#1f618d")]:
        ax0.plot(cx, cy, "o", color=col, markersize=2.1 * BASE_DOT, markeredgecolor="white", markeredgewidth=0.5)
        ax0.text(cx, cy, sgn, ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    ax0.text(0.0, 0.62, r"$\phi_{\mathrm{in}}$ ($\varepsilon_{\mathrm{in}}$)", ha="center", fontsize=8.4, color="#154360", fontweight="bold")
    ax0.text(1.05, 1.04, r"$\phi_{\mathrm{out}}$ ($\varepsilon_{\mathrm{out}}, \kappa$)", ha="center", fontsize=8.1, color="#1b4f72")
    ax0.text(0.0, -1.35, "Dve različni fiziki!\n($1/r$ notri, $e^{-\\kappa r}/r$ zunaj)", ha="center", va="center", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8f9f9", edgecolor="#bdc3c7", linewidth=0.7 * BASE_LINE))
    ax0.set_title("(a) Pravi problem", pad=4)

    # --- Panel (b): World 1 (all interior medium, outside = 0) ---
    ax1.set_xlim(-1.75, 1.75); ax1.set_ylim(-1.65, 1.45); ax1.set_aspect("equal"); ax1.axis("off")
    ax1.add_patch(patches.FancyBboxPatch((-1.65, -0.98), 3.3, 2.25, boxstyle="round,pad=0.05",
                                         facecolor="#f7f9f9", edgecolor="#aeb6bf", linewidth=0.8 * BASE_LINE, ls="--"))
    ax1.fill(bx, by, color="#d6eaf8", alpha=0.95)
    ax1.plot(bx, by, color="#c0392b", linewidth=2.0 * BASE_LINE)
    for (cx, cy, sgn, col) in [(-0.32, 0.28, "+", "#c0392b"), (0.30, -0.06, "$-$", "#1f618d")]:
        ax1.plot(cx, cy, "o", color=col, markersize=2.1 * BASE_DOT, markeredgecolor="white", markeredgewidth=0.5)
        ax1.text(cx, cy, sgn, ha="center", va="center", color="white", fontsize=7.0, fontweight="bold")
    ax1.text(0.0, 0.62, r"Pravo $\phi_{\mathrm{in}}$", ha="center", fontsize=8.4, color="#154360", fontweight="bold")
    ax1.text(1.05, 1.04, r"Zunaj: $\phi \equiv 0$", ha="center", fontsize=8.2, color="#566573", fontweight="bold")
    ax1.text(0.0, -0.78, r"namišljeni izviri na steni ($\phi, q_{\mathrm{in}}$)", ha="center", fontsize=7.6, color="#922b21")
    ax1.text(0.0, -1.35, "Povsod enaka snov ($\\varepsilon_{\\mathrm{in}}$)\n$\\Rightarrow$ povsod velja $G_0 = 1/(4\\pi r)$", ha="center", va="center", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fdedec", edgecolor="#e6b0aa", linewidth=0.7 * BASE_LINE))
    ax1.set_title("(b) Svet 1 (za notranjost)", pad=4)

    # --- Panel (c): World 2 (all salt water, inside = 0) ---
    ax2.set_xlim(-1.75, 1.75); ax2.set_ylim(-1.65, 1.45); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.add_patch(patches.FancyBboxPatch((-1.65, -0.98), 3.3, 2.25, boxstyle="round,pad=0.05",
                                         facecolor="#eef6fb", edgecolor="#7fb3d5", linewidth=0.8 * BASE_LINE))
    ax2.fill(bx, by, color="#f7f9f9", alpha=0.98)
    ax2.plot(bx, by, color="#1e8449", linewidth=2.0 * BASE_LINE)
    ax2.text(0.0, 0.15, r"Notri: $\phi \equiv 0$", ha="center", fontsize=8.4, color="#566573", fontweight="bold")
    ax2.text(1.00, 1.04, r"Pravo $\phi_{\mathrm{out}}$", ha="center", fontsize=8.2, color="#1b4f72", fontweight="bold")
    ax2.text(0.0, -0.78, r"namišljeni izviri ($\phi, q_{\mathrm{out}}=\gamma q_{\mathrm{in}}$)", ha="center", fontsize=7.6, color="#145a32")
    ax2.text(0.0, -1.35, "Povsod slana voda ($\\varepsilon_{\\mathrm{out}}, \\kappa$)\n$\\Rightarrow$ povsod velja $G_\\kappa = e^{-\\kappa r}/(4\\pi r)$", ha="center", va="center", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#eafaf1", edgecolor="#a9dfbf", linewidth=0.7 * BASE_LINE))
    ax2.set_title("(c) Svet 2 (za zunanjost)", pad=4)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_two_worlds.png", dpi=240)
    plt.close(fig)


def make_fig_flat_patch_half() -> None:
    """Intuitive 1st-year physics analogy for the 1/2 factor: local flat patch vs rest of surface."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.35), dpi=240)

    # --- Panel (a): 1st-year electrostatic pressure (charge sheet -> E jump) ---
    ax1.set_xlim(-2.1, 2.1); ax1.set_ylim(-1.45, 1.55); ax1.set_aspect("equal"); ax1.axis("off")
    xs = np.linspace(-1.85, 1.85, 160)
    ys = -0.07 * xs * xs
    ax1.plot(xs, ys, color="#7f8c8d", linewidth=1.2 * BASE_LINE)
    # Highlight local flat patch
    xp = np.linspace(-0.55, 0.55, 40)
    ax1.plot(xp, -0.07 * xp * xp, color="#c0392b", linewidth=3.0 * BASE_LINE)
    for xq in np.linspace(-0.42, 0.42, 5):
        ax1.text(xq, -0.07 * xq * xq + 0.01, "+", color="white", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax1.text(0.0, -0.25, "drobna zaplata $\\approx$ ravna plošča", ha="center", fontsize=8.1, color="#922b21")

    # Arrows: local patch contributes +E/2 above and -E/2 below; rest contributes +E/2 everywhere
    ax1.annotate("", xy=(-0.35, 0.95), xytext=(-0.35, 0.22), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.35 * BASE_LINE))
    ax1.text(-0.52, 0.62, r"$+\frac{1}{2}E$", ha="right", fontsize=8.8, color="#c0392b", fontweight="bold")
    ax1.annotate("", xy=(0.35, 0.95), xytext=(0.35, 0.22), arrowprops=dict(arrowstyle="->", color="#1f618d", lw=1.35 * BASE_LINE))
    ax1.text(0.50, 0.62, r"$+\frac{1}{2}E$ (ostalo)", ha="left", fontsize=8.3, color="#1f618d")
    ax1.text(0.0, 1.15, r"Zunaj: $\frac{1}{2}E + \frac{1}{2}E = E$", ha="center", fontsize=8.5, fontweight="bold", color="#1c2833")

    ax1.annotate("", xy=(-0.35, -0.95), xytext=(-0.35, -0.35), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.35 * BASE_LINE))
    ax1.text(-0.52, -0.68, r"$-\frac{1}{2}E$", ha="right", fontsize=8.8, color="#c0392b", fontweight="bold")
    ax1.annotate("", xy=(0.35, -0.35), xytext=(0.35, -0.95), arrowprops=dict(arrowstyle="->", color="#1f618d", lw=1.35 * BASE_LINE))
    ax1.text(0.50, -0.68, r"$+\frac{1}{2}E$ (ostalo)", ha="left", fontsize=8.3, color="#1f618d")
    ax1.text(0.0, -1.25, r"Notri: $-\frac{1}{2}E + \frac{1}{2}E = 0$", ha="center", fontsize=8.5, fontweight="bold", color="#1c2833")
    ax1.set_title("(a) 1. letnik: nabojna plast (skok polja $E$)", pad=4)

    # --- Panel (b): BEM dipole sheet (potential jump phi -> 0) ---
    ax2.set_xlim(-2.1, 2.1); ax2.set_ylim(-1.45, 1.55); ax2.set_aspect("equal"); ax2.axis("off")
    ax2.fill_between(xs, -1.35, ys, color="#d6eaf8", alpha=0.55)
    ax2.fill_between(xs, ys, 1.35, color="#f7f9f9", alpha=0.85)
    ax2.plot(xs, ys, color="#7f8c8d", linewidth=1.2 * BASE_LINE)
    # Local flat dipole patch (double layer +/-)
    ax2.plot(xp, -0.07 * xp * xp + 0.04, color="#1f618d", linewidth=2.0 * BASE_LINE)
    ax2.plot(xp, -0.07 * xp * xp - 0.04, color="#c0392b", linewidth=2.0 * BASE_LINE)
    ax2.text(0.0, 0.22, r"zaplata da $-\frac{1}{2}\phi$", ha="center", fontsize=8.3, color="#1f618d", fontweight="bold")
    ax2.text(0.0, 0.56, r"vse ostalo da $+\frac{1}{2}\phi$", ha="center", fontsize=8.3, color="#145a32")
    ax2.text(0.0, 1.05, r"Tik zunaj: $-\frac{1}{2}\phi + \frac{1}{2}\phi = 0$", ha="center", fontsize=8.6, fontweight="bold", color="#566573",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#bdc3c7", lw=0.6 * BASE_LINE))

    ax2.text(0.0, -0.32, r"zaplata da $+\frac{1}{2}\phi$", ha="center", fontsize=8.3, color="#c0392b", fontweight="bold")
    ax2.text(0.0, -0.66, r"vse ostalo da $+\frac{1}{2}\phi$", ha="center", fontsize=8.3, color="#145a32")
    ax2.text(0.0, -1.12, r"Tik znotraj: $+\frac{1}{2}\phi + \frac{1}{2}\phi = \phi$", ha="center", fontsize=8.6, fontweight="bold", color="#154360",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#85c1e9", lw=0.6 * BASE_LINE))
    ax2.set_title(r"(b) BEM (Svet 1): dipolna zaplata (skok potenciala $\phi$)", pad=4)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_flat_patch_half.png", dpi=240)
    plt.close(fig)


def make_fig1_domain_and_halfjump() -> None:
    """Two-panel schematic: (a) Multi-body DH domain + BCs, (b) Boundary indentation -> 1/2 factor."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.0), dpi=240, gridspec_kw={"width_ratios": [1.22, 1.0]})

    # --- Panel (a): Two general dielectric bodies in electrolyte ---
    ax1.set_xlim(-0.2, 6.4)
    ax1.set_ylim(-2.1, 2.35)
    ax1.set_aspect("equal")
    ax1.axis("off")

    bg = patches.FancyBboxPatch((0.0, -1.95), 6.2, 4.1, boxstyle="round,pad=0.06",
                                facecolor="#eef6fb", edgecolor="#7fb3d5", linewidth=0.9 * BASE_LINE)
    ax1.add_patch(bg)
    ax1.text(3.1, 1.82, r"Elektrolit $\Omega_{\mathrm{out}}$: $(-\nabla^2 + \kappa^2)\phi_{\mathrm{out}} = 0$, $\varepsilon_{\mathrm{out}}$",
             ha="center", va="center", fontsize=9.2, color="#1b4f72", fontweight="bold")
    ax1.text(3.1, -1.68, r"Ujemanje na $\Gamma$: $\phi_{\mathrm{in}} = \phi_{\mathrm{out}}$,  $\varepsilon_{\mathrm{in}}\frac{\partial\phi_{\mathrm{in}}}{\partial n} = \varepsilon_{\mathrm{out}}\frac{\partial\phi_{\mathrm{out}}}{\partial n}$",
             ha="center", va="center", fontsize=8.8, color="#212f3d",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#aab7b8", linewidth=0.7 * BASE_LINE))

    # Body 1 (left, general smooth shape)
    b1x, b1y = _blob_polygon(1.62, 0.0, 1.05, 0.98, 120, phase=0.2)
    ax1.fill(b1x, b1y, color="#d6eaf8", alpha=0.92)
    ax1.plot(b1x, b1y, color="#1f618d", linewidth=1.35 * BASE_LINE)
    ax1.text(1.60, 0.62, r"$\Omega_{\mathrm{in},1}$ ($\varepsilon_{\mathrm{in}}$)", ha="center", fontsize=9.0, color="#154360")
    ax1.text(1.62, -0.76, r"$-\nabla^2\phi = \frac{\rho_1}{\varepsilon_0\varepsilon_{\mathrm{in}}}$", ha="center", fontsize=8.4, color="#154360")
    ax1.text(0.42, 0.94, r"$\Gamma_1$", fontsize=9.5, color="#1f618d", fontweight="bold")

    for (cx, cy, qstr, col) in [(1.22, 0.14, r"$+$", "#c0392b"), (2.02, -0.22, r"$-$", "#1f618d"), (1.62, -0.14, r"$+$", "#c0392b")]:
        ax1.plot(cx, cy, marker="o", markersize=2.6 * BASE_DOT, color=col, markeredgecolor="white", markeredgewidth=0.5)
        ax1.text(cx, cy, qstr, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    # Body 2 (right, general smooth shape)
    b2x, b2y = _blob_polygon(4.62, 0.04, 0.98, 0.94, 120, phase=1.7)
    ax1.fill(b2x, b2y, color="#d4efdf", alpha=0.92)
    ax1.plot(b2x, b2y, color="#1e8449", linewidth=1.35 * BASE_LINE)
    ax1.text(4.62, 0.62, r"$\Omega_{\mathrm{in},2}$ ($\varepsilon_{\mathrm{in}}$)", ha="center", fontsize=9.0, color="#145a32")
    ax1.text(4.62, -0.74, r"$-\nabla^2\phi = \frac{\rho_2}{\varepsilon_0\varepsilon_{\mathrm{in}}}$", ha="center", fontsize=8.4, color="#145a32")
    ax1.text(5.55, 0.94, r"$\Gamma_2$", fontsize=9.5, color="#1e8449", fontweight="bold")

    for (cx, cy, qstr, col) in [(4.32, -0.10, r"$-$", "#1f618d"), (4.98, 0.18, r"$+$", "#c0392b")]:
        ax1.plot(cx, cy, marker="o", markersize=2.6 * BASE_DOT, color=col, markeredgecolor="white", markeredgewidth=0.5)
        ax1.text(cx, cy, qstr, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")

    # Outward normal n on Gamma_1
    idx_n = 10
    px, py = b1x[idx_n], b1y[idx_n]
    tx, ty = b1x[idx_n + 1] - b1x[idx_n - 1], b1y[idx_n + 1] - b1y[idx_n - 1]
    tl = math.hypot(tx, ty)
    nx, ny = ty / tl, -tx / tl
    ax1.annotate("", xy=(px + 0.62 * nx, py + 0.62 * ny), xytext=(px, py),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.3 * BASE_LINE))
    ax1.text(px + 0.68 * nx, py + 0.68 * ny + 0.04, r"$\mathbf{n}$", color="#c0392b", fontsize=9.5, fontweight="bold")

    # Exterior Yukawa coupling arrow between Gamma_1 and Gamma_2
    ax1.annotate("", xy=(3.55, -0.10), xytext=(2.78, -0.10),
                 arrowprops=dict(arrowstyle="<->", color="#5b2c6f", lw=1.0 * BASE_LINE, ls="--"))
    ax1.text(3.16, -0.45, r"$G_\kappa(r)$", ha="center", fontsize=8.8, color="#5b2c6f")
    ax1.set_title(r"(a) Poljubni dielektrični telesi in smer normale $\mathbf{n}$", pad=4)

    # --- Panel (b): Origin of the 1/2 jump factor ---
    ax2.set_xlim(-2.1, 2.1)
    ax2.set_ylim(-1.65, 1.85)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # Smooth boundary curve y = -0.12 * x^2
    xs = np.linspace(-1.95, 1.95, 200)
    ys = -0.10 * xs * xs
    # Fill interior below curve and exterior above curve
    ax2.fill_between(xs, -1.55, ys, color="#d6eaf8", alpha=0.85)
    ax2.fill_between(xs, ys, 1.65, color="#eef6fb", alpha=0.85)

    # Draw boundary excluding indentation [-delta, delta]
    delta = 0.58
    xs_l = np.linspace(-1.95, -delta, 80)
    xs_r = np.linspace(delta, 1.95, 80)
    ax2.plot(xs_l, -0.10 * xs_l * xs_l, color="#1f618d", linewidth=1.45 * BASE_LINE)
    ax2.plot(xs_r, -0.10 * xs_r * xs_r, color="#1f618d", linewidth=1.45 * BASE_LINE)
    # Dashed original smooth boundary inside ball
    xs_m = np.linspace(-delta, delta, 40)
    ax2.plot(xs_m, -0.10 * xs_m * xs_m, color="#1f618d", linewidth=0.8 * BASE_LINE, linestyle=":")

    # Indentation hemisphere inside Omega_in (lower semicircle)
    ang = np.linspace(math.pi, 2.0 * math.pi, 100)
    ax2.plot(delta * np.cos(ang), delta * np.sin(ang) - 0.03, color="#c0392b", linewidth=1.35 * BASE_LINE)
    # Fill tiny excluded half-ball white
    ax2.fill(np.concatenate([delta * np.cos(ang), [delta, -delta]]),
             np.concatenate([delta * np.sin(ang) - 0.03, [-0.03, -0.03]]),
             color="white", alpha=0.92, zorder=2)
    ax2.plot(delta * np.cos(ang), delta * np.sin(ang) - 0.03, color="#c0392b", linewidth=1.35 * BASE_LINE, zorder=3)

    # Point x on boundary
    ax2.plot(0.0, -0.02, marker="o", markersize=1.6 * BASE_DOT, color="#111111", zorder=5)
    ax2.text(0.10, 0.14, r"$\mathbf{x} \in \Gamma$", fontsize=9.5, fontweight="bold")

    # Radius arrow delta
    ang_r = math.radians(230)
    ax2.annotate("", xy=(delta * math.cos(ang_r), delta * math.sin(ang_r) - 0.03), xytext=(0.0, -0.02),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.95 * BASE_LINE), zorder=4)
    ax2.text(-0.22, -0.34, r"$\delta$", color="#c0392b", fontsize=9.2)

    # Normal n on Gamma
    ax2.annotate("", xy=(1.25, 0.65), xytext=(1.25, -0.156),
                 arrowprops=dict(arrowstyle="->", color="#1f618d", lw=1.2 * BASE_LINE))
    ax2.text(1.36, 0.35, r"$\mathbf{n}$", color="#1f618d", fontsize=9.5, fontweight="bold")

    # Labels
    ax2.text(-1.25, 1.15, r"$\Omega_{\mathrm{out}}$", fontsize=10, color="#1b4f72", fontweight="bold")
    ax2.text(-1.25, -1.15, r"$\Omega_{\mathrm{in}}$", fontsize=10, color="#154360", fontweight="bold")
    ax2.text(0.0, -0.88, r"$S_\delta$ (polkrogla: kot $2\pi$)", ha="center", fontsize=8.8, color="#922b21")
    ax2.text(0.0, -1.38, r"$\lim_{\delta\to 0}\int_{S_\delta} \frac{\partial G}{\partial n_y}\phi\,\mathrm{d}S = \frac{2\pi}{4\pi}\phi(\mathbf{x}) = \frac{1}{2}\phi(\mathbf{x})$",
             ha="center", fontsize=8.8, color="#111111",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#d5d8dc", linewidth=0.7 * BASE_LINE))
    ax2.set_title(r"(b) Izvor faktorja $\frac{1}{2}$ na gladki meji $\Gamma$", pad=4)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_concept_halfjump.png", dpi=240)
    plt.close(fig)


def make_fig2_matrix_structure() -> None:
    """Clean block-matrix diagram of the 2N x 2N coupled BEM system for 2 components."""
    fig, ax = plt.subplots(figsize=(8.4, 3.6), dpi=240)
    ax.set_xlim(-0.4, 10.6)
    ax.set_ylim(-0.4, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")

    # 2x2 outer matrix box (from x=0..4, y=0..4), subdivided into 4x4 for 2 components
    # Top-left: 0.5 M + K0^intra (block diagonal!)
    blocks = [
        # (x, y, w, h, facecolor, label)
        (0, 3, 1, 1, "#aed6f1", r"$\frac{1}{2}M_1 + K_0^{(11)}$"),
        (1, 3, 1, 1, "#f8f9f9", r"$0$"),
        (0, 2, 1, 1, "#f8f9f9", r"$0$"),
        (1, 2, 1, 1, "#a9dfbf", r"$\frac{1}{2}M_2 + K_0^{(22)}$"),

        # Top-right: -S0^intra (block diagonal!)
        (2, 3, 1, 1, "#f5b7b1", r"$-S_0^{(11)}$"),
        (3, 3, 1, 1, "#f8f9f9", r"$0$"),
        (2, 2, 1, 1, "#f8f9f9", r"$0$"),
        (3, 2, 1, 1, "#f5cba7", r"$-S_0^{(22)}$"),

        # Bottom-left: 0.5 M - K_kappa (FULL dense!)
        (0, 1, 1, 1, "#d2b4de", r"$\frac{1}{2}M_1 - K_\kappa^{(11)}$"),
        (1, 1, 1, 1, "#e8daef", r"$-K_\kappa^{(12)}$"),
        (0, 0, 1, 1, "#e8daef", r"$-K_\kappa^{(21)}$"),
        (1, 0, 1, 1, "#d2b4de", r"$\frac{1}{2}M_2 - K_\kappa^{(22)}$"),

        # Bottom-right: gamma * S_kappa (FULL dense!)
        (2, 1, 1, 1, "#fad7a0", r"$\gamma S_\kappa^{(11)}$"),
        (3, 1, 1, 1, "#fdebd0", r"$\gamma S_\kappa^{(12)}$"),
        (2, 0, 1, 1, "#fdebd0", r"$\gamma S_\kappa^{(21)}$"),
        (3, 0, 1, 1, "#fad7a0", r"$\gamma S_\kappa^{(22)}$"),
    ]
    for x, y, w, h, fc, txt in blocks:
        r = patches.Rectangle((x, y), w, h, facecolor=fc, edgecolor="#7f8c8d", linewidth=0.55 * BASE_LINE)
        ax.add_patch(r)
        ax.text(x + 0.5 * w, y + 0.5 * h, txt, ha="center", va="center", fontsize=7.6)

    # Strong outer & quadrant dividers
    ax.add_patch(patches.Rectangle((0, 0), 4, 4, fill=False, edgecolor="#1c2833", linewidth=1.3 * BASE_LINE))
    ax.plot([2, 2], [0, 4], color="#1c2833", linewidth=1.1 * BASE_LINE)
    ax.plot([0, 4], [2, 2], color="#1c2833", linewidth=1.1 * BASE_LINE)

    ax.text(1.0, 4.18, r"Neznanke $\boldsymbol{\phi}$ ($N$)", ha="center", fontsize=9.0, fontweight="bold")
    ax.text(3.0, 4.18, r"Neznanke $\mathbf{q}_{\mathrm{in}}$ ($N$)", ha="center", fontsize=9.0, fontweight="bold")
    ax.text(-0.18, 3.0, r"Notr." + "\n" + r"($G_0$)", ha="right", va="center", fontsize=8.5, color="#154360", fontweight="bold")
    ax.text(-0.18, 1.0, r"Zun." + "\n" + r"($G_\kappa$)", ha="right", va="center", fontsize=8.5, color="#5b2c6f", fontweight="bold")

    # Unknown vector x
    vec_x = [
        (4.55, 3, "#d6eaf8", r"$\boldsymbol{\phi}_1$"),
        (4.55, 2, "#d4efdf", r"$\boldsymbol{\phi}_2$"),
        (4.55, 1, "#fadbd8", r"$\mathbf{q}_{\mathrm{in},1}$"),
        (4.55, 0, "#fdebd0", r"$\mathbf{q}_{\mathrm{in},2}$"),
    ]
    for x, y, fc, txt in vec_x:
        ax.add_patch(patches.Rectangle((x, y), 0.72, 1, facecolor=fc, edgecolor="#1c2833", linewidth=0.8 * BASE_LINE))
        ax.text(x + 0.36, y + 0.5, txt, ha="center", va="center", fontsize=9.0)

    ax.text(5.58, 2.0, r"$=$", ha="center", va="center", fontsize=14)

    # RHS vector b
    vec_b = [
        (5.90, 3, "#d6eaf8", r"$\mathbf{f}_{\mathrm{src},1}$"),
        (5.90, 2, "#d4efdf", r"$\mathbf{f}_{\mathrm{src},2}$"),
        (5.90, 1, "#f8f9f9", r"$\mathbf{0}$"),
        (5.90, 0, "#f8f9f9", r"$\mathbf{0}$"),
    ]
    for x, y, fc, txt in vec_b:
        ax.add_patch(patches.Rectangle((x, y), 0.80, 1, facecolor=fc, edgecolor="#1c2833", linewidth=0.8 * BASE_LINE))
        ax.text(x + 0.40, y + 0.5, txt, ha="center", va="center", fontsize=8.8)

    # Explanatory callout box on the right
    note = (
        r"$\mathbf{Ključna\ struktura:}$" + "\n"
        r"$\bullet\ \gamma = \varepsilon_{\mathrm{in}} / \varepsilon_{\mathrm{out}}$" + "\n"
        r"$\bullet$ Zgornja polovica je" + "\n"
        r"  blokovno-diagonalna:" + "\n"
        r"  notranjosti $\Omega_1, \Omega_2$ se" + "\n"
        r"  ne vidita neposredno." + "\n"
        r"$\bullet$ Spodnja polovica je" + "\n"
        r"  gosta: elektrolit $\Omega_{\mathrm{out}}$" + "\n"
        r"  sklopi vse komponente" + "\n"
        r"  prek blokov $(12), (21)$."
    )
    ax.text(7.05, 2.0, note, ha="left", va="center", fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fcfcfc", edgecolor="#bdc3c7", linewidth=0.8 * BASE_LINE))

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_matrix_structure.png", dpi=240)
    plt.close(fig)


def make_fig3_quadrature_1vs2() -> None:
    """Three-panel schematic: (a) 1-triangle rule, (b) Collocation vs Galerkin (2 triangles), (c) 3-tier distance rules."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 3.35), dpi=240)

    # --- Panel (a): Reference triangle -> physical triangle (7-pt Dunavant) ---
    ax1.set_xlim(-0.15, 2.55)
    ax1.set_ylim(-0.25, 1.35)
    ax1.set_aspect("equal")
    ax1.axis("off")

    # Reference triangle
    ref_v = np.array([[0.0, 0.0], [0.85, 0.0], [0.0, 0.85]])
    ax1.add_patch(patches.Polygon(ref_v, facecolor="#eaf2f8", edgecolor="#2471a3", linewidth=1.1 * BASE_LINE))
    ax1.text(0.42, -0.15, r"Ref. $\hat{T}$ $(r, s)$", ha="center", fontsize=8.4)
    # 7-pt Dunavant nodes on ref
    a1, b1, a2, b2 = 0.0597, 0.4701, 0.7974, 0.1013
    r7 = np.array([1/3, a1, b1, b1, a2, b2, b2])
    s7 = np.array([1/3, b1, a1, b1, b2, a2, b2])
    ax1.plot(0.85 * r7, 0.85 * s7, "o", color="#c0392b", markersize=0.95 * BASE_DOT)

    # Mapping arrow
    ax1.annotate("", xy=(1.32, 0.45), xytext=(0.90, 0.45),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0 * BASE_LINE))
    ax1.text(1.11, 0.62, r"$J_j = 2A_j$", ha="center", fontsize=8.0)

    # Physical triangle
    v0 = np.array([1.42, 0.10])
    v1 = np.array([2.42, 0.25])
    v2 = np.array([1.72, 1.08])
    e1, e2 = v1 - v0, v2 - v0
    ax1.add_patch(patches.Polygon(np.vstack([v0, v1, v2]), facecolor="#d4efdf", edgecolor="#1e8449", linewidth=1.1 * BASE_LINE))
    pts7 = v0[None, :] + r7[:, None] * e1[None, :] + s7[:, None] * e2[None, :]
    ax1.plot(pts7[:, 0], pts7[:, 1], "o", color="#c0392b", markersize=0.95 * BASE_DOT)
    ax1.text(1.92, -0.15, r"Trikotnik $\tau_j$ (7 točk)", ha="center", fontsize=8.4)
    ax1.text(1.22, 1.22, r"(a) Kvadratura za EN trikotnik", ha="center", fontsize=9.2, fontweight="bold")

    # --- Panel (b): Collocation (1 tri) vs Galerkin (2 tris) ---
    ax2.set_xlim(-0.1, 2.7)
    ax2.set_ylim(-0.3, 1.45)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # Top row: Collocation (point x_i -> triangle tau_j)
    ax2.plot(0.35, 0.92, "s", color="#1f618d", markersize=1.4 * BASE_DOT)
    ax2.text(0.35, 0.68, r"težišče $\mathbf{x}_i$", ha="center", fontsize=8.0, color="#1f618d")
    t_j1 = np.array([[1.45, 0.72], [2.35, 0.78], [1.80, 1.25]])
    ax2.add_patch(patches.Polygon(t_j1, facecolor="#d4efdf", edgecolor="#1e8449", linewidth=1.0 * BASE_LINE))
    e1c, e2c = t_j1[1] - t_j1[0], t_j1[2] - t_j1[0]
    r3 = np.array([0.5, 0.5, 0.0]); s3 = np.array([0.0, 0.5, 0.5])
    p3c = t_j1[0][None, :] + r3[:, None] * e1c[None, :] + s3[:, None] * e2c[None, :]
    ax2.plot(p3c[:, 0], p3c[:, 1], "o", color="#c0392b", markersize=0.9 * BASE_DOT)
    for pt in p3c:
        ax2.plot([0.35, pt[0]], [0.92, pt[1]], "--", color="#7f8c8d", linewidth=0.55 * BASE_LINE)
    ax2.text(1.30, 1.27, r"Kolokacija (2D)", ha="center", fontsize=8.2, color="#2c3e50", fontweight="bold")

    # Bottom row: Galerkin (tau_i x tau_j)
    t_i2 = np.array([[0.08, -0.10], [0.85, -0.05], [0.35, 0.42]])
    t_j2 = np.array([[1.50, -0.12], [2.42, -0.02], [1.85, 0.45]])
    ax2.add_patch(patches.Polygon(t_i2, facecolor="#d6eaf8", edgecolor="#1f618d", linewidth=1.0 * BASE_LINE))
    ax2.add_patch(patches.Polygon(t_j2, facecolor="#d4efdf", edgecolor="#1e8449", linewidth=1.0 * BASE_LINE))
    pi3 = t_i2[0][None, :] + r3[:, None] * (t_i2[1] - t_i2[0])[None, :] + s3[:, None] * (t_i2[2] - t_i2[0])[None, :]
    pj3 = t_j2[0][None, :] + r3[:, None] * (t_j2[1] - t_j2[0])[None, :] + s3[:, None] * (t_j2[2] - t_j2[0])[None, :]
    ax2.plot(pi3[:, 0], pi3[:, 1], "o", color="#1f618d", markersize=0.85 * BASE_DOT)
    ax2.plot(pj3[:, 0], pj3[:, 1], "o", color="#c0392b", markersize=0.85 * BASE_DOT)
    for pa in pi3:
        for pb in pj3:
            ax2.plot([pa[0], pb[0]], [pa[1], pb[1]], "-", color="#95a5a6", linewidth=0.38 * BASE_LINE, alpha=0.65)
    ax2.text(0.45, -0.25, r"$\tau_i$", ha="center", fontsize=8.4, color="#1f618d")
    ax2.text(1.95, -0.25, r"$\tau_j$", ha="center", fontsize=8.4, color="#1e8449")
    ax2.text(1.30, 0.42, r"Galerkin $\tau_i \times \tau_j$ (4D)", ha="center", fontsize=8.2, color="#2c3e50", fontweight="bold")
    ax2.text(1.30, 1.44, r"(b) Kolokacija vs. Galerkin", ha="center", fontsize=9.2, fontweight="bold")

    # --- Panel (c): 3-tier distance-adaptive rule ---
    ax3.set_xlim(-0.1, 3.0)
    ax3.set_ylim(-0.35, 1.45)
    ax3.set_aspect("equal")
    ax3.axis("off")

    # Tier 3: self/near
    t_near = np.array([[0.15, 0.78], [0.75, 0.78], [0.45, 1.18]])
    ax3.add_patch(patches.Polygon(t_near, facecolor="#fadbd8", edgecolor="#c0392b", linewidth=1.1 * BASE_LINE))
    ax3.text(1.85, 0.98, r"Blizu ($r < 3h$):" + "\n" + r"Wilton eksakt. + $7\times 7$", ha="center", va="center", fontsize=8.1, color="#922b21")

    # Tier 2: medium
    t_m1 = np.array([[0.05, 0.25], [0.45, 0.25], [0.25, 0.55]])
    t_m2 = np.array([[0.72, 0.25], [1.12, 0.25], [0.92, 0.55]])
    ax3.add_patch(patches.Polygon(t_m1, facecolor="#d6eaf8", edgecolor="#2471a3", linewidth=0.95 * BASE_LINE))
    ax3.add_patch(patches.Polygon(t_m2, facecolor="#d6eaf8", edgecolor="#2471a3", linewidth=0.95 * BASE_LINE))
    ax3.text(2.05, 0.40, r"Srednje ($3h \leq r < 20h$):" + "\n" + r"$3 \times 3$ Dunavant (9 t.)", ha="center", va="center", fontsize=8.1, color="#1b4f72")

    # Tier 1: far
    t_f1 = np.array([[0.05, -0.22], [0.30, -0.22], [0.175, -0.02]])
    t_f2 = np.array([[1.02, -0.22], [1.27, -0.22], [1.145, -0.02]])
    ax3.add_patch(patches.Polygon(t_f1, facecolor="#d4efdf", edgecolor="#1e8449", linewidth=0.9 * BASE_LINE))
    ax3.add_patch(patches.Polygon(t_f2, facecolor="#d4efdf", edgecolor="#1e8449", linewidth=0.9 * BASE_LINE))
    ax3.plot([0.175, 1.145], [-0.15, -0.15], "o--", color="#1e8449", markersize=0.8 * BASE_DOT, linewidth=0.7 * BASE_LINE)
    ax3.text(2.15, -0.12, r"Daleč ($r \geq 20h$):" + "\n" + r"$1 \times 1$ težišče (1 t.)", ha="center", va="center", fontsize=8.1, color="#145a32")

    ax3.text(1.45, 1.38, r"(c) 3-nivojska kvadratura v Code-Newest", ha="center", fontsize=9.2, fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_quadrature_1vs2.png", dpi=240)
    plt.close(fig)


def make_fig4_singularity_subtraction() -> None:
    """Two-panel plot: (a) Singularity subtraction G_k - G_0 smooth at r=0, (b) Wilton geometry on a flat triangle."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65), dpi=240, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # --- Panel (a): Singularity subtraction ---
    kappa = 0.25
    r = np.linspace(0.08, 4.0, 400)
    g0 = 1.0 / (4.0 * math.pi * r)
    gk = np.exp(-kappa * r) / (4.0 * math.pi * r)
    diff = (np.exp(-kappa * r) - 1.0) / (4.0 * math.pi * r)
    lim0 = -kappa / (4.0 * math.pi)

    ax1.plot(r, g0, color="#c0392b", linewidth=1.25 * BASE_LINE, label=r"$G_0(r) = \frac{1}{4\pi r}$ (singularen $\to \infty$)")
    ax1.plot(r, gk, color="#2471a3", linewidth=1.25 * BASE_LINE, linestyle="--", label=r"$G_\kappa(r) = \frac{e^{-\kappa r}}{4\pi r}$ (singularen $\to \infty$)")
    ax1.plot(r, diff, color="#1e8449", linewidth=1.45 * BASE_LINE, label=r"$G_\kappa(r) - G_0(r)$ (gladek in končen!)")
    ax1.plot([0.0], [lim0], "o", color="#1e8449", markersize=1.4 * BASE_DOT, markeredgecolor="white", markeredgewidth=0.5, zorder=5)
    ax1.annotate(rf"$\lim_{{r\to 0}} = -\frac{{\kappa}}{{4\pi}}$", xy=(0.04, lim0), xytext=(0.65, -0.055),
                 fontsize=8.6, color="#145a32",
                 arrowprops=dict(arrowstyle="->", color="#145a32", lw=0.8 * BASE_LINE))
    ax1.axhline(0.0, color="#888888", linewidth=0.55 * BASE_LINE)
    ax1.set_xlim(-0.08, 3.8)
    ax1.set_ylim(-0.08, 0.42)
    ax1.set_xlabel(r"Razdalja $r = |\mathbf{x} - \mathbf{y}|$ [$\mathrm{\AA}$]")
    ax1.set_ylabel(r"Vrednost jedra [$\mathrm{\AA}^{-1}$]")
    ax1.set_title(r"(a) Odštevanje singularnosti ($\kappa = 0.25\,\mathrm{\AA}^{-1}$)")
    ax1.grid(True, alpha=0.28, linewidth=0.5 * BASE_LINE)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # --- Panel (b): Wilton & Solid Angle geometric sketch ---
    ax2.set_xlim(-0.3, 3.1)
    ax2.set_ylim(-0.35, 2.35)
    ax2.set_aspect("equal")
    ax2.axis("off")

    # Skewed triangle in pseudo-3D perspective
    v0 = np.array([0.20, 0.15])
    v1 = np.array([2.65, 0.35])
    v2 = np.array([1.25, 1.05])
    ax2.add_patch(patches.Polygon(np.vstack([v0, v1, v2]), facecolor="#d6eaf8", edgecolor="#1f618d", linewidth=1.25 * BASE_LINE))
    ax2.text(v0[0] - 0.12, v0[1] - 0.14, r"$\mathbf{v}_0$", fontsize=8.8)
    ax2.text(v1[0] + 0.06, v1[1] - 0.12, r"$\mathbf{v}_1$", fontsize=8.8)
    ax2.text(v2[0] - 0.18, v2[1] + 0.04, r"$\mathbf{v}_2$", fontsize=8.8)

    # Projected point x_p and 3D point x above plane
    xp = np.array([1.35, 0.52])
    x3 = np.array([1.35, 1.92])
    ax2.plot(xp[0], xp[1], "o", color="#1f618d", markersize=1.1 * BASE_DOT)
    ax2.text(xp[0] + 0.08, xp[1] - 0.10, r"$\mathbf{x}_p$", fontsize=8.8, color="#1f618d")
    ax2.plot(x3[0], x3[1], "o", color="#c0392b", markersize=1.4 * BASE_DOT, zorder=6)
    ax2.text(x3[0] + 0.10, x3[1] + 0.04, r"$\mathbf{x}$", fontsize=9.5, color="#c0392b", fontweight="bold")

    # Perpendicular height d
    ax2.plot([xp[0], x3[0]], [xp[1], x3[1]], "--", color="#c0392b", linewidth=1.0 * BASE_LINE)
    ax2.text(1.42, 1.25, r"$d = (\mathbf{x}-\mathbf{v}_0)\cdot\mathbf{n}_j$", fontsize=8.4, color="#c0392b")

    # Rays from x to vertices (solid angle cone Omega!)
    for vk in (v0, v1, v2):
        ax2.plot([x3[0], vk[0]], [x3[1], vk[1]], ":", color="#5b2c6f", linewidth=0.85 * BASE_LINE)
    ax2.text(0.80, 1.48, r"Prostorski" + "\n" + r"kot $\Omega$", ha="center", fontsize=8.3, color="#5b2c6f")

    # Edge distance P0 to edge v0-v1
    foot = v0 + 0.46 * (v1 - v0)
    ax2.plot([xp[0], foot[0]], [xp[1], foot[1]], "-", color="#1e8449", linewidth=1.0 * BASE_LINE)
    ax2.text(1.00, 0.34, r"$P_{0,k}$", fontsize=8.4, color="#145a32")

    # Normal vector n_j
    ax2.annotate("", xy=(2.25, 1.15), xytext=(2.25, 0.48),
                 arrowprops=dict(arrowstyle="->", color="#1f618d", lw=1.15 * BASE_LINE))
    ax2.text(2.33, 0.90, r"$\mathbf{n}_j$", fontsize=9.2, color="#1f618d", fontweight="bold")

    ax2.text(1.40, -0.22, r"$K_0 = -\frac{\Omega}{4\pi}$,  $V_0 = \frac{1}{4\pi}\sum_{k=1}^{3}(P_{0,k}\ln\frac{R_+ + l_+}{R_- + l_-} - |d|\beta_k)$",
             ha="center", fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#fcfcfc", edgecolor="#d5d8dc", linewidth=0.7 * BASE_LINE))
    ax2.set_title(r"(b) Eksaktna analitična formula (Wilton + prostorski kot)", pad=4)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "fig_bem_singularity_subtraction.png", dpi=240)
    plt.close(fig)


def main() -> None:
    setup_style()
    make_fig0_conductor_vs_dielectric()
    make_fig_two_worlds()
    make_fig_flat_patch_half()
    make_fig1_domain_and_halfjump()
    make_fig2_matrix_structure()
    make_fig3_quadrature_1vs2()
    make_fig4_singularity_subtraction()
    print("Generated 7 pedagogical BEM diagrams in", IMG_DIR)


if __name__ == "__main__":
    main()
