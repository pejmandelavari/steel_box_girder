# app.py
# Trapezoidal Steel Box (Symmetric) – Staged Section + Staged Stresses
# + Cracked slab detection (based on N, Mx, My) + highlight tension zone on plots
# + Optional longitudinal slab rebar (top & bottom layers)
# + Run Analysis button + Excel + PDF downloads
#
# PDF report FIXED:
# - Matplotlib figures embedded via BytesIO + fig.canvas.draw() => images reliably appear in PDF
# - Removed Unicode from PDF tables/text (xbar/ybar/sigma) => no black squares
#
# Conventions (as requested):
# - Tension stress +, compression stress -
# - Axial N > 0 tension, N < 0 compression
# - +y up
# - Analysis +x is to the LEFT (internally). Drawing x shown to the RIGHT.
# - Mx > 0 => bottom in tension
# - My > 0 => LEFT side in tension
#
# IMPORTANT:
# - When cracked slab analysis is ON, any slab-concrete point (SL_) that falls in TENSION
#   is reported as NaN and marked "CRACKED" (because that concrete is removed from the section).
#
# Geometry assumptions (as requested):
# - Two top flanges identical; webs identical thickness.
# - Web is a rotated rectangle; no overlap with flanges (simplified, robust modeling).
# - Web top connection (corner) meets underside of top flange at x = ± s_tt/2 (mid-width axis of top flange).
# - User inputs web plate length Lw; app computes overall depth h (outer-to-outer).
# - Bottom clear gap g_b is outer web edge to bottom flange outer edge (weld clearance).
# - Exact symmetry enforced by mirroring right web polygon -> eliminates L/R drift for Mx-only.
#
# Run:
#   streamlit run app.py

import math
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Rectangle

# PDF (reportlab)
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch


# =============================
# Data structures
# =============================
@dataclass
class Plate:
    name: str
    A: float
    cx: float
    cy: float
    Ixx_c: float
    Iyy_c: float
    Ixy_c: float


# =============================
# Basic shapes
# =============================
def rect_plate(name: str, width: float, thickness: float, cx: float, cy: float) -> Plate:
    A = width * thickness
    Ixx_c = (width * thickness**3) / 12.0
    Iyy_c = (thickness * width**3) / 12.0
    Ixy_c = 0.0
    return Plate(name, A, cx, cy, Ixx_c, Iyy_c, Ixy_c)


def rebar_layer_plate(name: str, As: float, beff: float, y: float) -> Plate:
    """
    Uniformly distributed (smeared) longitudinal rebar over effective width beff
    as a very thin rectangle: width=beff, thickness=As/beff.
    """
    if As <= 0 or beff <= 0:
        return Plate(name, 0.0, 0.0, y, 0.0, 0.0, 0.0)
    t_eq = As / beff
    return rect_plate(name, width=beff, thickness=t_eq, cx=0.0, cy=y)


def combine_plates(plates: list[Plate]) -> dict:
    A = sum(p.A for p in plates)
    if A <= 0:
        raise ValueError("Total area is zero or negative.")

    xbar = sum(p.A * p.cx for p in plates) / A
    ybar = sum(p.A * p.cy for p in plates) / A

    Ixx = Iyy = Ixy = 0.0
    for p in plates:
        dx = p.cx - xbar
        dy = p.cy - ybar
        Ixx += p.Ixx_c + p.A * dy**2
        Iyy += p.Iyy_c + p.A * dx**2
        Ixy += p.Ixy_c + p.A * dx * dy

    if abs(xbar) < 1e-9:
        xbar = 0.0
    if Ixx > 0 and Iyy > 0:
        tol = 1e-12 * math.sqrt(Ixx * Iyy)
        if abs(Ixy) < tol:
            Ixy = 0.0

    return dict(A=A, xbar=xbar, ybar=ybar, Ixx=Ixx, Iyy=Iyy, Ixy=Ixy)


# =============================
# Polygon formulas (rotated webs)
# =============================
def polygon_area_centroid_I(poly):
    n = len(poly)
    if n < 3:
        return 0, 0, 0, 0, 0, 0

    A2 = 0.0
    Cx6 = 0.0
    Cy6 = 0.0
    Ixx12 = 0.0
    Iyy12 = 0.0
    Ixy24 = 0.0

    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        A2 += cross
        Cx6 += (x0 + x1) * cross
        Cy6 += (y0 + y1) * cross
        Ixx12 += (y0 * y0 + y0 * y1 + y1 * y1) * cross
        Iyy12 += (x0 * x0 + x0 * x1 + x1 * x1) * cross
        Ixy24 += (x0 * y1 + 2 * x0 * y0 + 2 * x1 * y1 + x1 * y0) * cross

    if abs(A2) < 1e-12:
        return 0, 0, 0, 0, 0, 0

    A = 0.5 * A2
    cx = Cx6 / (6.0 * A2)
    cy = Cy6 / (6.0 * A2)
    Ixx_o = Ixx12 / 12.0
    Iyy_o = Iyy12 / 12.0
    Ixy_o = Ixy24 / 24.0

    if A < 0:
        A = -A
        Ixx_o = -Ixx_o
        Iyy_o = -Iyy_o
        Ixy_o = -Ixy_o

    return A, cx, cy, Ixx_o, Iyy_o, Ixy_o


def shift_inertias_to_centroid(A, cx, cy, Ixx_o, Iyy_o, Ixy_o):
    Ixx_c = Ixx_o - A * cy * cy
    Iyy_c = Iyy_o - A * cx * cx
    Ixy_c = Ixy_o - A * cx * cy
    return Ixx_c, Iyy_c, Ixy_c


def plate_from_polygon(name: str, poly: list[tuple[float, float]]) -> Plate:
    A, cx, cy, Ixx_o, Iyy_o, Ixy_o = polygon_area_centroid_I(poly)
    if A <= 0:
        raise ValueError(f"Polygon area non-positive for {name}. Check geometry.")
    Ixx_c, Iyy_c, Ixy_c = shift_inertias_to_centroid(A, cx, cy, Ixx_o, Iyy_o, Ixy_o)
    return Plate(name, A, cx, cy, Ixx_c, Iyy_c, Ixy_c)


def web_polygon_from_corners(xb, yb, xt, yt, tw):
    dx = xt - xb
    dy = yt - yb
    L = math.hypot(dx, dy)
    if L < 1e-9:
        raise ValueError("Web length is near zero.")
    ux, uy = dx / L, dy / L
    nx, ny = -uy, ux  # left normal

    p1 = (xb, yb)
    p2 = (xt, yt)
    p3 = (xt + tw * nx, yt + tw * ny)
    p4 = (xb + tw * nx, yb + tw * ny)
    return [p1, p2, p3, p4]


# =============================
# Geometry builder (steel box)
# =============================
def build_steel_box_and_h(
    bb, tb, bt, tt, tw, s_tt, g_b, Lw,
):
    """
    Returns:
      plates_steel_box: steel plates of the box only (BF, TFs, webs)
      geom: dict with computed h and web polygons
    """
    if bb <= 2 * g_b + tw:
        raise ValueError("bb is too small for the given g_b and tw.")
    if min(bb, tb, bt, tt, tw, s_tt, Lw) <= 0:
        raise ValueError("All steel geometry inputs must be > 0.")

    x_outer_bottom = (bb / 2.0) - g_b
    xb = x_outer_bottom - tw
    xt = s_tt / 2.0

    dx = abs(xt - xb)
    if Lw <= dx:
        raise ValueError(f"Geometry impossible: Lw ({Lw:.1f}) must be > Dx ({dx:.1f}).")
    dy = math.sqrt(Lw * Lw - dx * dx)

    h = tb + dy + tt
    yb = tb
    yt = h - tt

    plates = [
        rect_plate("Bottom flange", bb, tb, cx=0.0, cy=tb / 2.0),
        rect_plate("Top flange (R)", bt, tt, cx=+s_tt / 2.0, cy=h - tt / 2.0),
        rect_plate("Top flange (L)", bt, tt, cx=-s_tt / 2.0, cy=h - tt / 2.0),
    ]

    polyR = web_polygon_from_corners(xb, yb, xt, yt, tw)
    webR = plate_from_polygon("Web (R)", polyR)

    polyL = [(-x, y) for (x, y) in polyR]
    A_test, *_ = polygon_area_centroid_I(polyL)
    if A_test <= 0:
        polyL = list(reversed(polyL))
    webL = plate_from_polygon("Web (L)", polyL)

    plates += [webR, webL]

    geom = dict(
        h=h,
        xb=xb, xt=xt,
        Lw=Lw, dx=dx, dy=dy,
        web_poly_R=polyR,
        web_poly_L=polyL,
    )
    return plates, geom


# =============================
# Slab mesh for cracked analysis + highlighting
# =============================
def slab_mesh(beff, ts, h, n_factor, Nx=40, Ny=8):
    if beff <= 0 or ts <= 0:
        return [], []
    dx = beff / Nx
    dy = ts / Ny
    f = 1.0 / n_factor

    plates = []
    cells = []
    for i in range(Nx):
        x0 = -beff / 2 + i * dx
        x1 = x0 + dx
        cx = 0.5 * (x0 + x1)
        for j in range(Ny):
            y0 = h + j * dy
            y1 = y0 + dy
            cy = 0.5 * (y0 + y1)

            A = dx * dy * f
            Ixx_c = (dx * dy**3) / 12.0 * f
            Iyy_c = (dy * dx**3) / 12.0 * f
            name = f"SLcell_{i}_{j}"
            plates.append(Plate(name, A, cx, cy, Ixx_c, Iyy_c, 0.0))
            cells.append(dict(name=name, x0=x0, x1=x1, y0=y0, y1=y1, cx=cx, cy=cy))
    return plates, cells


# =============================
# Stress calculations
# =============================
def to_N_and_Nmm(N_kN, M_kNm):
    return N_kN * 1e3, M_kNm * 1e6


def stress_at_point(
    N_N, Mx_Nmm, My_Nmm, props, x_draw, y_draw, x_axis_left=True
) -> float:
    A = props["A"]
    xbar = props["xbar"]
    ybar = props["ybar"]
    Ix = props["Ixx"]
    Iy = props["Iyy"]
    Ixy = props["Ixy"]

    if x_axis_left:
        x = -x_draw
        xbar = -xbar
        Ixy = -Ixy
    else:
        x = x_draw

    D = Ix * Iy - Ixy * Ixy
    if abs(D) < 1e-12:
        raise ValueError("Section inertia determinant is near zero (D≈0).")

    a = (Mx_Nmm * Iy - My_Nmm * Ixy) / D
    b = (My_Nmm * Ix - Mx_Nmm * Ixy) / D

    return (N_N / A) - a * (y_draw - ybar) + b * (x - xbar)


def neutral_axis_line(N_N, Mx_Nmm, My_Nmm, props, x_axis_left=True):
    Asec = props["A"]
    xbar = props["xbar"]
    ybar = props["ybar"]
    Ix = props["Ixx"]
    Iy = props["Iyy"]
    Ixy = props["Ixy"]

    if x_axis_left:
        xbar = -xbar
        Ixy = -Ixy

    D = Ix * Iy - Ixy * Ixy
    if abs(D) < 1e-12:
        return None

    a = (Mx_Nmm * Iy - My_Nmm * Ixy) / D
    b = (My_Nmm * Ix - Mx_Nmm * Ixy) / D

    Aline = -a
    Bline = b
    Cline = (N_N / Asec) + a * ybar - b * xbar
    return Aline, Bline, Cline


# =============================
# Cracked composite properties (keep only compressive concrete cells)
# =============================
def cracked_composite_properties(
    steel_plates: list[Plate],
    beff, ts, h,
    N_kN, Mx_kNm, My_kNm,
    n_factor,
    Nx=40, Ny=8,
    iters=4,
    x_axis_left=True
):
    slab_cells, cells_geom = slab_mesh(beff, ts, h, n_factor, Nx=Nx, Ny=Ny)
    if not slab_cells:
        props = combine_plates(steel_plates)
        return props, [], [], cells_geom

    N_N, Mx_Nmm = to_N_and_Nmm(N_kN, Mx_kNm)
    _, My_Nmm = to_N_and_Nmm(0.0, My_kNm)

    active = slab_cells[:]
    for _ in range(iters):
        props = combine_plates(steel_plates + active)
        new_active = []
        for cell in slab_cells:
            sig_eq = stress_at_point(N_N, Mx_Nmm, My_Nmm, props, cell.cx, cell.cy, x_axis_left=x_axis_left)
            sig_c = sig_eq / n_factor
            if sig_c < 0:
                new_active.append(cell)
        if len(new_active) == len(active):
            active = new_active
            break
        active = new_active

    final_props = combine_plates(steel_plates + active)
    active_names = set(p.name for p in active)
    tension_cells = [c for c in slab_cells if c.name not in active_names]
    return final_props, active, tension_cells, cells_geom


# =============================
# Stress points (engineering-useful extreme fibers)
# =============================
def build_stress_points(
    bb, tb, bt, tt, h, s_tt,
    beff, ts,
    include_slab_concrete: bool,
    include_slab_rebar: bool,
    As_top: float, As_bot: float,
    cover_top: float, cover_bot: float,
    include_web=False, geom=None,
):
    pts = {}

    # Bottom flange extreme fibers
    for x in (-bb / 2, +bb / 2):
        pts[f"BF_ext_bot_x{x:+.0f}"] = (x, 0.0)
        pts[f"BF_ext_top_x{x:+.0f}"] = (x, tb)

    # Top flanges extreme fibers
    for side, cx in (("R", +s_tt / 2), ("L", -s_tt / 2)):
        x1 = cx - bt / 2
        x2 = cx + bt / 2
        for x in (x1, x2):
            pts[f"TF{side}_ext_bot_x{x:+.0f}"] = (x, h - tt)
            pts[f"TF{side}_ext_top_x{x:+.0f}"] = (x, h)

    # Slab concrete extreme fibers
    if include_slab_concrete and beff > 0 and ts > 0:
        for x in (-beff / 2, +beff / 2):
            pts[f"SL_ext_bot_x{x:+.0f}"] = (x, h)
            pts[f"SL_ext_top_x{x:+.0f}"] = (x, h + ts)

    # Slab rebar points (outer edges)
    if include_slab_rebar and beff > 0 and ts > 0:
        y_top = h + ts - cover_top
        y_bot = h + cover_bot
        if As_top > 0:
            for x in (-beff / 2, +beff / 2):
                pts[f"RB_top_x{x:+.0f}"] = (x, y_top)
        if As_bot > 0:
            for x in (-beff / 2, +beff / 2):
                pts[f"RB_bot_x{x:+.0f}"] = (x, y_bot)

    # Optional web midpoints
    if include_web and geom is not None:
        y_mid = tb + 0.5 * ((h - tt) - tb)
        xb, xt = geom["xb"], geom["xt"]
        dy = (h - tt) - tb
        t = (y_mid - tb) / dy if abs(dy) > 1e-12 else 0.5
        x_mid_R = xb + t * (xt - xb)
        pts["WEB_mid_R"] = (x_mid_R, y_mid)
        pts["WEB_mid_L"] = (-x_mid_R, y_mid)

    return pts


def stage_point_table(
    stage_name, N_kN, Mx_kNm, My_kNm,
    props, pts_stage,
    concrete_divisor=None,
    x_axis_left=True,
    cracked_on=False,
):
    N_N, Mx_Nmm = to_N_and_Nmm(N_kN, Mx_kNm)
    _, My_Nmm = to_N_and_Nmm(0.0, My_kNm)

    rows = []
    for pname, (x, y) in pts_stage.items():
        sig_eq = stress_at_point(N_N, Mx_Nmm, My_Nmm, props, x, y, x_axis_left=x_axis_left)

        status = "ACTIVE"
        sig_out = sig_eq

        if pname.startswith("SL_") and concrete_divisor is not None and concrete_divisor > 0:
            sig_c = sig_eq / concrete_divisor
            if cracked_on and (sig_c > 0):
                sig_out = np.nan
                status = "CRACKED"
            else:
                sig_out = sig_c
        else:
            sig_out = sig_eq

        rows.append([stage_name, pname, x, y, sig_out, status])

    return pd.DataFrame(rows, columns=["Stage", "Point", "x (mm)", "y (mm)", "Stress (MPa)", "Status"])


def summarize_component(df_points: pd.DataFrame, prefixes: list[str]) -> dict:
    mask = df_points["Point"].apply(lambda s: any(str(s).startswith(p) for p in prefixes))
    sub = df_points.loc[mask].copy()
    sub = sub[np.isfinite(sub["Stress (MPa)"].values)]
    if sub.empty:
        return dict(min=np.nan, max=np.nan)
    return dict(min=float(sub["Stress (MPa)"].min()), max=float(sub["Stress (MPa)"].max()))


# =============================
# Plotting utilities
# =============================
def draw_axes_indicator(ax, xlim, ylim, x_axis_left=True):
    xmin, xmax = xlim
    ymin, ymax = ylim
    Lx = 0.12 * (xmax - xmin)
    Ly = 0.12 * (ymax - ymin)

    x0 = xmin + 0.12 * (xmax - xmin)
    y0 = ymin + 0.12 * (ymax - ymin)

    if x_axis_left:
        ax.annotate("", xy=(x0 - Lx, y0), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", linewidth=2))
        ax.text(x0 - Lx, y0, " +x", va="center", ha="right")
    else:
        ax.annotate("", xy=(x0 + Lx, y0), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", linewidth=2))
        ax.text(x0 + Lx, y0, " +x", va="center", ha="left")

    ax.annotate("", xy=(x0, y0 + Ly), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", linewidth=2))
    ax.text(x0, y0 + Ly, " +y", va="bottom", ha="center")


def plot_na(ax, Aline, Bline, Cline, xlim, ylim, label="NA (sigma=0)", x_axis_left=True):
    xmin, xmax = xlim
    ymin, ymax = ylim

    Ad = Aline
    Bd = (-Bline) if x_axis_left else Bline
    Cd = Cline

    pts = []
    if abs(Ad) > 1e-12:
        for x in (xmin, xmax):
            y = -(Bd * x + Cd) / Ad
            if ymin <= y <= ymax:
                pts.append((x, y))
    if abs(Bd) > 1e-12:
        for y in (ymin, ymax):
            x = -(Ad * y + Cd) / Bd
            if xmin <= x <= xmax:
                pts.append((x, y))

    if len(pts) >= 2:
        best = None
        best_d = -1
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx = pts[i][0] - pts[j][0]
                dy = pts[i][1] - pts[j][1]
                d = dx * dx + dy * dy
                if d > best_d:
                    best_d = d
                    best = (pts[i], pts[j])
        (x1, y1), (x2, y2) = best
        ax.plot([x1, x2], [y1, y2], linestyle="--", linewidth=2)
        ax.text(x1, y1, f" {label}", va="bottom", ha="left")


def plot_section(
    bb, tb, bt, tt, h, s_tt, beff, ts, geom,
    show_slab: bool, title: str,
    show_centroid: bool, xbar=None, ybar=None,
    show_na: bool = False, na_coeff=None,
    x_axis_left: bool = True,
    highlight_slab_tension: bool = False,
    slab_tension_cells: list[Plate] | None = None,
    slab_cells_geom: list[dict] | None = None,
):
    fig, ax = plt.subplots()

    bf = np.array([[-bb / 2, 0], [bb / 2, 0], [bb / 2, tb], [-bb / 2, tb], [-bb / 2, 0]])
    ax.plot(bf[:, 0], bf[:, 1], linewidth=2)

    for sgn in (+1, -1):
        cx = sgn * (s_tt / 2)
        tf = np.array([
            [cx - bt / 2, h - tt],
            [cx + bt / 2, h - tt],
            [cx + bt / 2, h],
            [cx - bt / 2, h],
            [cx - bt / 2, h - tt],
        ])
        ax.plot(tf[:, 0], tf[:, 1], linewidth=2)

    wR = np.array(geom["web_poly_R"] + [geom["web_poly_R"][0]])
    wL = np.array(geom["web_poly_L"] + [geom["web_poly_L"][0]])
    ax.plot(wR[:, 0], wR[:, 1], linewidth=2)
    ax.plot(wL[:, 0], wL[:, 1], linewidth=2)

    if show_slab and beff > 0 and ts > 0:
        slab = np.array([[-beff / 2, h], [beff / 2, h], [beff / 2, h + ts], [-beff / 2, h + ts], [-beff / 2, h]])
        ax.plot(slab[:, 0], slab[:, 1], linewidth=2)

    if show_slab and highlight_slab_tension and slab_tension_cells and slab_cells_geom:
        tension_names = set(p.name for p in slab_tension_cells)
        for c in slab_cells_geom:
            if c["name"] in tension_names:
                ax.add_patch(
                    Rectangle(
                        (c["x0"], c["y0"]),
                        c["x1"] - c["x0"],
                        c["y1"] - c["y0"],
                        fill=False,
                        hatch="///",
                        linewidth=0.0
                    )
                )
        ax.text(0.02, 0.98, "/// = slab in tension (cracked/ignored)",
                transform=ax.transAxes, va="top", ha="left")

    half_widths = [bb / 2, s_tt / 2 + bt / 2]
    if show_slab and beff > 0:
        half_widths.append(beff / 2)
    xmax = max(half_widths) * 1.25
    y_max = h + (ts if (show_slab and ts > 0) else 0) + 0.15 * h

    ax.set_xlim(-xmax, xmax)
    ax.set_ylim(-0.1 * h, y_max)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (mm)  [drawing axis]")
    ax.set_ylabel("y (mm)")
    ax.set_title(title)
    ax.grid(True, linewidth=0.5)

    if show_centroid and xbar is not None and ybar is not None:
        ax.plot([xbar], [ybar], marker="o", markersize=6)
        ax.text(xbar, ybar, "  C", va="center", ha="left")

    if show_na and na_coeff is not None:
        plot_na(ax, na_coeff[0], na_coeff[1], na_coeff[2], ax.get_xlim(), ax.get_ylim(),
                label="NA (sigma=0)", x_axis_left=x_axis_left)

    draw_axes_indicator(ax, ax.get_xlim(), ax.get_ylim(), x_axis_left=x_axis_left)
    return fig


# =============================
# PDF report generation (FIXED)
# =============================
def generate_pdf_report(df_sec, df_summary, df_total_points, figs, meta: dict) -> bytes:
    """
    Clean PDF layout:
      - Title/meta box
      - Nice tables (zebra rows, numeric formatting, column widths)
      - Figures embedded from memory (no temp files) with aspect preserved
      - Page breaks between major sections and each figure
    """
    def fmt_num(x, nd=3):
        try:
            if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
                return ""
            if isinstance(x, (int, np.integer)):
                return f"{x:d}"
            if isinstance(x, (float, np.floating)):
                if abs(x) >= 1e9:
                    return f"{x:,.3e}"
                return f"{x:,.{nd}f}"
            return str(x)
        except Exception:
            return str(x)

    def df_to_table_data(df: pd.DataFrame, nd=3, max_rows=999):
        df2 = df.copy()
        if len(df2) > max_rows:
            df2 = df2.head(max_rows)
        out = [list(df2.columns)]
        for row in df2.itertuples(index=False):
            out.append([fmt_num(v, nd=nd) for v in row])
        return out

    def styled_table(data, col_widths=None, header_bg=colors.HexColor("#e9ecef")):
        t = Table(data, colWidths=col_widths, repeatRows=1)
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("BACKGROUND", (0, 0), (-1, 0), header_bg),
            ("ALIGN", (0, 0), (-1, 0), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        for r in range(1, len(data)):
            if r % 2 == 0:
                t.setStyle(TableStyle([("BACKGROUND", (0, r), (-1, r), colors.whitesmoke)]))
        return t

    def fig_to_rl_image(fig, max_w_pt, max_h_pt):
        bio = BytesIO()
        fig.canvas.draw()  # IMPORTANT: ensure it's rendered (prevents blank images)
        fig.savefig(bio, format="png", dpi=220, bbox_inches="tight")
        bio.seek(0)

        w_in, h_in = fig.get_size_inches()
        if w_in <= 0 or h_in <= 0:
            w_in, h_in = 6.0, 4.0

        w_pt = w_in * 72.0
        h_pt = h_in * 72.0

        scale = min(max_w_pt / w_pt, max_h_pt / h_pt, 1.0)
        return Image(bio, width=w_pt * scale, height=h_pt * scale)

    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        title="Staged Stress Report"
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="H1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=16, spaceAfter=10))
    styles.add(ParagraphStyle(name="H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=10, spaceAfter=6))
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=9, leading=11, spaceAfter=4))
    styles.add(ParagraphStyle(
        name="MetaBox", parent=styles["BodyText"],
        fontSize=9, leading=12,
        backColor=colors.HexColor("#f6f7f9"),
        borderPadding=6, spaceBefore=6, spaceAfter=10
    ))

    page_w, page_h = letter
    usable_w = page_w - doc.leftMargin - doc.rightMargin
    usable_h = page_h - doc.topMargin - doc.bottomMargin

    elements = []
    elements.append(Paragraph("Steel Box Girder - Staged Stress Report", styles["H1"]))
    elements.append(Paragraph("DL1: steel-only, DL2: composite long-term, LL+IM: composite short-term", styles["Small"]))

    meta_lines = [
        f"<b>Computed overall depth</b> h = {meta.get('h', float('nan')):.1f} mm",
        f"<b>n (short-term)</b> = {meta.get('n', float('nan')):.3g}",
        f"<b>Long-term factor</b> = {meta.get('n_lt', float('nan')):.3g}",
        f"<b>Cracked slab analysis</b> = {bool(meta.get('cracked_on', False))}",
        "<b>Sign convention</b>: tension +, compression -; N>0 tension; +y up; +x left; Mx>0 bottom tension; My>0 left tension",
        "<b>Concrete reporting (cracked ON)</b>: SL_ points in tension are blank/CRACKED (ignored in section).",
    ]
    elements.append(Paragraph("<br/>".join(meta_lines), styles["MetaBox"]))
    elements.append(Spacer(1, 6))

    # 1) Section properties
    elements.append(Paragraph("1) Section Properties", styles["H2"]))
    sec_data = df_to_table_data(df_sec, nd=3, max_rows=50)
    sec_colw = [usable_w * 0.34, usable_w * 0.11, usable_w * 0.10, usable_w * 0.10,
                usable_w * 0.12, usable_w * 0.12, usable_w * 0.11]
    elements.append(styled_table(sec_data, col_widths=sec_colw))
    elements.append(Spacer(1, 10))

    # 2) Summary
    elements.append(Paragraph("2) Extreme-Fiber Stress Summary (Total / Accumulated)", styles["H2"]))
    sum_data = df_to_table_data(df_summary, nd=3, max_rows=50)
    sum_colw = [usable_w * 0.55, usable_w * 0.225, usable_w * 0.225]
    elements.append(styled_table(sum_data, col_widths=sum_colw))
    elements.append(PageBreak())

    # 3) Total point stresses
    elements.append(Paragraph("3) Extreme-Fiber Point Stresses (Total / Accumulated)", styles["H2"]))
    pt_data = df_to_table_data(df_total_points, nd=3, max_rows=250)
    pt_colw = [usable_w * 0.65, usable_w * 0.35] if df_total_points.shape[1] == 2 else None
    elements.append(styled_table(pt_data, col_widths=pt_colw))
    elements.append(PageBreak())

    # 4) Figures
    elements.append(Paragraph("4) Section Figures", styles["H2"]))
    elements.append(Paragraph("Centroid (C) and neutral axis (NA) are shown. Cracked slab (tension) is hatched (///).", styles["Small"]))
    elements.append(Spacer(1, 6))

    max_img_w = usable_w
    max_img_h = usable_h - 1.4 * inch

    for i, fig in enumerate(figs, 1):
        elements.append(Paragraph(f"Stage {i} - Section View", styles["H2"]))
        elements.append(fig_to_rl_image(fig, max_img_w, max_img_h))
        if i < len(figs):
            elements.append(PageBreak())

    doc.build(elements)
    return buf.getvalue()


# =============================
# Streamlit App
# =============================
st.set_page_config(page_title="Steel Box - Staged Stress", layout="wide")
st.title("Trapezoidal Steel Box - Staged Section + Staged Stresses (cracked slab highlighting)")

x_axis_left = True

st.info(
    "Conventions: tension +, compression -; N>0 tension; +y up; +x left; "
    "Mx>0 bottom tension; My>0 left tension.\n"
    "If cracked slab is ON, tensile concrete is removed from the section. "
    "Any SL_ point in tension is marked CRACKED and reported as blank/NaN in PDF & tables."
)

with st.sidebar:
    st.header("Steel box geometry (mm)")
    bb = st.number_input("Bottom flange width bb", min_value=100.0, value=3000.0, step=10.0)
    tb = st.number_input("Bottom flange thickness tb", min_value=5.0, value=30.0, step=1.0)

    bt = st.number_input("Top flange width (each) bt", min_value=50.0, value=600.0, step=10.0)
    tt = st.number_input("Top flange thickness tt", min_value=5.0, value=30.0, step=1.0)

    tw = st.number_input("Web thickness tw", min_value=5.0, value=15.0, step=1.0)
    Lw = st.number_input("Web plate length Lw", min_value=50.0, value=2000.0, step=10.0)

    s_tt = st.number_input("Top flanges c/c distance s_tt", min_value=1.0, value=3000.0, step=10.0)
    g_b = st.number_input("Bottom clear gap g_b (edge-to-edge)", min_value=0.0, value=15.0, step=1.0)

    st.header("Concrete slab (mm)")
    beff = st.number_input("Effective slab width beff", min_value=0.0, value=3200.0, step=10.0)
    ts = st.number_input("Slab thickness ts", min_value=0.0, value=250.0, step=5.0)

    st.header("Modular ratio")
    n = st.number_input("n = Es/Ec (short-term)", min_value=1.0, value=8.0, step=0.1)
    use_3n = st.checkbox("Use 3n for long-term (DL2)", value=True)

    st.header("Composite behavior options")
    cracked_on = st.checkbox("Use cracked slab analysis (remove tension concrete)", value=True)
    mesh_Nx = st.slider("Slab mesh Nx (width)", min_value=10, max_value=80, value=40, step=5)
    mesh_Ny = st.slider("Slab mesh Ny (thickness)", min_value=4, max_value=20, value=8, step=1)
    highlight_cracked_slab = st.checkbox("Highlight slab tension (cracked) zone", value=True)

    st.header("Slab longitudinal rebar (optional)")
    use_slab_rebar = st.checkbox("Include slab longitudinal rebar in section (steel)", value=False)
    As_top = st.number_input("As_top in beff (mm^2) - top layer", min_value=0.0, value=0.0, step=100.0)
    As_bot = st.number_input("As_bot in beff (mm^2) - bottom layer", min_value=0.0, value=0.0, step=100.0)
    cover_top = st.number_input("Top layer centroid cover from slab top (mm)", min_value=0.0, value=60.0, step=5.0)
    cover_bot = st.number_input("Bottom layer centroid cover from slab bottom (mm)", min_value=0.0, value=60.0, step=5.0)

    st.header("Report options")
    include_web = st.checkbox("Include web stress points (optional)", value=False)

    st.header("Plot options")
    show_centroid = st.checkbox("Show centroid (C)", value=True)
    show_na = st.checkbox("Show neutral axis NA (sigma=0) from entered loads", value=True)

with st.form("analysis_form"):
    st.subheader("Loads per stage - Enter N, Mx, My (kN, kN.m)")
    st.caption("N: tension +, compression -")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Stage 1 - DL1 (Steel only)**")
        N1 = st.number_input("N1 (kN)", value=0.0, step=10.0, key="N1")
        Mx1 = st.number_input("Mx1 (kN.m)", value=0.0, step=10.0, key="Mx1")
        My1 = st.number_input("My1 (kN.m)", value=0.0, step=10.0, key="My1")

    with c2:
        st.markdown("**Stage 2 - DL2 (Composite LT)**")
        N2 = st.number_input("N2 (kN)", value=0.0, step=10.0, key="N2")
        Mx2 = st.number_input("Mx2 (kN.m)", value=0.0, step=10.0, key="Mx2")
        My2 = st.number_input("My2 (kN.m)", value=0.0, step=10.0, key="My2")

    with c3:
        st.markdown("**Stage 3 - LL+IM (Composite ST)**")
        N3 = st.number_input("N3 (kN)", value=0.0, step=10.0, key="N3")
        Mx3 = st.number_input("Mx3 (kN.m)", value=0.0, step=10.0, key="Mx3")
        My3 = st.number_input("My3 (kN.m)", value=0.0, step=10.0, key="My3")

    run_analysis = st.form_submit_button("🚀 Run Analysis")


if run_analysis:
    try:
        steel_box_plates, geom = build_steel_box_and_h(bb, tb, bt, tt, tw, s_tt, g_b, Lw)
        h = geom["h"]

        # Optional rebar plates
        rebar_plates = []
        if use_slab_rebar and beff > 0 and ts > 0 and (As_top > 0 or As_bot > 0):
            y_top = h + ts - cover_top
            y_bot = h + cover_bot
            if As_top > 0:
                rebar_plates.append(rebar_layer_plate("Slab rebar (top)", As_top, beff, y_top))
            if As_bot > 0:
                rebar_plates.append(rebar_layer_plate("Slab rebar (bot)", As_bot, beff, y_bot))

        props1 = combine_plates(steel_box_plates)
        n_lt = 3.0 * n if use_3n else n

        # Stage 2
        tension2, cells2 = [], []
        if beff > 0 and ts > 0:
            if cracked_on:
                props2, _, tension2, cells2 = cracked_composite_properties(
                    steel_plates=steel_box_plates + rebar_plates,
                    beff=beff, ts=ts, h=h,
                    N_kN=N2, Mx_kNm=Mx2, My_kNm=My2,
                    n_factor=n_lt,
                    Nx=mesh_Nx, Ny=mesh_Ny,
                    iters=4,
                    x_axis_left=x_axis_left
                )
            else:
                slab_phys = rect_plate("Concrete slab (phys)", beff, ts, cx=0.0, cy=h + ts / 2.0)
                f = 1.0 / n_lt
                slab_tr = Plate("Concrete slab (tr)", slab_phys.A * f, slab_phys.cx, slab_phys.cy,
                                slab_phys.Ixx_c * f, slab_phys.Iyy_c * f, 0.0)
                props2 = combine_plates(steel_box_plates + rebar_plates + [slab_tr])
        else:
            props2 = combine_plates(steel_box_plates + rebar_plates)

        # Stage 3
        tension3, cells3 = [], []
        if beff > 0 and ts > 0:
            if cracked_on:
                props3, _, tension3, cells3 = cracked_composite_properties(
                    steel_plates=steel_box_plates + rebar_plates,
                    beff=beff, ts=ts, h=h,
                    N_kN=N3, Mx_kNm=Mx3, My_kNm=My3,
                    n_factor=n,
                    Nx=mesh_Nx, Ny=mesh_Ny,
                    iters=4,
                    x_axis_left=x_axis_left
                )
            else:
                slab_phys = rect_plate("Concrete slab (phys)", beff, ts, cx=0.0, cy=h + ts / 2.0)
                f = 1.0 / n
                slab_tr = Plate("Concrete slab (tr)", slab_phys.A * f, slab_phys.cx, slab_phys.cy,
                                slab_phys.Ixx_c * f, slab_phys.Iyy_c * f, 0.0)
                props3 = combine_plates(steel_box_plates + rebar_plates + [slab_tr])
        else:
            props3 = combine_plates(steel_box_plates + rebar_plates)

        # NA
        def na_for(NkN, MxkNm, MykNm, props):
            NN, Mx = to_N_and_Nmm(NkN, MxkNm)
            _, My = to_N_and_Nmm(0.0, MykNm)
            return neutral_axis_line(NN, Mx, My, props, x_axis_left=x_axis_left)

        na1 = na_for(N1, Mx1, My1, props1)
        na2 = na_for(N2, Mx2, My2, props2)
        na3 = na_for(N3, Mx3, My3, props3)

        # Points
        pts1 = build_stress_points(
            bb, tb, bt, tt, h, s_tt, beff, ts,
            include_slab_concrete=False,
            include_slab_rebar=False,
            As_top=0.0, As_bot=0.0,
            cover_top=cover_top, cover_bot=cover_bot,
            include_web=include_web, geom=geom
        )

        include_slab_conc = (beff > 0 and ts > 0)
        include_rebar = bool(use_slab_rebar and (As_top > 0 or As_bot > 0) and beff > 0 and ts > 0)

        pts2 = build_stress_points(
            bb, tb, bt, tt, h, s_tt, beff, ts,
            include_slab_concrete=include_slab_conc,
            include_slab_rebar=include_rebar,
            As_top=As_top if use_slab_rebar else 0.0,
            As_bot=As_bot if use_slab_rebar else 0.0,
            cover_top=cover_top, cover_bot=cover_bot,
            include_web=include_web, geom=geom
        )
        pts3 = build_stress_points(
            bb, tb, bt, tt, h, s_tt, beff, ts,
            include_slab_concrete=include_slab_conc,
            include_slab_rebar=include_rebar,
            As_top=As_top if use_slab_rebar else 0.0,
            As_bot=As_bot if use_slab_rebar else 0.0,
            cover_top=cover_top, cover_bot=cover_bot,
            include_web=include_web, geom=geom
        )

        # Tables
        df1 = stage_point_table("Stage 1 (DL1 steel)", N1, Mx1, My1, props1, pts1, concrete_divisor=None, cracked_on=False)
        df2 = stage_point_table(f"Stage 2 (DL2 /{n_lt:g})", N2, Mx2, My2, props2, pts2, concrete_divisor=n_lt, cracked_on=cracked_on)
        df3 = stage_point_table(f"Stage 3 (LL+IM /{n:g})", N3, Mx3, My3, props3, pts3, concrete_divisor=n, cracked_on=cracked_on)

        df_cat = pd.concat([df1.assign(StageKey="S1"), df2.assign(StageKey="S2"), df3.assign(StageKey="S3")], ignore_index=True)

        pivot = df_cat.pivot_table(
            index=["Point", "x (mm)", "y (mm)"],
            columns="StageKey",
            values="Stress (MPa)",
            aggfunc="first"
        ).reset_index()

        for col in ["S1", "S2", "S3"]:
            if col not in pivot.columns:
                pivot[col] = np.nan

        pivot.rename(columns={"S1": "Stress_1 (MPa)", "S2": "Stress_2 (MPa)", "S3": "Stress_3 (MPa)"}, inplace=True)

        def is_slab_conc_point(p): return str(p).startswith("SL_")

        pivot["Total (MPa)"] = np.where(
            pivot["Point"].apply(is_slab_conc_point),
            pivot["Stress_2 (MPa)"].fillna(0) + pivot["Stress_3 (MPa)"].fillna(0),
            pivot["Stress_1 (MPa)"].fillna(0) + pivot["Stress_2 (MPa)"].fillna(0) + pivot["Stress_3 (MPa)"].fillna(0)
        )

        df_all = pivot[["Point", "x (mm)", "y (mm)", "Stress_1 (MPa)", "Stress_2 (MPa)", "Stress_3 (MPa)", "Total (MPa)"]]

        # Section props (ASCII columns => no black squares)
        df_sec = pd.DataFrame([
            ["Stage 1: DL1 (Steel only)", props1["A"], props1["xbar"], props1["ybar"], props1["Ixx"], props1["Iyy"], props1["Ixy"]],
            [f"Stage 2: DL2 (Composite, /{n_lt:g})" + (" (cracked)" if cracked_on else ""), props2["A"], props2["xbar"], props2["ybar"], props2["Ixx"], props2["Iyy"], props2["Ixy"]],
            [f"Stage 3: LL+IM (Composite, /{n:g})" + (" (cracked)" if cracked_on else ""), props3["A"], props3["xbar"], props3["ybar"], props3["Ixx"], props3["Iyy"], props3["Ixy"]],
        ], columns=["Stage", "A (mm^2)", "xbar (mm)", "ybar (mm)", "Ix (mm^4)", "Iy (mm^4)", "Ixy (mm^4)"])

        # Summary
        df_total_points = df_all[["Point", "Total (MPa)"]].rename(columns={"Total (MPa)": "Stress (MPa)"})

        sum_BF = summarize_component(df_total_points, ["BF_"])
        sum_TF = summarize_component(df_total_points, ["TF"])
        sum_SL = summarize_component(df_total_points, ["SL_"])
        sum_RB = summarize_component(df_total_points, ["RB_"])
        sum_WEB = summarize_component(df_total_points, ["WEB_"]) if include_web else dict(min=np.nan, max=np.nan)

        sum_rows = [
            ["Bottom flange (steel)", sum_BF["min"], sum_BF["max"]],
            ["Top flanges (steel)", sum_TF["min"], sum_TF["max"]],
        ]
        if beff > 0 and ts > 0:
            sum_rows.append(["Concrete slab (concrete)", sum_SL["min"], sum_SL["max"]])
        if use_slab_rebar and (As_top > 0 or As_bot > 0):
            sum_rows.append(["Slab rebar (steel)", sum_RB["min"], sum_RB["max"]])
        if include_web:
            sum_rows.append(["Web points (steel) - optional", sum_WEB["min"], sum_WEB["max"]])

        sum_df = pd.DataFrame(sum_rows, columns=["Component", "Min stress (MPa)", "Max stress (MPa)"])

        # Plots
        fig1 = plot_section(
            bb, tb, bt, tt, geom["h"], s_tt, beff, ts, geom,
            show_slab=False,
            title="Stage 1 - Steel box only",
            show_centroid=show_centroid, xbar=props1["xbar"], ybar=props1["ybar"],
            show_na=show_na, na_coeff=na1,
            x_axis_left=x_axis_left,
        )

        fig2 = plot_section(
            bb, tb, bt, tt, geom["h"], s_tt, beff, ts, geom,
            show_slab=(beff > 0 and ts > 0),
            title=f"Stage 2 - Composite (Long-term), transformed with {n_lt:g}" + (" (cracked)" if cracked_on else ""),
            show_centroid=show_centroid, xbar=props2["xbar"], ybar=props2["ybar"],
            show_na=show_na, na_coeff=na2,
            x_axis_left=x_axis_left,
            highlight_slab_tension=(highlight_cracked_slab and cracked_on),
            slab_tension_cells=tension2,
            slab_cells_geom=cells2
        )

        fig3 = plot_section(
            bb, tb, bt, tt, geom["h"], s_tt, beff, ts, geom,
            show_slab=(beff > 0 and ts > 0),
            title=f"Stage 3 - Composite (Short-term), transformed with {n:g}" + (" (cracked)" if cracked_on else ""),
            show_centroid=show_centroid, xbar=props3["xbar"], ybar=props3["ybar"],
            show_na=show_na, na_coeff=na3,
            x_axis_left=x_axis_left,
            highlight_slab_tension=(highlight_cracked_slab and cracked_on),
            slab_tension_cells=tension3,
            slab_cells_geom=cells3
        )

        st.session_state["results"] = dict(
            h=h, n=n, n_lt=n_lt, cracked_on=cracked_on,
            df_sec=df_sec, df1=df1, df2=df2, df3=df3, df_all=df_all, sum_df=sum_df,
            figs=(fig1, fig2, fig3),
        )

        st.success("Analysis complete. Scroll down for results and downloads.")

    except Exception as e:
        st.session_state.pop("results", None)
        st.error(f"Error / infeasible inputs: {e}")
        st.info(
            "Check geometry:\n"
            "- bb > 2*g_b + tw\n"
            "- Lw > Dx where Dx = |(s_tt/2) - ((bb/2 - g_b) - tw)|\n"
            "Also check slab/rebar inputs if enabled."
        )

# ----- Display results -----
res = st.session_state.get("results", None)
if res is None:
    st.warning("Set inputs and click **Run Analysis**.")
else:
    h = res["h"]
    n = res["n"]
    n_lt = res["n_lt"]
    cracked_on = res["cracked_on"]
    df_sec = res["df_sec"]
    df1 = res["df1"]
    df2 = res["df2"]
    df3 = res["df3"]
    df_all = res["df_all"]
    sum_df = res["sum_df"]
    fig1, fig2, fig3 = res["figs"]

    st.subheader("Computed geometry")
    gcol1, gcol2, gcol3 = st.columns(3)
    with gcol1:
        st.metric("Overall depth h (mm)", f"{h:.1f}")
    with gcol2:
        st.metric("n (short-term)", f"{n:.3g}")
    with gcol3:
        st.metric("Long-term factor", f"{n_lt:.3g}")

    st.subheader("Section properties per stage")
    st.dataframe(df_sec, use_container_width=True)

    st.subheader("Total stress summary (Accumulated)")
    st.dataframe(sum_df, use_container_width=True)

    st.subheader("Extreme-fiber point stresses (MPa)")
    tabA, tabB, tabC, tabD = st.tabs(["Stage 1", "Stage 2", "Stage 3", "TOTAL (Accumulated)"])
    with tabA:
        st.dataframe(df1.sort_values("Point"), use_container_width=True)
    with tabB:
        st.dataframe(df2.sort_values("Point"), use_container_width=True)
    with tabC:
        st.dataframe(df3.sort_values("Point"), use_container_width=True)
    with tabD:
        st.dataframe(df_all.sort_values("Point"), use_container_width=True)

    st.subheader("Section plots (physical) with centroid and NA")
    ptab1, ptab2, ptab3 = st.tabs(["Stage 1 (Steel)", "Stage 2 (Composite LT)", "Stage 3 (Composite ST)"])
    with ptab1:
        st.pyplot(fig1, clear_figure=False)  # IMPORTANT: do not clear => PDF images work
    with ptab2:
        st.pyplot(fig2, clear_figure=False)
    with ptab3:
        st.pyplot(fig3, clear_figure=False)

    # ---------- Downloads ----------
    st.subheader("Downloads")

    # Excel
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df_sec.to_excel(writer, sheet_name="Section Props", index=False)
        df1.to_excel(writer, sheet_name="Stage1", index=False)
        df2.to_excel(writer, sheet_name="Stage2", index=False)
        df3.to_excel(writer, sheet_name="Stage3", index=False)
        df_all.to_excel(writer, sheet_name="Total", index=False)
        sum_df.to_excel(writer, sheet_name="Total Summary", index=False)

    cex, cpdf = st.columns(2)
    with cex:
        st.download_button(
            "⬇️ Download results (Excel)",
            data=out.getvalue(),
            file_name="staged_stress_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    # PDF
    df_total_for_pdf = df_all[["Point", "Total (MPa)"]].copy()
    meta = {"h": h, "n": n, "n_lt": n_lt, "cracked_on": cracked_on}
    pdf_bytes = generate_pdf_report(df_sec, sum_df, df_total_for_pdf, [fig1, fig2, fig3], meta)

    with cpdf:
        st.download_button(
            "📄 Download report (PDF)",
            data=pdf_bytes,
            file_name="staged_stress_report.pdf",
            mime="application/pdf"
        )
