"""Shared Human Genetics-compliant plotting style.

Three-colour palette: primary #23364D, accent #9E2A2B, neutral grey #8A8F98 (light fill #E9ECEF).
All text is pure black (#000000). Series are redundantly encoded with marker shape and line style
(no legend boxes, no 3D, no stacked bar charts). Sub-panel labels are lowercase bold a, b, c.
Physical figure width is fixed at 174 mm (HG large-journal width), RGB, 600 dpi.
All superscripts/subscripts use matplotlib mathtext to guarantee glyph availability across platforms.

When environment variable HG_FIG_AUDIT is set to '1', save_figure audits text artists for
bounding-box overlaps with other text artists and for canvas overflow.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
from PIL import Image

C_PRIMARY = '#23364D'
C_ACCENT = '#9E2A2B'
C_GREY = '#8A8F98'
C_GREY_LIGHT = '#E9ECEF'
C_RULE = '#D8DCE1'
C_BLACK = '#000000'

FULL_WIDTH_IN = 174.0 / 25.4


def apply_rcparams() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Liberation Sans', 'Arial', 'Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8.0,
        'text.color': C_BLACK,
        'axes.labelcolor': C_BLACK,
        'axes.edgecolor': C_BLACK,
        'xtick.color': C_BLACK,
        'ytick.color': C_BLACK,
        'xtick.labelsize': 7.8,
        'ytick.labelsize': 7.8,
        'axes.labelsize': 8.4,
        'legend.fontsize': 8.0,
        'axes.linewidth': 0.75,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.size': 2.8,
        'ytick.major.size': 2.8,
        'xtick.major.pad': 3.0,
        'ytick.major.pad': 3.0,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'mathtext.fontset': 'dejavusans',
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
    })


def clean_ax(ax, grid_axis: str | None = None) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(C_BLACK)
        ax.spines[side].set_linewidth(0.75)
    ax.tick_params(direction='out', colors=C_BLACK)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color='#EEF0F3', linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, label: str, x: float = -0.13, y: float = 1.04) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11.5, fontweight='bold',
            color=C_BLACK, ha='left', va='bottom', zorder=20)


def sci_math(x: float, digits: int = 1, with_p: bool = False) -> str:
    """Return mathtext string, e.g. '$4.6 \\times 10^{-5}$' or '$P = 4.65 \\times 10^{-5}$'."""
    prefix = 'P = ' if with_p else ''
    if x <= 0 or x < 1e-300:
        return f'${prefix}< 1 \\times 10^{{-300}}$'
    exp = int(f'{x:.{digits}e}'.split('e')[1])
    mant = x / (10 ** exp)
    if with_p:
        return f'${prefix} {mant:.{digits}f} \\times 10^{{{exp}}}$'
    return f'${mant:.{digits}f} \\times 10^{{{exp}}}$'


def q_math(q: float) -> str:
    """Return mathtext-ready numeric string for BH q values (unitless), matching text/Table 1 precision."""
    if q <= 0 or q < 1e-300:
        return r'$<10^{-300}$'
    if q >= 0.01:
        return f'{q:.3f}'
    if q >= 0.001:
        return f'{q:.4f}'
    exp = int(f'{q:.2e}'.split('e')[1])
    mant = q / (10 ** exp)
    if mant >= 9.995:
        mant /= 10.0
        exp += 1
    return f'${mant:.2f} \\times 10^{{{exp}}}$'


def blended_xfig_ydata(ax):
    """Transform with x in figure fraction and y in ax data coordinates."""
    return blended_transform_factory(ax.figure.transFigure, ax.transData)


def draw_col_text(ax, y_data: float, x_fig: float, text: str, *, bold: bool = False,
                  ha: str = 'left', size: float = 7.6):
    """Place right-hand table text aligned to figure-x and data-y."""
    return ax.text(x_fig, y_data, text, transform=blended_xfig_ydata(ax),
                   fontsize=size, fontweight='bold' if bold else 'normal',
                   color=C_BLACK, ha=ha, va='center', zorder=15)


def add_fig_hline(fig, y_fig: float, x0: float, x1: float, color: str = C_RULE, lw: float = 0.5) -> None:
    """Draw a horizontal rule in figure-fraction coordinates."""
    fig.add_artist(Line2D([x0, x1], [y_fig, y_fig], transform=fig.transFigure,
                          color=color, lw=lw, zorder=0.5))


def draw_row_rules(ax, boundary_ys, *, x0: float, x1: float = 0.99,
                   header_boundary_y: float | None = None) -> None:
    """Draw subtle horizontal hairlines for an integrated right-hand table.

    Binds y positions to ax.transData via a blended (figure-x, data-y) transform so
    rules always stay aligned with data rows regardless of set_ylim call order.
    """
    trans = blended_xfig_ydata(ax)
    for yb in boundary_ys:
        ln = Line2D([x0, x1], [float(yb), float(yb)], transform=trans,
                    color='#EAECEF', lw=0.55, zorder=0.5, clip_on=False)
        ax.figure.add_artist(ln)
    if header_boundary_y is not None:
        ln = Line2D([x0, x1], [float(header_boundary_y), float(header_boundary_y)], transform=trans,
                    color='#AEB6C0', lw=0.75, zorder=0.5, clip_on=False)
        ax.figure.add_artist(ln)


def _audit_text_artists(fig, stem: str) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []          # (bbox, origin, text, check_spine)
    seen = set()

    def _add(txt_obj, origin: str, check_spine: bool):
        s = txt_obj.get_text()
        if not s or not s.strip() or not txt_obj.get_visible():
            return
        key = id(txt_obj)
        if key in seen:
            return
        seen.add(key)
        try:
            bb = txt_obj.get_window_extent(renderer=renderer)
        except Exception:
            return
        if bb.width <= 0 or bb.height <= 0:
            return
        items.append((bb, origin, s.replace('\n', ' / '), check_spine))

    for t in fig.texts:
        _add(t, 'fig', True)
    spines_bottom = []
    for ax in fig.axes:
        if ax.axison and ax.spines['bottom'].get_visible():
            bb = ax.get_window_extent(renderer)
            spines_bottom.append((bb.x0, bb.x1, bb.y0))
        for t in ax.texts:
            _add(t, f'ax{ax.axes.get_facecolor()}' if False else 'ax', True)
        if ax.axison:
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                _add(t, 'tick', False)
            for t in (ax.xaxis.label, ax.yaxis.label, ax.title):
                _add(t, 'axis-label', False)

    tol = 3.0
    for bb, origin, s, _ in items:
        if bb.x0 < fb.x0 - tol or bb.y0 < fb.y0 - tol or bb.x1 > fb.x1 + tol or bb.y1 > fb.y1 + tol:
            print(f'[FIG-AUDIT OVERFLOW] {stem}: "{s[:70]}" bbox=({bb.x0:.0f},{bb.y0:.0f},{bb.x1:.0f},{bb.y1:.0f}) vs fig ({fb.width:.0f}x{fb.height:.0f})')

    for bb, origin, s, cs in items:
        if not cs:
            continue
        for (sx0, sx1, sy) in spines_bottom:
            if min(bb.x1, sx1) - max(bb.x0, sx0) > 3 and bb.y0 < sy - 0.5 and (sy - bb.y0) < 10:
                print(f'[FIG-AUDIT AXIS-STRADDLE] {stem}: "{s[:60]}" crosses bottom spine at y={sy:.1f} (text bottom {bb.y0:.1f})')
            if min(bb.x1, sx1) - max(bb.x0, sx0) > 3 and 0 <= (bb.y0 - sy) < 0.5:
                print(f'[FIG-AUDIT AXIS-TOUCH] {stem}: "{s[:60]}" sits directly on bottom spine')

    pad = 2.0
    for i in range(len(items)):
        b1, _, s1, _ = items[i]
        for j in range(i + 1, len(items)):
            b2, _, s2, _ = items[j]
            ix = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            iy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ix > pad and iy > pad:
                print(f'[FIG-AUDIT OVERLAP] {stem}: "{s1[:45]}" <> "{s2[:45]}" (overlap {ix:.0f}x{iy:.0f}px)')


def save_figure(fig, out_dir: Path | str, stem: str, dpi: int = 600) -> tuple[Path, Path]:
    """Save fixed-physical-size figure as RGB LZW TIFF (submission) and RGB PNG (manuscript/ESM)."""
    if os.environ.get('HG_FIG_AUDIT') == '1':
        _audit_text_artists(fig, stem)
    out = Path(out_dir)
    png_dir = out / 'png'
    png_dir.mkdir(parents=True, exist_ok=True)
    tif_path = out / f'{stem}.tiff'
    png_path = png_dir / f'{stem}.png'
    tmp_png = png_dir / f'{stem}_raw.png'
    fig.savefig(tmp_png, dpi=dpi, facecolor='white')
    plt.close(fig)
    with Image.open(tmp_png) as im:
        rgb = im.convert('RGB')
        rgb.save(png_path, format='PNG', dpi=(dpi, dpi), optimize=True)
        rgb.save(tif_path, format='TIFF', dpi=(dpi, dpi), compression='tiff_lzw')
    tmp_png.unlink()
    return tif_path, png_path
