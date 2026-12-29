"""Shared Human Genetics-compliant plotting style.

Three-colour palette: primary #23364D, accent #9E2A2B, neutral grey #8A8F98 (light fill #E9ECEF).
All text is pure black (#000000). Series are redundantly encoded with marker shape and line style
(no legend boxes, no 3D, no stacked bar charts). Sub-panel labels are lowercase bold a, b, c.
Physical figure width is fixed at 174 mm (HG large-journal width), RGB, 600 dpi.
All superscripts/subscripts use matplotlib mathtext to guarantee glyph availability across platforms.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

C_PRIMARY = '#23364D'
C_ACCENT = '#9E2A2B'
C_GREY = '#8A8F98'
C_GREY_LIGHT = '#E9ECEF'
C_BLACK = '#000000'

FULL_WIDTH_IN = 174.0 / 25.4


def apply_rcparams() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Liberation Sans', 'Arial', 'Nimbus Sans', 'Helvetica', 'DejaVu Sans'],
        'font.size': 8.5,
        'text.color': C_BLACK,
        'axes.labelcolor': C_BLACK,
        'axes.edgecolor': C_BLACK,
        'xtick.color': C_BLACK,
        'ytick.color': C_BLACK,
        'xtick.labelsize': 8.0,
        'ytick.labelsize': 8.0,
        'axes.labelsize': 8.8,
        'legend.fontsize': 8.0,
        'axes.linewidth': 0.8,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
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
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(direction='out', colors=C_BLACK)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, color=C_GREY_LIGHT, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


def panel_label(ax, label: str, x: float = -0.13, y: float = 1.05) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=11, fontweight='bold',
            color=C_BLACK, ha='left', va='top')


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
    """Return mathtext-ready numeric string for BH q values (unitless)."""
    if q <= 0 or q < 1e-300:
        return r'$<10^{-300}$'
    if q >= 0.001:
        return f'{q:.3f}'
    exp = int(f'{q:.1e}'.split('e')[1])
    mant = q / (10 ** exp)
    return f'${mant:.1f} \\times 10^{{{exp}}}$'


def save_figure(fig, out_dir: Path | str, stem: str, dpi: int = 600) -> tuple[Path, Path]:
    """Save fixed-physical-size figure as RGB LZW TIFF (submission) and RGB PNG (manuscript/ESM)."""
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
