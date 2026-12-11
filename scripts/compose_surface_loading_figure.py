#!/usr/bin/env python3
"""Compose a paper figure from the clean surface-loading panels of one frame (draft).

Input is the <stem>_render_manifest.json written by
`build_surface_loading_state.py --render-dir`. Each group of panels becomes a block of
rows, one row per side (dorsal over ventral), with a colour bar under every column.
Titles, row labels, colour bars and totals are matplotlib text (LaTeX via mathtext), so
the PDF keeps them as vectors; only the surface images are raster. All panels are
cropped to one common box, so they keep the same pixel size and the body the same scale.

  python scripts/compose_surface_loading_figure.py \\
      renders/P3D00000100_render_manifest.json \\
      --groups "p_gauge+vortex f_x f_z" "m_y_man m_y_man_from_Fx m_y_man_from_Fz" \\
      --out figures/surface_loading_P3D00000100.pdf

Panel keys are the manifest's image keys: p_gauge, p_gauge+vortex, f_x, f_z, m_y_man,
m_y_man_from_Fx, m_y_man_from_Fz. Notes for the caption (orientation, vortex level,
p_ref, colour limits, side totals) are printed when the figure is written.
"""

from __future__ import annotations

import argparse
import json
import string
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import ListedColormap, Normalize  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DEFAULT_GROUPS = ["p_gauge+vortex f_x f_z", "m_y_man m_y_man_from_Fx m_y_man_from_Fz"]
TOTAL_SYMBOL = {"f_x": "F_x", "f_z": "F_z", "m_y_man": "M^s_y",
                "m_y_man_from_Fx": "M^s_{y;F_x}", "m_y_man_from_Fz": "M^s_{y;F_z}"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("manifest", type=Path)
    p.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS,
                   help="one quoted, space-separated list of panel keys per block of rows")
    p.add_argument("--sides", nargs="+", default=["dorsal", "ventral"], choices=["dorsal", "ventral"])
    p.add_argument("--out", type=Path, default=None, help="output .pdf (a .png preview is written next to it)")
    p.add_argument("--width", type=float, default=6.85, help="figure width in inches (plot_style double column)")
    p.add_argument("--totals", action="store_true", help="print each side's surface integral in its panel")
    p.add_argument("--no-letters", action="store_true", help="leave out the (a), (b), ... panel labels")
    p.add_argument("--pad", type=float, default=0.02, help="crop padding, fraction of the cropped size")
    p.add_argument("--dpi", type=int, default=300, help="PNG preview resolution")
    return p.parse_args()


def apply_style() -> dict[str, float]:
    """Fonts from configs/plot_style.yaml (repo JFM style), with its defaults as fallback."""
    fonts = {"family": "serif", "serif": ["Times New Roman", "Times", "DejaVu Serif", "STIXGeneral"],
             "mathtext_fontset": "stix", "sizes": {"title": 9, "axis_label": 8, "tick_label": 7, "annotation": 7}}
    try:
        import yaml

        style = yaml.safe_load((REPO / "configs" / "plot_style.yaml").read_text())["style"]
        fonts.update({k: v for k, v in style.get("fonts", {}).items() if v})
    except Exception:  # PyYAML missing or the file moved: keep the defaults above
        pass
    sizes = fonts["sizes"]
    plt.rcParams.update({
        "font.family": fonts["family"], "font.serif": fonts["serif"],
        "mathtext.fontset": fonts["mathtext_fontset"], "font.size": sizes.get("axis_label", 8),
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    return sizes


def common_crop(images, pad):
    """One crop box (rows, cols) holding every non-transparent pixel of the given images."""
    mask = np.zeros(images[0].shape[:2], bool)
    for im in images:
        mask |= im[..., 3] > 0.01
    rows, cols = np.nonzero(mask)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    pr, pc = int(pad * (r1 - r0)), int(pad * (c1 - c0))
    h, w = mask.shape
    return max(0, r0 - pr), min(h, r1 + pr), max(0, c0 - pc), min(w, c1 + pc)


def sci_tex(v: float) -> str:
    mant, exp = f"{v:+.2e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


def main() -> None:
    args = parse_args()
    sizes = apply_style()
    manifest = json.loads(args.manifest.read_text())
    root = args.manifest.parent
    groups = [g.split() for g in args.groups]
    files = manifest["files"]["panels"]
    for keys in groups:
        for key in keys:
            for side in args.sides:
                if key not in files[side]:
                    raise SystemExit(f"{key!r} has no {side} image; available: {sorted(files[side])}")
    images = {(side, key): mpimg.imread(root / files[side][key])
              for keys in groups for key in keys for side in args.sides}
    # crop to the bodies: vortex surfaces may run to the image edge and are cut at the box
    body_only = [im for (side, key), im in images.items() if not key.endswith("+vortex")]
    r0, r1, c0, c1 = common_crop(body_only or list(images.values()), args.pad)
    images = {k: im[r0:r1, c0:c1] for k, im in images.items()}
    aspect = (r1 - r0) / (c1 - c0)

    # ---- geometry in inches
    ncol = max(len(keys) for keys in groups)
    left, right, top, bottom = 0.32, 0.05, 0.05, 0.05
    hspace, wspace = 0.04, 0.06
    title_h, bar_h, bar_gap, tick_h, block_gap = 0.20, 0.07, 0.04, 0.20, 0.12
    panel_w = (args.width - left - right - (ncol - 1) * wspace) / ncol
    panel_h = panel_w * aspect
    nside = len(args.sides)
    block_h = title_h + nside * panel_h + (nside - 1) * hspace + bar_gap + bar_h + tick_h
    height = top + bottom + len(groups) * block_h + (len(groups) - 1) * block_gap
    fig = plt.figure(figsize=(args.width, height))

    def axes(x, y_top, w, h):  # inches from the top-left corner
        return fig.add_axes([x / args.width, 1 - (y_top + h) / height, w / args.width, h / height])

    vortex = manifest.get("vortex")
    y = top
    first_letter = 0  # panel letters run along rows, block by block
    for keys in groups:
        for col, key in enumerate(keys):
            array = key.split("+")[0]
            spec = manifest["panels"][array]
            x = left + col * (panel_w + wspace)
            fig.text((x + panel_w / 2) / args.width, 1 - (y + title_h * 0.45) / height, spec["symbol"],
                     ha="center", va="center", fontsize=sizes.get("title", 9))
            for row, side in enumerate(args.sides):
                y_row = y + title_h + row * (panel_h + hspace)
                ax = axes(x, y_row, panel_w, panel_h)
                ax.imshow(images[(side, key)], interpolation="none")
                ax.set_axis_off()
                if col == 0:
                    fig.text((x - 0.06) / args.width, 1 - (y_row + panel_h / 2) / height, side,
                             rotation=90, ha="right", va="center", fontsize=sizes.get("axis_label", 8))
                if not args.no_letters:
                    letter = string.ascii_lowercase[first_letter + row * len(keys) + col]
                    ax.text(0.02, 0.98, f"({letter})", transform=ax.transAxes, ha="left", va="top",
                            fontsize=sizes.get("axis_label", 8))
                if key.endswith("+vortex") and vortex and row == 0:
                    ax.add_patch(Rectangle((0.70, 0.93), 0.06, 0.04, transform=ax.transAxes,
                                           facecolor=vortex["color"], alpha=vortex["opacity"], edgecolor="none"))
                    ax.text(0.78, 0.95, rf"$Q = {vortex['q_level']:g}$", transform=ax.transAxes,
                            ha="left", va="center", fontsize=sizes.get("annotation", 7))
                if args.totals and array in TOTAL_SYMBOL:
                    value = manifest["integrals"][f"{side}_side"][array]
                    ax.text(0.02, 0.02, rf"${TOTAL_SYMBOL[array]} = {sci_tex(value)}$", transform=ax.transAxes,
                            ha="left", va="bottom", fontsize=sizes.get("annotation", 7))
            y_bar = y + title_h + nside * panel_h + (nside - 1) * hspace + bar_gap
            cax = axes(x + 0.1 * panel_w, y_bar, 0.8 * panel_w, bar_h)
            limit = spec["limit"]
            mappable = ScalarMappable(norm=Normalize(-limit, limit), cmap=ListedColormap(spec["lut_rgb"]))
            bar = fig.colorbar(mappable, cax=cax, orientation="horizontal", ticks=[-limit, 0.0, limit])
            bar.ax.tick_params(labelsize=sizes.get("tick_label", 7), length=2, width=0.6, pad=1.5)
            bar.ax.set_xticklabels([f"${-limit:.3g}$", "$0$", f"${limit:.3g}$"])
            bar.outline.set_linewidth(0.5)
        y += block_h + block_gap
        first_letter += nside * len(keys)

    out = args.out or root / f"{manifest['stem']}_surface_loading.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=args.dpi)
    print(f"wrote {out} and {out.with_suffix('.png')} ({args.width:.2f} x {height:.2f} in)")

    print("\ncaption notes:")
    for side in args.sides:
        print(f"  {side}: {manifest['sides'][side]['orientation']}")
    if vortex and any(k.endswith("+vortex") for keys in groups for k in keys):
        print(f"  translucent surfaces: Q = {vortex['q_level']:g} (near-body region)")
    print(f"  p_ref = {manifest['p_ref']:.4g}; pressure sampled {manifest['offset_cells']:g} cells into the fluid; "
          f"frame time {manifest['time']}")
    print("  colour limits: " + ", ".join(f"{k} +/-{v:.3g}" for k, v in manifest["limits"].items()))
    check = manifest.get("solver_check", {})
    rows = [r for r in check.get("rows", []) if r["offset_cells"] == manifest["offset_cells"]]
    if rows and "relative_error_xz" in rows[0]:
        print(f"  integrated pressure force vs FORCE1.TXT (x, z): {100 * rows[0]['relative_error_xz']:.1f}% difference")


if __name__ == "__main__":
    main()
