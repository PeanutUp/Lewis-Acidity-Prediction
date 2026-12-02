"""Draw the model, probe module and a held-out example of learned probe weights."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
from PIL import Image


WIDTH, HEIGHT = 1600, 634
BLUE, BLUE_LINE = "#2e527d", "#52759e"
TEAL, TEAL_LINE = "#125f51", "#397f71"
INK = "#38515f"
PROBE_COLORS = ("#117a68", "#7452a2", "#b56916")
WEIGHT_CMAP = LinearSegmentedColormap.from_list(
    "probe_weights", ("#eef0f6", "#9ecacb", "#5189aa", "#27426b"),
)
BASENAME = "fluoride_probe_pipeline"


def render(assets, output):
    output.mkdir(parents=True, exist_ok=True)
    fonts = assets.parent / "pipeline_fonts"
    label_font = FontProperties(fname=fonts / "DM-Sans-Medium.ttf")
    heading_font = FontProperties(fname=fonts / "DM-Sans-Bold.ttf")
    fig = plt.figure(figsize=(12, 12 * HEIGHT / WIDTH), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()

    def wash(x, y, width, height, color, radius=24):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color, edgecolor="none", zorder=0,
        ))

    def text(x, y, label, size, color, *, bold=False, align="center", lines=1.28):
        ax.text(x, y, label, fontsize=size, color=color, ha=align, va="center",
                fontproperties=heading_font if bold else label_font, linespacing=lines, zorder=6)

    def pictogram(name, x, y, diameter):
        with Image.open(assets / f"{name}.png") as image:
            scale = diameter / max(image.size)
            w, h = image.width * scale, image.height * scale
            ax.imshow(image.convert("RGBA"),
                      extent=(x-w/2, x+w/2, y+h/2, y-h/2),
                      interpolation="antialiased", zorder=4)

    def flow(start, end, color):
        ax.add_patch(FancyArrowPatch(
            start, end, connectionstyle="arc3,rad=-0.085", arrowstyle="-|>",
            mutation_scale=14, shrinkA=0, shrinkB=0, linewidth=2.25, capstyle="round",
            joinstyle="round", color=color, alpha=.95, zorder=3,
        ))

    ax.add_patch(Polygon(
        [(723, 205), (1015, 205), (1252, 262), (418, 262)], closed=True,
        facecolor="#e0efea", edgecolor="none", zorder=-1,
    ))
    wash(24, 18, 255, 209, "#eff4fa")
    wash(306, 18, 789, 209, "#f2f5f9")
    wash(1121, 18, 455, 209, "#edf7f3")
    wash(719, 68, 299, 144, "#dcedea", radius=20)
    for x, title, color in ((152, "Input", BLUE), (700, "Model", BLUE), (1348, "Outputs", TEAL)):
        text(x, 45, title, 16, color, bold=True)
    for name, x, size, label, color in (
        ("free_acid", 152, 104, "Free Lewis acid", BLUE),
        ("visnet", 474, 92, "ViSNet encoder", BLUE),
        ("placed_probes", 870, 113, "Our probe module", TEAL),
        ("fia", 1234, 81, "Corrected FIA", TEAL),
        ("direction", 1451, 87, "Fluoride direction", TEAL),
    ):
        pictogram(name, x, 126, size)
        text(x, 187, label, 14.3, color)
    flow((259, 131), (369, 124), BLUE_LINE)
    flow((576, 131), (714, 124), BLUE_LINE)
    flow((1025, 131), (1150, 124), TEAL_LINE)

    wash(24, 255, 1552, 363, "#eff7f4")
    text(62, 290, "Our module · Adduct-guided virtual fluoride probes", 16.5, TEAL, bold=True, align="left")
    pictogram("placed_probes", 248, 400, 174)
    pictogram("probe_axis", 674, 400, 166)
    flow((383, 400), (525, 396), TEAL_LINE)
    flow((808, 400), (944, 396), TEAL_LINE)

    text(248, 519, "Place virtual fluoride probes", 14, TEAL, bold=True)
    text(248, 565, "Sample candidate binding directions\naround the accepting atom.", 11, INK)
    text(674, 519, "Encode each site", 14, TEAL, bold=True)
    text(674, 565, "Read nearby ligands and project\nacceptor vectors along the probe axis.", 11, INK)

    data_path = assets.parent / "pipeline_data" / "probe_weight_example.json"
    case = json.loads(data_path.read_text())
    directions = np.array([entry["direction"] for entry in case["physical_probes"]])
    weights = np.array([entry["weight"] for entry in case["physical_probes"]])
    radius = 74
    for sign, x, name in ((1, 1063, "Predicted side"), (-1, 1232, "Opposite side")):
        draw_hemisphere(ax, (x, 397), radius, sign, directions, weights)
        text(x, 488, name, 10.7, INK)
    text(1433, 344, "Probe weights", 12.7, TEAL, bold=True)
    for rank, (letter, weight, color) in enumerate(zip("ABC", weights[:3], PROBE_COLORS)):
        y = 383 + 37 * rank
        ax.add_patch(Circle((1376, y), 7, color=color, zorder=4))
        text(1402, y, letter, 12.1, color, bold=True)
        text(1489, y, f"{weight:.3f}", 12.1, INK)
    text(1244, 519, "Learn direction weights", 14, TEAL, bold=True)
    text(1244, 575, "Aligned adducts guide training.\nWeighted probes correct FIA.\nThe top probe gives the direction.", 10.9, INK)

    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output / f"{BASENAME}.pdf", dpi=330,
                    metadata={"Title": "Adduct-guided virtual fluoride probe pipeline"})
        fig.savefig(output / f"{BASENAME}.png", dpi=275)
    plt.close(fig)


def draw_hemisphere(ax, center, radius, sign, directions, weights):
    """Color a Lambert equal-area disk by its nearest sampled probe's weight."""
    lattice = np.linspace(-1, 1, 233)
    u, v = np.meshgrid(lattice, lattice)
    r2 = u*u + v*v
    inside = r2 <= 1
    lift = np.sqrt(2 - r2[inside])
    xyz = np.stack([u[inside]*lift, -sign*v[inside]*lift, sign*(1-r2[inside])], axis=1)
    values = np.full(r2.shape, np.nan)
    values[inside] = weights[np.argmax(xyz @ directions.T, axis=1)]
    cx, cy = center
    ax.imshow(values, extent=(cx-radius, cx+radius, cy+radius, cy-radius), origin="upper",
              cmap=WEIGHT_CMAP, vmin=0, vmax=weights[0], interpolation="antialiased", zorder=2)
    for direction, color in zip(directions[:3], PROBE_COLORS):
        z = sign * direction[2]
        if z >= 0:
            u, v = direction[:2] * [1, -sign] / np.sqrt(1 + z)
            ax.add_patch(Circle((cx+radius*u, cy+radius*v), 4, facecolor=color,
                                edgecolor="white", lw=.65, zorder=5))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=root / "manuscript/figures/pipeline_icons")
    parser.add_argument("--output", type=Path, default=root / "manuscript/figures")
    args = parser.parse_args()
    render(args.assets, args.output)
