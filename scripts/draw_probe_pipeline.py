"""Draw the model overview and the virtual fluoride probe module."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


WIDTH, HEIGHT = 1600, 614
BLUE, BLUE_LINE = "#2e527d", "#5d7fa7"
TEAL, TEAL_LINE = "#125f51", "#458c7d"
VIOLET, VIOLET_LINE = "#684a87", "#9171ad"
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

    def wash(x, y, width, height, color, radius=26):
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=color, edgecolor="none", zorder=0,
        ))

    def heading(x, y, title, color, align="center"):
        ax.text(x, y, title, fontsize=16.5, color=color, fontproperties=heading_font,
                ha=align, va="center", zorder=5)

    def node(name, x, y, diameter, label, color, label_y):
        with Image.open(assets / f"{name}.png") as image:
            scale = diameter / max(image.size)
            width, height = image.width * scale, image.height * scale
            ax.imshow(image.convert("RGBA"),
                      extent=(x-width/2, x+width/2, y+height/2, y-height/2),
                      interpolation="antialiased", zorder=4)
        ax.text(x, label_y, label, fontsize=14.5, color=color,
                fontproperties=label_font, ha="center", va="center", zorder=5)

    def flow(start, end, color, *, bend=-0.075, dashed=False):
        ax.add_patch(FancyArrowPatch(
            start, end, connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>",
            mutation_scale=10, shrinkA=0, shrinkB=0,
            linewidth=1.45, capstyle="round", joinstyle="round",
            color=color, alpha=.88, linestyle=(0, (3, 3.5)) if dashed else "-",
            zorder=2,
        ))

    # The overview shows the proposed model's input and two predictions.
    wash(22, 20, 246, 250, "#eff4fa")
    wash(289, 20, 803, 250, "#f2f5f9")
    wash(1113, 20, 465, 250, "#edf7f3")
    wash(720, 81, 296, 163, "#dcedea", radius=22)
    heading(145, 52, "Input", BLUE)
    heading(691, 52, "Model", BLUE)
    heading(1346, 52, "Outputs", TEAL)

    node("free_acid", 145, 142, 112, "Free Lewis acid", BLUE, 216)
    node("visnet", 478, 142, 103, "ViSNet encoder", BLUE, 216)
    node("virtual_probes", 868, 142, 107, "Virtual fluoride probes", TEAL, 216)
    node("fia", 1234, 142, 91, "Corrected FIA", TEAL, 216)
    node("direction", 1455, 142, 99, "Fluoride direction", TEAL, 216)

    flow((225, 147), (408, 139), BLUE_LINE)
    flow((550, 147), (787, 139), BLUE_LINE)
    flow((956, 147), (1166, 139), TEAL_LINE)

    # Match the module's tint across the magnified view.
    wash(859, 241, 18, 76, "#dcedea", radius=9)
    wash(22, 302, 1556, 290, "#eff7f4")
    wash(1114, 365, 424, 190, "#f0ebf7", radius=23)
    heading(59, 346, "Our module · Adduct-guided virtual fluoride probes", TEAL, "left")
    node("virtual_probes", 198, 446, 121, "Place virtual probes", TEAL, 531)
    node("local_encoding", 526, 446, 119, "Encode local geometry", TEAL, 531)
    node("probe_weights", 864, 446, 104, "Weight directions", TEAL, 531)
    node("optimized_adduct", 1326, 445, 112, "Adduct direction (training)", VIOLET, 531)

    flow((283, 452), (438, 446), TEAL_LINE)
    flow((613, 452), (777, 446), TEAL_LINE)
    flow((1194, 446), (957, 446), VIOLET_LINE, bend=0.075, dashed=True)

    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output / f"{BASENAME}.pdf", dpi=330,
                    metadata={"Title": "Adduct-guided virtual fluoride probe pipeline"})
        fig.savefig(output / f"{BASENAME}.png", dpi=275)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=root / "manuscript/figures/pipeline_icons")
    parser.add_argument("--output", type=Path, default=root / "manuscript/figures")
    args = parser.parse_args()
    render(args.assets, args.output)
