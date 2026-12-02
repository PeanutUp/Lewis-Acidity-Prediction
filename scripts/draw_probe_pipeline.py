"""Lay out the paper's two-panel pipeline using generated raster pictograms."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as BezierPath
from PIL import Image


WIDTH, HEIGHT = 1600, 614
INK = "#263951"
BLUE, BLUE_LINE = "#325b87", "#6086b1"
TEAL, TEAL_LINE = "#126452", "#489585"
VIOLET, VIOLET_LINE = "#6e4c91", "#9473ba"
BASENAME = "fluoride_probe_pipeline"


def render(assets, output):
    output.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12, 12 * HEIGHT / WIDTH), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()

    def wash(x, y, w, h, color, corner=25):
        patch = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={corner}",
                               facecolor=color, edgecolor="none", zorder=0)
        ax.add_patch(patch)

    def words(x, y, text, size=13, color=INK, weight="semibold", align="center"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight,
                ha=align, va="center", zorder=5)

    def pictogram(name, x, y, w, h):
        with Image.open(assets / f"{name}.png") as image:
            ratio = min(w / image.width, h / image.height)
            w, h = image.width * ratio, image.height * ratio
            ax.imshow(image.convert("RGBA"), extent=(x-w/2, x+w/2, y+h/2, y-h/2),
                      interpolation="antialiased", zorder=4)

    def flow(points, color, *, dashed=False, curve=False, arrow=True, width=2):
        commands = [BezierPath.MOVETO] + [
            BezierPath.CURVE4 if curve else BezierPath.LINETO
        ] * (len(points) - 1)
        patch = FancyArrowPatch(path=BezierPath(points, commands), color=color,
                                arrowstyle="-|>" if arrow else "-", mutation_scale=14,
                                linewidth=width, capstyle="round", joinstyle="round",
                                linestyle=(0, (4, 4)) if dashed else "-", zorder=2)
        ax.add_patch(patch)

    # A. End-to-end inference from a free acid.
    wash(22, 20, 226, 251, "#eff5fb")
    wash(271, 20, 904, 251, "#f0f4f9")
    wash(1198, 20, 380, 251, "#edf7f3")
    wash(611, 157, 255, 80, "#d8efe7", corner=20)
    words(135, 57, "Input", 17, BLUE, "bold")
    words(710, 57, "Model", 17, BLUE, "bold")
    words(1388, 57, "Outputs", 17, TEAL, "bold")

    pictogram("free_acid", 135, 133, 148, 108)
    pictogram("visnet", 410, 124, 126, 87)
    pictogram("virtual_probes", 659, 198, 66, 66)
    pictogram("fia", 1270, 120, 69, 70)
    pictogram("direction", 1270, 211, 72, 62)
    words(135, 209, "Free acid", 14, BLUE, "bold")
    words(135, 234, "3D geometry + acceptor", 9.5, BLUE, "normal")
    words(410, 191, "ViSNet encoder", 14, BLUE, "bold")
    words(704, 184, "Virtual F⁻", 11.5, TEAL, "bold", "left")
    words(704, 209, "probe module", 11.5, TEAL, "bold", "left")
    words(1340, 110, "Predicted FIA", 14, TEAL, "bold", "left")
    words(1340, 134, r"$\mathrm{kJ\,mol^{-1}}$", 12, TEAL, "normal", "left")
    words(1340, 210, "F⁻ direction", 14, TEAL, "bold", "left")

    flow([(224, 122), (339, 122)], BLUE_LINE)
    flow([(480, 122), (1018, 122)], BLUE_LINE)
    words(807, 101, "Base FIA", 12, BLUE)
    flow([(526, 122), (555, 122), (558, 182), (604, 182)], BLUE_LINE, curve=True)
    words(567, 105, "Atom features", 10.5, BLUE)
    flow([(290, 122), (290, 243), (578, 243), (597, 221), (604, 221)],
         TEAL_LINE, width=1.55)
    ax.add_patch(Circle((290, 122), 4.5, facecolor=TEAL_LINE, edgecolor="none", zorder=3))
    ax.add_patch(Circle((526, 122), 4.5, facecolor=BLUE_LINE, edgecolor="none", zorder=3))
    flow([(872, 178), (949, 178), (956, 136), (1022, 128)], TEAL_LINE, curve=True)
    words(955, 190, "FIA correction", 11, TEAL)
    ax.add_patch(Circle((1042, 122), 16.5, facecolor="#dceee8", edgecolor="none", zorder=3))
    words(1042, 121, "+", 16, TEAL, "bold")
    flow([(1062, 122), (1223, 122)], TEAL_LINE)
    flow([(872, 215), (1223, 215)], TEAL_LINE)
    words(1047, 237, "Top-ranked probe", 10.5, TEAL)

    # B. Expansion of the highlighted probe module and its auxiliary target.
    wash(22, 307, 1556, 284, "#f0f8f5")
    wash(1160, 368, 375, 192, "#f1ebf7", corner=22)
    flow([(738, 240), (738, 302)], TEAL_LINE, dashed=True, arrow=False, width=1.7)
    words(62, 347, "Proposed module · Virtual fluoride probes", 16.5, TEAL, "bold", "left")
    for key, x, size, label, detail in (
        ("virtual_probes", 206, (168, 117), "Place probes", "From donor geometry"),
        ("local_encoding", 514, (162, 130), "Encode local geometry", "Shells and vector projections"),
        ("probe_weights", 849, (153, 110), "Weight directions", "Softmax over candidates"),
    ):
        pictogram(key, x, 451, *size)
        words(x, 535, label, 14, TEAL, "bold")
        words(x, 562, detail, 10.5, INK, "normal")

    flow([(301, 451), (420, 451)], TEAL_LINE)
    flow([(608, 451), (752, 451)], TEAL_LINE)
    words(1347, 394, "Training only", 12.5, VIOLET, "bold")
    pictogram("optimized_adduct", 1347, 464, 137, 92)
    words(1347, 532, "Aligned fluoride adduct", 12.5, VIOLET, "bold")
    flow([(1151, 451), (949, 451)], VIOLET_LINE, dashed=True, width=1.75)
    words(1051, 428, "Direction target", 11, VIOLET)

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
