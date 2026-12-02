"""Build the architecture, arsenic comparison and TOC figures for the article."""
from io import BytesIO
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript/figures"
REPORT = ROOT / "reports"
INK, TEAL, PURPLE = "#223442", "#126d68", "#6c5482"
GRAY, LIGHT, PALE = "#586b78", "#e8f3f0", "#f1edf5"


def label(ax, x, y, text, size=9, weight=None, color=INK, **kwargs):
    return ax.text(x, y, text, fontsize=size, weight=weight, color=color,
                   ha=kwargs.pop("ha", "center"), va=kwargs.pop("va", "center"), **kwargs)


def arrow(ax, start, end, training=False, radius=0):
    patch = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, linewidth=1.1,
                            color=PURPLE if training else GRAY, linestyle="--" if training else "-",
                            connectionstyle=f"arc3,rad={radius}", shrinkA=0, shrinkB=0)
    ax.add_patch(patch)


def card(ax, x, y, width, height, text, face=LIGHT, size=9):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.025,rounding_size=.08",
                                linewidth=.7, facecolor=face, edgecolor="#b6c8c6"))
    label(ax, x + width / 2, y + height / 2, text, size=size)


def site(ax, x, y, scale=1., mode="acid"):
    acceptor = np.array([x, y])
    donors = np.array([[-.53, .25], [-.42, -.44], [.29, -.49]])
    for index, donor in enumerate(donors):
        atom = acceptor + scale * donor
        branch = atom + scale * np.array([-.21, (-1) ** index * .18])
        ax.plot(*np.stack([acceptor, atom, branch]).T, color=GRAY, lw=1.15)
        ax.add_patch(Circle(atom, .073 * scale, color="#95a7ae", ec="white", lw=.5, zorder=4))
        ax.add_patch(Circle(branch, .049 * scale, color="#aab8be", zorder=3))
    ax.add_patch(Circle(acceptor, .105 * scale, color=TEAL, ec="white", lw=.7, zorder=4))
    angles = np.deg2rad([-19, 27, 71, 156])
    if mode == "probe":
        for theta in angles:
            v = .73 * scale * np.array([np.cos(theta), np.sin(theta)])
            ax.plot(*np.stack([acceptor, acceptor + v]).T, color=TEAL, alpha=.68, lw=.65, ls=":")
            ax.add_patch(Circle(acceptor + v, .060 * scale, facecolor="white", edgecolor=TEAL, lw=1.0, zorder=5))
    elif mode == "adduct":
        v = .73 * scale * np.array([np.cos(angles[1]), np.sin(angles[1])])
        ax.plot(*np.stack([acceptor, acceptor + v]).T, color=PURPLE, lw=1.15, zorder=3)
        ax.add_patch(Circle(acceptor + v, .075 * scale, facecolor=PURPLE, edgecolor="white", lw=.6, zorder=5))
        label(ax, *(acceptor + v + np.array([.15, .10]) * scale), "F", size=8, color=PURPLE)


def save(fig, filename):
    fig.savefig(OUT / f"{filename}.pdf", bbox_inches="tight", pad_inches=.07)
    fig.savefig(OUT / f"{filename}.png", dpi=270, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


def architecture():
    from cairosvg import svg2pdf, svg2png

    source = OUT / "probe_architecture.svg"
    svg2pdf(url=str(source), write_to=str(source.with_suffix(".pdf")))
    svg2png(url=str(source), write_to=str(source.with_suffix(".png")), scale=2.0)


def molecule(smiles):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(820, 540)
    options = drawer.drawOptions()
    options.bondLineWidth = 2.6
    options.padding = .09
    options.useBWAtomPalette()
    options.updateAtomPalette({33: (0.05, .37, .35)})
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    image = plt.imread(BytesIO(drawer.GetDrawingText()))
    y, x = np.where(image[..., :3].min(-1) < .8)
    return image[max(0, y.min()-24):y.max()+25, max(0, x.min()-24):x.max()+25]


def arsenic():
    ids = ["As_3_ZT018788", "As_3_ZT018778"]
    cases = pd.read_csv(REPORT / "chemistry/molecular_cases.csv").set_index("Compound")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    fig.subplots_adjust(left=.055, right=.945, bottom=.23, top=.87, wspace=.26)
    for index, ax in enumerate(axes):
        row = cases.loc[ids[index]]
        ax.imshow(molecule(row.la_smiles))
        ax.axis("off")
        title = "(a) Dimethylamino groups" if index == 0 else "(b) Trichloromethyl groups"
        box = ax.get_position()
        x = (box.x0 + box.x1) / 2
        fig.text(x, .94, title, ha="center", fontsize=10, weight="semibold", color=INK)
        fig.text(x, .16, f"C–As–C angle sum  {row.angle_sum:.1f}°", ha="center", fontsize=9, color=GRAY)
        fig.text(x, .07, f"Reference FIA  {row['fia_gas-DSDBLYP']:.1f} kJ mol$^{{-1}}$",
                 ha="center", fontsize=10, color=TEAL, weight="semibold")
    save(fig, "arsenic_macrocycles")


def toc():
    fig, ax = plt.subplots(figsize=(3.15, 1.52))
    ax.set(xlim=(0, 5.9), ylim=(0, 2.62), aspect="equal")
    ax.axis("off")
    site(ax, 1.05, 1.47, .86)
    site(ax, 2.99, 1.47, .86, "probe")
    arrow(ax, (1.46, 1.47), (2.34, 1.47))
    arrow(ax, (3.67, 1.47), (4.12, 1.47))
    label(ax, .93, .51, "Free acid", size=8.1, color=GRAY)
    label(ax, 2.94, .51, "Virtual fluoride probes", size=8.1, color=TEAL)
    card(ax, 4.18, 1.03, 1.54, .88, "Gas-phase FIA\nand direction", size=8)
    label(ax, 2.30, 2.37, "Adduct-guided learning", size=8.5, weight="semibold", color=PURPLE)
    arrow(ax, (2.89, 2.25), (2.98, 1.98), training=True)
    save(fig, "toc_graphic")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    OUT.mkdir(exist_ok=True)
    architecture()
    arsenic()
    toc()
    for source in [
        "pocket/directional_maps/sambvca/sambvca_steric_maps.pdf",
        "pocket/claim_evidence/joint_direction_fia_errors.pdf",
        "pocket/adduct_direction.pdf",
        "pocket/directional_maps/positive_direction_cases.pdf",
        "binding_response/observed_binding_inputs.pdf",
    ]:
        shutil.copy2(REPORT / source, OUT / Path(source).name)
        preview = (REPORT / source).with_suffix(".png")
        if preview.is_file():
            shutil.copy2(preview, OUT / preview.name)


if __name__ == "__main__":
    main()
