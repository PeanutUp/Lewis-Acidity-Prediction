"""Calculate and plot p-block steric maps with the official SambVca 2.1 executable."""
import argparse
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from rdkit import Chem
import torch
from torch.utils.data import DataLoader, Subset

from lewis_acidity.data import Molecules, collate
from lewis_acidity.prepare import parse_xyz
from lewis_acidity.train import load_checkpoint
from scripts.plot_fluoride_directions import DATA, TARGETS, score
from scripts.plot_positive_direction_cases import MODELS, OUTPUT, molecular_drawing


RADIUS = 3.5
MESH = 0.10
LEVELS = np.arange(-RADIUS, RADIUS + .01, .5)


def make_input(path, title, item, radii_file):
    z, xyz = item["z"].numpy(), item["r"].numpy()
    center = item["center"]
    delta = xyz - xyz[center]
    sulfur_atoms = np.flatnonzero(z == 16)
    carbon_atoms = np.flatnonzero(z == 6)
    sulfur = sulfur_atoms[np.argmin(np.linalg.norm(delta[sulfur_atoms], axis=1))]
    carbon = carbon_atoms[np.argmin(np.linalg.norm(delta[carbon_atoms], axis=1))]
    assert np.linalg.norm(delta[sulfur]) < 2.25 and np.linalg.norm(delta[carbon]) < 1.95
    # Use the published convention of viewing along a chemical bond. Sulfur lies
    # on the negative z axis and the nearest bonded carbon fixes positive x.
    config = [
        "1", str(center + 1), "1", str(center + 1), "1", str(sulfur + 1),
        "1", str(carbon + 1), str(RADIUS), "0.0", f"{MESH:.2f}", "1", "0", "1",
    ]
    example = radii_file.read_text().splitlines()
    radius_count = int(example[14].split()[0])
    table = example[14:15 + radius_count]
    elements = Chem.GetPeriodicTable()
    lines = [f"{elements.GetElementSymbol(int(atom)):<3} {x: .8f} {y: .8f} {z_coord: .8f}"
             for atom, (x, y, z_coord) in zip(z, xyz)]
    path.write_text("\n".join(config + table + [str(len(z)), title] + lines) + "\n")
    axis = -delta[sulfur] / np.linalg.norm(delta[sulfur])
    x_vector = delta[carbon] - (delta[carbon] @ axis) * axis
    x_vector /= np.linalg.norm(x_vector)
    return z, delta, sulfur, carbon, np.column_stack([x_vector, np.cross(axis, x_vector), axis])


def calculate(executable, radii_file, folder, compound, item, details, reference):
    z, positions, sulfur, carbon, frame = make_input(
        folder / f"{compound}.inp", compound, item, radii_file
    )
    subprocess.run([str(executable), compound], cwd=folder, check=True, capture_output=True, text=True)
    log = folder / f"{compound}.out"
    if "Normal termination" not in log.read_text():
        raise RuntimeError(f"SambVca did not complete for {compound}. See {log}")
    rotated_file = folder / f"{compound}-rotated.xyz"
    rotated_z, rotated = parse_xyz(rotated_file.read_text())
    np.testing.assert_array_equal(rotated_z, z)
    np.testing.assert_allclose(rotated, positions @ frame, atol=2e-5, rtol=0)

    surface = np.loadtxt(folder / f"{compound}-TopSurface.dat")
    axis = np.arange(-RADIUS, RADIUS + MESH / 2, MESH).round(2)
    nx = len(axis)
    np.testing.assert_array_equal(surface[:, 0], np.repeat(axis, nx))
    np.testing.assert_array_equal(surface[:, 1], np.tile(axis, nx))
    height = surface[:, 2].reshape(nx, nx).T
    height = np.ma.masked_less(height, -RADIUS - .01)
    buried = np.loadtxt(folder / f"{compound}-VBURvsFRAME.dat")[1]

    predicted = details["direction"][details["weight"].argmax()]
    projections = (np.stack([predicted, reference]) @ frame) * details["radius"]
    return axis, height, buried, projections, sulfur + 1, carbon + 1


def plot(cases, results, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.labelsize": 8.5, "axes.linewidth": .7})
    fig = plt.figure(figsize=(8.0, 5.0), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.15, 3.85], width_ratios=[1, 1, .062],
                           left=.086, right=.915, bottom=.20, top=.878, wspace=.265, hspace=.11)
    for column, ((compound, row), result) in enumerate(zip(cases.iterrows(), results)):
        axis, height, buried, projections, _, _ = result
        structure = fig.add_subplot(grid[0, column])
        drawing = molecular_drawing(row.la_smiles)
        rows, columns = np.where(np.min(drawing[..., :3], axis=-1) < .85)
        structure.imshow(drawing[max(0, rows.min() - 15):rows.max() + 16,
                                 max(0, columns.min() - 15):columns.max() + 16])
        structure.axis("off")

        ax = fig.add_subplot(grid[1, column])
        field = ax.contourf(axis, axis, height, levels=LEVELS,
                            cmap=plt.get_cmap("jet", len(LEVELS) - 1))
        ax.contour(axis, axis, height, levels=LEVELS[1:-1], colors="#202020", linewidths=.36)
        ax.add_patch(plt.Circle((0, 0), RADIUS, fill=False, lw=.7, ec="#3a3a3a"))
        predicted, reference = projections[:, :2]
        ax.scatter(*predicted, marker="o", s=63, facecolors="none", edgecolors="white", lw=2.1, zorder=5)
        ax.scatter(*predicted, marker="o", s=63, facecolors="none", edgecolors="#141414", lw=1.06, zorder=6)
        ax.scatter(*reference, marker="*", s=69, c="white", edgecolors="#141414", lw=.62, zorder=7)
        ax.set(xlim=(-3.6, 3.6), ylim=(-3.6, 3.6), aspect="equal",
               xticks=[-3, -2, -1, 0, 1, 2, 3], yticks=[-3, -2, -1, 0, 1, 2, 3],
               xlabel="x / Å", ylabel="y / Å")
        ax.tick_params(top=True, right=True, direction="in", labelsize=8, length=2.7)
        ax.text(.5, -.19, f"{compound}     $V_{{\\mathrm{{bur}}}}$ = {buried:.1f}%     Direction error {row.learned_deg:.1f}°",
                transform=ax.transAxes, fontsize=8.0, ha="center")
        title = "Tridentate B(III)" if column == 0 else "Bidentate P(III)"
        bounds = ax.get_position()
        fig.text((bounds.xmin + bounds.xmax)/2, .929, f"({chr(97 + column)})  {title}",
                 fontsize=10, ha="center", weight="semibold")

    color_ax = fig.add_subplot(grid[1, 2])
    bar = fig.colorbar(field, cax=color_ax, ticks=[-3, -2, -1, 0, 1, 2, 3])
    bar.set_label("Ligand surface height, z / Å")
    bar.ax.tick_params(labelsize=8, direction="in")
    legend = [
        Line2D([], [], ls="", marker="o", color="#151515", mfc="none", label="Model direction"),
        Line2D([], [], ls="", marker="*", color="#151515", mfc="white", ms=9, label="Optimized adduct direction"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.48, .018), ncols=2, frameon=False, fontsize=8.7)
    for ext in ("pdf", "png"):
        fig.savefig(output / f"sambvca_steric_maps.{ext}", dpi=320)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sambvca", required=True, type=Path)
    parser.add_argument("--example", required=True, type=Path,
                        help="Bundled Mn-salen-R450.inp, the source of the standard radius table")
    parser.add_argument("--output", type=Path, default=OUTPUT / "sambvca")
    args = parser.parse_args()
    torch.set_num_threads(4)
    executable = args.sambvca.resolve()
    cases = pd.read_csv(OUTPUT / "positive_cases.csv").set_index("Compound", verify_integrity=True)
    metadata = pd.read_csv(DATA.parent / "FIA49k.csv.gz", usecols=["Compound", "la_smiles"]).set_index("Compound")
    cases = cases.join(metadata)
    model, checkpoint = load_checkpoint(MODELS["supervised"] / "best.pt")
    data = Molecules(DATA, cutoff=checkpoint["model_config"]["cutoff"])
    assert data.sha256 == checkpoint["data_sha256"]
    with np.load(TARGETS, allow_pickle=False) as stored:
        assert np.array_equal(stored["mol_id"], data.ids) and stored["acid_sha256"].item() == data.sha256
        reference = stored["pose"]
    indices = cases["index"].tolist()
    assert list(data.ids[indices]) == list(cases.index) and (reference[indices, 3] == 1).all()
    loader = DataLoader(Subset(data, indices), batch_size=len(indices), collate_fn=collate)
    details, scores = score(model, loader, "cpu", checkpoint, set(indices))
    np.testing.assert_allclose(scores["predicted_fia"], cases["supervised_fia"], atol=.003, rtol=0)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    results, summary = [], []
    for compound, row in cases.iterrows():
        index = int(row["index"])
        folder = output / compound
        folder.mkdir(exist_ok=True)
        result = calculate(executable, args.example.resolve(), folder, compound, data[index],
                           details[index], reference[index, :3])
        results.append(result)
        _, _, buried, vectors, sulfur, carbon = result
        summary.append(dict(Compound=compound, percent_buried_volume=buried,
                            sphere_radius_angstrom=RADIUS, grid_angstrom=MESH,
                            sulfur_atom_1based=sulfur, carbon_atom_1based=carbon,
                            model_x=vectors[0, 0], model_y=vectors[0, 1], model_z=vectors[0, 2],
                            adduct_x=vectors[1, 0], adduct_y=vectors[1, 1], adduct_z=vectors[1, 2]))
    print(pd.DataFrame(summary).to_string(index=False))
    pd.DataFrame(summary).to_csv(output / "sambvca_summary.csv", index=False)
    plot(cases, results, output)


if __name__ == "__main__":
    main()
