"""Draw directional maps for test cases with geometric and FIA improvements."""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from torch.utils.data import DataLoader, Subset

from lewis_acidity.data import Molecules, collate
from lewis_acidity.prepare import checksum
from lewis_acidity.train import load_checkpoint
from scripts.plot_fluoride_directions import DATA, RECIPE, TARGETS, score


OUTPUT = Path("reports/pocket/directional_maps")
MODELS = {
    "isotropic": Path("runs/vector-norm-isotropic-s1"),
    "direction_only": Path("runs/vector-norm-directional-s1"),
    "supervised": Path("runs/vector-norm-pose-s1"),
}
CENTERS = ("B(III)", "P(III)")
MAX_ATOMS = 40
INK, GRAY, TEAL = "#23323d", "#6d7b84", "#06796a"
CLEARANCE_LEVELS = np.linspace(0, 3.2, 9)
CLEARANCE = ListedColormap([
    "#a94054", "#db6852", "#efa15c", "#f6d181",
    "#c8db9a", "#83c7b4", "#659fc7", "#746ab4",
], name="ligand_clearance")
CLEARANCE.set_over("#4e458d")
CLEARANCE_NORM = BoundaryNorm(CLEARANCE_LEVELS, CLEARANCE.N)


def select_examples(masking_file):
    predictions = {
        name: pd.read_csv(run / "test.csv").set_index("mol_id", verify_integrity=True).sort_index()
        for name, run in MODELS.items()
    }
    reference = predictions["supervised"]["y_true"]
    for values in predictions.values():
        pd.testing.assert_series_equal(values["y_true"], reference)
    data = pd.read_csv(MODELS["supervised"] / "test_directions.csv").set_index("Compound", verify_integrity=True)
    if not data.index.isin(reference.index).all():
        raise ValueError("Direction diagnostics include molecules outside the official main test")
    metadata = pd.read_csv(DATA.parent / "FIA49k.csv.gz", usecols=["Compound", "la_smiles"])
    data = data.join(metadata.set_index("Compound", verify_integrity=True))
    with np.load(DATA, allow_pickle=False) as geometry:
        data["n_atoms"] = pd.Series(geometry["N"], index=geometry["mol_id"])
    masking = pd.read_csv(masking_file).set_index("Compound", verify_integrity=True)
    data["error_increase_on_masking"] = masking.loc[data.index, "error_increase_top"]
    for name, values in predictions.items():
        data[f"{name}_error"] = (values["y_pred"] - reference).abs()
    data["reference_fia"] = reference
    data["supervised_fia"] = predictions["supervised"]["y_pred"]
    data["gain_vs_both"] = data[["isotropic_error", "direction_only_error"]].min(axis=1) - data["supervised_error"]
    data["gain_over_clearance_deg"] = data["clearance_deg"] - data["learned_deg"]
    hits = data[
        data.learned_deg.le(15) & data.gain_over_clearance_deg.ge(25)
        & data.gain_vs_both.ge(5) & data.error_increase_on_masking.ge(1)
    ].sort_values(["gain_vs_both", "learned_deg"], ascending=[False, True])
    shown = [hits[hits.ca_class.eq(center) & hits.n_atoms.le(MAX_ATOMS)].iloc[0].name for center in CENTERS]
    hits["shown"] = hits.index.isin(shown)
    return hits, hits.loc[shown], len(data)


def molecular_drawing(smiles):
    mol = Chem.MolFromSmiles(smiles)
    rdDepictor.SetPreferCoordGen(True)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(650, 420)
    options = drawer.drawOptions()
    options.useBWAtomPalette()
    options.setAtomPalette({5: (0.0, .40, .34), 15: (0.0, .40, .34)})
    options.bondLineWidth = 2.7
    options.padding = .12
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return plt.imread(io.BytesIO(drawer.GetDrawingText()))


def local_axes(coordinates, predicted):
    # Choose the display axis with the model alone. Fix azimuth by a near atom.
    order = np.argsort(np.linalg.norm(coordinates, axis=1), kind="stable")
    transverse = coordinates[order] - (coordinates[order] @ predicted)[:, None] * predicted
    x = transverse[np.flatnonzero(np.linalg.norm(transverse, axis=1) > .4)[0]]
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(predicted, x), predicted])


def hemisphere(ax, coords, radius, directions, markers, sign):
    # Lambert azimuthal equal-area projection on each unit disk.
    extent = 1.007
    xy = np.linspace(-extent, extent, 401)
    x, y = np.meshgrid(xy, xy)
    r2 = x*x + y*y
    take = r2 <= 1
    lift = np.sqrt(2 - r2[take])
    xyz = np.stack([x[take] * lift, sign * y[take] * lift, sign * (1 - r2[take])], axis=-1)
    positions = radius * xyz
    distances = np.full(x.shape, np.nan)
    distances[take] = np.concatenate([
        np.linalg.norm(chunk[:, None] - coords[None], axis=-1).min(-1)
        for chunk in np.array_split(positions, 24)
    ])
    image = ax.contourf(x, y, distances, levels=CLEARANCE_LEVELS, cmap=CLEARANCE,
                        norm=CLEARANCE_NORM, extend="max")
    ax.contour(x, y, distances, levels=CLEARANCE_LEVELS[1:],
               colors="white", linewidths=.35, alpha=.42)
    for direction, marker, color, size in zip(directions, markers[0], markers[1], markers[2]):
        z = sign * direction[2]
        if z < 0:
            continue
        u = direction[:2] * [1, sign] / np.sqrt(1 + z)
        if marker == "o":
            ax.scatter(*u, s=size, marker=marker, facecolors="none", edgecolors="white", linewidth=3.3, zorder=3)
            ax.scatter(*u, s=size, marker=marker, facecolors="none", edgecolors=color, linewidth=1.65, zorder=4)
        else:
            ax.scatter(*u, s=size, marker=marker, c=color, edgecolors="white", linewidth=.8, zorder=5)
    edge = plt.Circle((0, 0), 1, fill=False, color="#a2aeb0", linewidth=.65)
    ax.add_patch(edge)
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.06, 1.06), aspect="equal")
    ax.axis("off")
    return image


def draw_errors(ax, row):
    errors = [row.isotropic_error, row.direction_only_error, row.supervised_error]
    colors = ["#9daab1", "#64859b", TEAL]
    labels = ["Isotropic", "Directional", "Direction-supervised"]
    for y, (error, color, label) in enumerate(zip(errors, colors, labels)):
        ax.hlines(y, 0, error, colors=color, linewidth=2.3, zorder=3)
        ax.scatter(error, y, s=27, c=color, edgecolors="white", lw=.45, zorder=4)
        ax.text(error + 1.35, y, f"{error:.1f}", va="center", color=INK, fontsize=9, zorder=5)
        ax.text(0, y - .23, label, va="bottom", color=color if y == 2 else GRAY, fontsize=8.5)
    ax.set(xlim=(-.5, 44), ylim=(2.45, -.48), xticks=[0, 10, 20, 30, 40], yticks=[])
    ax.grid(axis="x", color="#e6ecee", linewidth=.65, zorder=0)
    ax.tick_params(axis="x", length=2.4, labelsize=8, pad=2, color="#a1acb1")
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#a1acb1")


def draw_figure(cases, details, dataset, poses, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GRAY})
    fig = plt.figure(figsize=(10.75, 5.45), facecolor="white")
    layout = fig.add_gridspec(2, 4, left=.045, right=.974, top=.81, bottom=.185,
                             width_ratios=[1.15, 1.0, 1.0, 1.55], hspace=.43, wspace=.215)
    columns = [layout[0, i].get_position(fig) for i in range(4)]
    left, front, back, right = [(box.x0 + box.x1) / 2 for box in columns]
    middle = (front + back) / 2
    fig.text(left, .918, "Held-out Lewis acids", ha="center", fontsize=11, weight="semibold")
    fig.text(middle, .918, "Directional clearance around the acceptor", ha="center", fontsize=11, weight="semibold")
    fig.text(right, .918, "Absolute FIA error", ha="center", fontsize=11, weight="semibold")
    fig.text(right, .883, r"kJ mol$^{-1}$", ha="center", color=GRAY, fontsize=8.5)
    fig.text(front, .865, "Model-facing hemisphere", ha="center", color=GRAY, fontsize=8.8)
    fig.text(back, .865, "Opposite hemisphere", ha="center", color=GRAY, fontsize=8.8)
    for row_index, (compound, row) in enumerate(cases.iterrows()):
        index = int(row["index"])
        item = dataset[index]
        center = item["center"]
        assert poses[index, 3] == 1 and dataset.labels[index] == "test"
        values = details[index]
        xyz = item["r"].numpy().astype(float)
        xyz -= xyz[center]
        top, open_direction = np.argmax(values["weight"]), np.argmax(values["clearance"])
        predicted = values["direction"][top].astype(float)
        predicted /= np.linalg.norm(predicted)
        reference = poses[index, :3]
        openness = values["direction"][open_direction]
        np.testing.assert_allclose(np.linalg.norm(reference), 1., atol=1e-6)
        np.testing.assert_allclose(
            np.degrees(np.arccos(np.clip(np.array([predicted, openness]) @ reference, -1, 1))),
            [row.learned_deg, row.clearance_deg], atol=.003
        )
        coordinates = xyz[np.arange(len(xyz)) != center]
        frame = local_axes(coordinates, predicted)
        directions = np.stack([predicted, reference, openness]) @ frame

        structure = fig.add_subplot(layout[row_index, 0])
        structure.imshow(molecular_drawing(row.la_smiles))
        structure.axis("off")
        letter = "a" if row_index == 0 else "b"
        structure.set_title(f"({letter})  {row.ca_class}  {row.denticity_class}dentate",
                            fontsize=10, loc="center", pad=5)
        structure.text(.5, -.075, compound, transform=structure.transAxes, ha="center",
                       color=GRAY, fontsize=7.6)
        for column, sign in [(1, 1), (2, -1)]:
            ax = fig.add_subplot(layout[row_index, column])
            im = hemisphere(ax, coordinates @ frame, values["radius"], directions,
                            [("o", "*", "X"), (INK, TEAL, "#a8603d"), (275, 105, 82)],
                            sign)
        annotation_y = ax.get_position().y0 - .011
        fig.text(middle - .021, annotation_y, f"Model error  {row.learned_deg:.1f}°",
                 ha="right", fontsize=8.6, color=TEAL)
        fig.text(middle + .021, annotation_y, f"Clearance rule error  {row.clearance_deg:.1f}°",
                 ha="left", fontsize=8.6, color="#956045")
        draw_errors(fig.add_subplot(layout[row_index, 3]), row)

    cbar_ax = fig.add_axes([middle - .15, .108, .30, .018])
    cb = fig.colorbar(im, cax=cbar_ax, orientation="horizontal",
                      ticks=CLEARANCE_LEVELS[::2], extendfrac=.05)
    cbar_ax.tick_params(labelsize=8, pad=2, length=2)
    cb.outline.set_visible(False)
    cb.set_label("Distance from probe to nearest ligand atom / Å", fontsize=8.7, labelpad=2.5)
    legend = [
        Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=INK, mew=1.4, label="Model direction"),
        Line2D([], [], ls="", marker="*", ms=10, c=TEAL, label="Optimized adduct"),
        Line2D([], [], ls="", marker="X", ms=7, c="#a8603d", label="Most open candidate"),
    ]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(middle, .003),
               ncols=3, frameon=False, fontsize=8.7, columnspacing=2.1, handletextpad=.24)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"positive_direction_cases.{suffix}", dpi=320)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(4)
    hits, cases, n_eligible = select_examples(OUTPUT / "test_masking.csv.gz")
    path = MODELS["supervised"] / "best.pt"
    recipe = json.loads(RECIPE.read_text())
    entry, = [item for item in recipe["models"] if (RECIPE.parent / item["path"]).resolve() == path.resolve()]
    assert entry["sha256"] == checksum(path)
    device = torch.device(args.device)
    model, checkpoint = load_checkpoint(path, device)
    dataset = Molecules(DATA, cutoff=checkpoint["model_config"]["cutoff"])
    assert dataset.sha256 == checkpoint["data_sha256"]
    with np.load(TARGETS, allow_pickle=False) as reference:
        assert reference["acid_sha256"].item() == dataset.sha256
        assert np.array_equal(reference["mol_id"], dataset.ids)
        poses = reference["pose"]
    indices = cases["index"].tolist()
    if list(dataset.ids[indices]) != list(cases.index):
        raise ValueError("Selected case IDs do not match the archive")
    loader = DataLoader(Subset(dataset, indices), batch_size=len(indices), collate_fn=collate)
    details, metrics = score(model, loader, device, checkpoint, set(indices))
    np.testing.assert_allclose(metrics["predicted_fia"], cases["supervised_fia"], rtol=0, atol=.003)
    np.testing.assert_allclose(metrics["error_increase_top"], cases["error_increase_on_masking"], rtol=0, atol=.003)
    args.output.mkdir(parents=True, exist_ok=True)
    hits.drop(columns=["la_smiles"]).to_csv(args.output / "positive_case_pool.csv")
    cases.drop(columns=["la_smiles"]).to_csv(args.output / "positive_cases.csv")
    draw_figure(cases, details, dataset, poses, args.output)
    print(f"{len(hits)} of {n_eligible} direction-scored molecules met all illustration criteria.")
    print(cases.drop(columns=["la_smiles"]).round(3).to_string())


if __name__ == "__main__":
    main()
