"""Map free-acid clearance and the directional ViSNet's exact candidate scores.

Run from the repository root with python -m scripts.plot_fluoride_directions.
Masking drops one internal candidate, keeps the acid fixed, and renormalizes
pooling over the remaining candidates. The angular map uses geometry alone.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch.utils.data import DataLoader, Subset
from torch_geometric.utils import to_dense_batch

from lewis_acidity.data import Molecules, collate
from lewis_acidity.prepare import checksum
from lewis_acidity.train import load_checkpoint, move


DATA = Path(".data/la-PBEh3c.npz")
TARGETS = Path(".data/pocket-donor-poses.npz")
RECIPE = Path("reports/pocket/ensemble_pbeh.json")
CASES = {
    "B_3_ZT009074": "Boron cage",
    "P_3_ZT017132": "Phosphorus cage",
    "As_3_ZT018778": "As(III) macrocycle",
    "P_3_B014413": "P(III) heterocycle",
}
INK, MODEL, REFERENCE = "#1f2934", "#462664", "#007c7b"


def angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b, -1, 1)))


@torch.inference_mode()
def score(model, loader, device, checkpoint, cases):
    captured = {}

    def save_input(name):
        def record(module, args):
            captured[name] = args[0]
        return record

    case_data, test_rows = {}, []
    handles = [model.pocket.attention.register_forward_pre_hook(save_input("contexts")),
               model.pocket.correction.register_forward_pre_hook(save_input("readout"))]
    scale, mean = checkpoint["scale"], checkpoint["mean"]
    try:
        for original in loader:
            batch = move(original, device)
            full, (directions, valid, log_weights) = model(batch, return_pocket=True)
            contexts, readout = captured["contexts"], captured["readout"]
            n_dirs, width = contexts.shape[1:]
            log_weights = log_weights.masked_fill(~valid, -torch.inf)
            masked_logits = log_weights.unsqueeze(1).expand(-1, n_dirs, -1)
            mask = torch.eye(n_dirs, dtype=torch.bool, device=device)
            pooled = masked_logits.masked_fill(mask, -torch.inf).softmax(-1) @ contexts
            remainder = readout[:, None, width:].expand(-1, n_dirs, -1)
            full_correction = model.pocket.correction(readout).squeeze(-1)
            masked_correction = model.pocket.correction(torch.cat((pooled, remainder), dim=-1)).squeeze(-1)
            deltas = (masked_correction - full_correction[:, None]) * scale
            predictions = full * scale + mean
            physical = valid.clone()
            physical[:, -1] = False
            assert physical.any(-1).all()
            top = log_weights.masked_fill(~physical, -torch.inf).argmax(-1)

            center, membership = batch["center"], batch["batch"]
            relative = batch["r"] - batch["r"][center[membership]]
            nodes, present = to_dense_batch(relative, membership, batch_size=len(center))
            radii = model.pocket.covalent_radii
            reach = 1.22 * (radii[batch["z"][center]] + radii[9])
            probes = directions * reach[:, None, None]
            distances = (nodes[:, None] - probes[:, :, None]).norm(dim=-1)
            ligands = present & (nodes.norm(dim=-1) > .05)
            clearance = distances.masked_fill(~ligands[:, None], torch.inf).amin(-1)
            open_dir = clearance.masked_fill(~physical, -torch.inf).argmax(-1)

            batch_rows = torch.arange(len(center), device=device)
            error = (predictions - batch["y"]).abs()
            masked_error = (predictions[:, None] + deltas - batch["y"][:, None]).abs()
            n_physical = physical.sum(-1)
            columns = torch.stack([
                n_physical, predictions, error, deltas[batch_rows, top],
                deltas[batch_rows, open_dir], deltas.abs().masked_fill(~physical, 0).sum(-1) / n_physical,
                masked_error[batch_rows, top] - error,
                masked_error[batch_rows, open_dir] - error,
                masked_error.masked_fill(~physical, 0).sum(-1) / n_physical - error,
            ], dim=-1).cpu().numpy()
            for i, index in enumerate(original["index"].tolist()):
                test_rows.append((index, *columns[i]))
                if index in cases:
                    keep = physical[i].cpu().numpy()
                    case_data[index] = {
                        "direction": directions[i].cpu().numpy()[keep],
                        "weight": log_weights[i].exp().cpu().numpy()[keep],
                        "nonspatial_weight": log_weights[i, -1].exp().item(),
                        "clearance": clearance[i].cpu().numpy()[keep],
                        "delta": deltas[i].cpu().numpy()[keep],
                        "radius": reach[i].item(),
                        "fia": predictions[i].item(),
                    }
    finally:
        for handle in handles:
            handle.remove()
    table = pd.DataFrame(test_rows, columns=[
        "index", "n_candidates", "predicted_fia", "unmasked_error",
        "delta_mask_top", "delta_mask_open", "expected_abs_delta_mask_random",
        "error_increase_top", "error_increase_open", "expected_error_increase_random",
    ])
    table["n_candidates"] = table["n_candidates"].astype(int)
    return case_data, table


def molecule_frame(coordinates, heavy):
    """A reproducible frame from the free acid, independent of the prediction."""
    _, _, axes = np.linalg.svd(coordinates[heavy], full_matrices=False)
    for j in range(2):
        projection = coordinates[heavy] @ axes[j]
        if projection[np.argmax(np.abs(projection))] < 0:
            axes[j] *= -1
    axes[2] = np.cross(axes[0], axes[1])
    return axes.T


def longitude_latitude(vectors):
    return np.arctan2(vectors[..., 1], vectors[..., 0]), np.arcsin(np.clip(vectors[..., 2], -1, 1))


def draw_molecule(ax, xyz, z, center, predicted, reference, radius, radii):
    heavy = np.flatnonzero(z > 1)
    scale = np.linalg.norm(xyz[heavy, :2], axis=1).max()
    for i in heavy:
        for j in heavy[heavy > i]:
            separation = np.linalg.norm(xyz[i] - xyz[j])
            if .4 < separation <= 1.22 * (radii[z[i]] + radii[z[j]]):
                ax.plot(xyz[[i, j], 0], xyz[[i, j], 1], color="#adb6bf", lw=1.05, zorder=1)
    palette = {5: "#e8a666", 6: "#4f5964", 7: "#497ab2", 8: "#c35455",
               9: "#229780", 15: "#c47732", 16: "#c19c34", 17: "#548d63", 33: "#9771a5"}
    for i in heavy[np.argsort(xyz[heavy, 2])]:
        ax.scatter(*xyz[i, :2], s=29 if i != center else 78,
                   c=palette.get(z[i], "#8d98a4"), edgecolor="white", linewidth=.55, zorder=3)
    endpoint = predicted[:2] * radius
    ax.plot([0, endpoint[0]], [0, endpoint[1]], lw=1.8, color=MODEL, ls="--", zorder=5)
    if reference is not None:
        endpoint = reference[:2] * radius
        ax.plot([0, endpoint[0]], [0, endpoint[1]], lw=1.8, color=REFERENCE, zorder=5)
        ax.scatter(*endpoint, marker="*", s=85, color=REFERENCE, edgecolor="white", lw=.6, zorder=7)
    ax.scatter(*(predicted[:2] * radius), marker="o", s=103, facecolor="none", edgecolor=MODEL, lw=1.4, zorder=8)
    extent = max(scale * 1.1, radius * 1.2)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.axis("off")


def plot_pair(pair, out, label, radii):
    norm = Normalize(.35, 2.25, clip=True)
    longitude, latitude = np.meshgrid(np.linspace(-np.pi, np.pi, 241), np.linspace(-np.pi / 2, np.pi / 2, 121))
    grid = np.stack([np.cos(latitude) * np.cos(longitude), np.cos(latitude) * np.sin(longitude),
                     np.sin(latitude)], axis=-1)
    fig = plt.figure(figsize=(11.4, 6.15), facecolor="white")
    layout = fig.add_gridspec(2, 3, left=.074, right=.956, bottom=.185, top=.83,
                             wspace=.30, hspace=.43, width_ratios=[1.03, 2.05, 1.20])
    max_delta = max(.15, *(np.max(np.abs(case["delta"])) for case in pair))
    symbols = ("o", "s", "^", "D")
    marks = (MODEL, "#77578b", "#9b68a0", "#755da5")
    for row, case in enumerate(pair):
        xyz, z = case["xyz"], case["z"]
        frame = molecule_frame(xyz, z > 1)
        xyz = xyz @ frame
        reference = case["reference"] @ frame if case["reference"] is not None else None
        directions = case["direction"] @ frame
        radius, center = case["radius"], case["center"]
        top = case["top"]
        structure = fig.add_subplot(layout[row, 0])
        draw_molecule(structure, xyz, z, center, directions[top], reference, radius, radii)
        structure.set_title(f"{chr(97 + row)}  {case['name']}\n{case['id']}  ·  {case['split_label']}",
                            loc="center", fontsize=9.7, color=INK, pad=7)

        sphere = fig.add_subplot(layout[row, 1], projection="mollweide")
        ligands = xyz[np.arange(len(xyz)) != center]
        # Use chunks along latitude to limit the memory footprint for large acids.
        surface = np.vstack([
            np.linalg.norm(strip[:, :, None] * radius - ligands, axis=-1).min(-1)
            for strip in np.array_split(grid, 12)
        ])
        heat = sphere.pcolormesh(longitude, latitude, surface, cmap="cividis", norm=norm,
                                 shading="auto", rasterized=True)
        sphere.grid(color="#f6f6ed", alpha=.36, linewidth=.6)
        sphere.set_xticklabels([])
        sphere.set_yticklabels([])
        sphere.spines["geo"].set_edgecolor("#7d8790")
        sphere.scatter(*longitude_latitude(directions), s=13 + 155 * case["weight"],
                       c=MODEL, alpha=.84, edgecolors="white", linewidths=.65, zorder=3)
        best = np.argsort(-case["weight"], kind="stable")[:4]
        for rank, candidate in enumerate(best[1:], 1):
            sphere.scatter(*longitude_latitude(directions[candidate]), s=51, c=marks[rank],
                           marker=symbols[rank], edgecolors="white", linewidths=.75, zorder=3.5)
        sphere.scatter(*longitude_latitude(directions[top]), s=152, facecolors="none",
                       edgecolors="white", linewidths=3, zorder=4)
        sphere.scatter(*longitude_latitude(directions[top]), s=152, facecolors="none",
                       edgecolors=MODEL, linewidths=1.65, zorder=5)
        if reference is not None:
            sphere.scatter(*longitude_latitude(reference), s=105, c=REFERENCE, marker="*",
                           linewidths=.75, edgecolors="white", zorder=6)
        alignment = f"Direction error {case['angle']:.1f}°" if reference is not None else "Adduct alignment excluded"
        sphere.text(.5, -.11, f"{alignment}  ·  probe radius {radius:.2f} Å",
                    transform=sphere.transAxes, ha="center", va="top", fontsize=8.7, color=INK)

        impact = fig.add_subplot(layout[row, 2])
        positions = np.arange(len(best))
        for i, candidate in enumerate(best):
            value = case["delta"][candidate]
            color = marks[i]
            impact.hlines(i, min(0, value), max(0, value), color=color, linewidth=2.3, zorder=3)
            impact.scatter(value, i, s=25, color=color, marker=symbols[i], zorder=4)
        impact.axvline(0, c="#9ca6af", lw=.7, zorder=2)
        impact.set_yticks(positions, [f"#{i + 1}" for i in positions])
        impact.set_ylim(len(best) - .55, -.55)
        impact.set_xlim(-max_delta * 1.15, max_delta * 1.15)
        impact.set_xlabel("FIA change / kJ mol$^{-1}$", fontsize=8.5, labelpad=4)
        impact.spines[["right", "top", "left"]].set_visible(False)
        impact.tick_params(axis="both", labelsize=8, color="#99a4ab", length=0)
        impact.grid(axis="x", color="#e9edf0", lw=.6)
    cbar_ax = fig.add_axes([.353, .065, .276, .022])
    colorbar = fig.colorbar(heat, cax=cbar_ax, orientation="horizontal", extend="both", ticks=[.5, 1, 1.5, 2])
    colorbar.set_label("Distance to nearest ligand atom / Å", fontsize=9, labelpad=3)
    colorbar.ax.tick_params(labelsize=8, length=2, pad=2)
    colorbar.outline.set_visible(False)
    handles = [
        Line2D([], [], marker="o", ls="", color=MODEL, markerfacecolor="none",
               markersize=7, label="Highest-weight candidate"),
        Line2D([], [], marker="*", ls="", color=REFERENCE, markersize=10, label="Optimized adduct direction"),
        Line2D([], [], marker="o", ls="", color=MODEL, markersize=4, label="Marker area scales with model weight"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .928),
               ncols=3, frameon=False, fontsize=8.7, columnspacing=2.1, handletextpad=.3)
    fig.text(.5, .958, "Fluoride directions around the acceptor", ha="center",
             fontsize=19, color=INK, fontweight="bold")
    fig.text(.487, .852, "Free-acid clearance and model candidates", ha="center", color=INK, fontsize=10)
    fig.text(.828, .852, "Masking one ranked candidate", ha="center", color=INK, fontsize=10)
    for extension in ("pdf", "png"):
        fig.savefig(out / f"direction_maps_{label}.{extension}", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("reports/pocket/directional_maps"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    device = torch.device(args.device)
    recipe = json.loads(RECIPE.read_text())
    entry, = [model for model in recipe["models"] if "vector-norm-pose" in model["path"]]
    path = (RECIPE.parent / entry["path"]).resolve()
    assert checksum(path) == entry["sha256"]
    model, checkpoint = load_checkpoint(path, device)
    data = Molecules(DATA, cutoff=checkpoint["model_config"]["cutoff"])
    assert checkpoint["data_sha256"] == data.sha256
    with np.load(TARGETS, allow_pickle=False) as reference:
        assert reference["acid_sha256"].item() == data.sha256
        assert np.array_equal(reference["mol_id"], data.ids)
        assert reference["frame"].item() == "donors"
        targets = reference["pose"]

    indices = pd.Index(data.ids).get_indexer(CASES)
    assert (indices >= 0).all()
    selected = sorted(set(data.splits["test"]) | set(indices))
    loader = DataLoader(Subset(data, selected), batch_size=48, collate_fn=collate)
    details, metrics = score(model, loader, device, checkpoint, set(indices))
    metrics["Compound"] = data.ids[metrics["index"]]
    test = metrics[data.labels[metrics["index"]] == "test"].copy()
    metadata = pd.read_csv(DATA.parent / "FIA49k.csv.gz", usecols=["Compound", "ca_class", "denticity_class"])
    test = test.merge(metadata, on="Compound", validate="one_to_one")
    original = pd.read_csv(path.parent / "test.csv").set_index("mol_id").loc[test["Compound"]]
    np.testing.assert_allclose(test["predicted_fia"], original["y_pred"], rtol=0, atol=.003)

    args.output.mkdir(parents=True, exist_ok=True)
    test.to_csv(args.output / "test_masking.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    rows = []
    for label, subset in [("All main-test acids", test), ("P(III)", test[test.ca_class.eq("P(III)")]),
                          ("Tridentate", test[test.denticity_class.eq("tri")])]:
        for kind, delta_column, error_column in [
            ("Highest weight", "delta_mask_top", "error_increase_top"),
            ("Maximum clearance", "delta_mask_open", "error_increase_open"),
            ("Uniform random (expected)", "expected_abs_delta_mask_random", "expected_error_increase_random"),
        ]:
            rows.append(dict(cohort=label, n=len(subset), removed=kind,
                             mean_absolute_prediction_change=subset[delta_column].abs().mean(),
                             mean_absolute_error_increase=subset[error_column].mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(args.output / "masking_summary.csv", index=False)

    cases, case_rows, candidates = [], [], []
    for index, (mol_id, name) in zip(indices, CASES.items()):
        item, values = data[int(index)], details[index]
        reference = targets[index, :3] if targets[index, 3] == 1 else None
        center = item["center"]
        xyz = item["r"].numpy().astype(float)
        xyz = xyz - xyz[center]
        top, open_dir = int(values["weight"].argmax()), int(values["clearance"].argmax())
        top_angle = angle(values["direction"][top], reference) if reference is not None else np.nan
        open_angle = angle(values["direction"][open_dir], reference) if reference is not None else np.nan
        values.update(id=mol_id, name=name, center=center, xyz=xyz, z=item["z"].numpy(),
                      reference=reference, top=top, angle=top_angle,
                      split_label={"train": "training illustration", "test": "held-out test"}[data.labels[index]])
        cases.append(values)
        case_rows.append(dict(Compound=mol_id, role=values["split_label"], reference_eligible=reference is not None,
                              probe_radius=values["radius"],
                              direction_error_deg=top_angle, clearance_rule_error_deg=open_angle,
                              reference_FIA=data.y[index], predicted_FIA=values["fia"],
                              masked_top_FIA_change=values["delta"][top], nonspatial_weight=values["nonspatial_weight"]))
        for rank, i in enumerate(np.argsort(-values["weight"], kind="stable"), 1):
            x, y, z = values["direction"][i]
            candidates.append(dict(Compound=mol_id, rank=rank, x=x, y=y, z=z,
                                   weight=values["weight"][i], clearance_angstrom=values["clearance"][i],
                                   masking_FIA_change=values["delta"][i],
                                   angle_to_adduct_deg=angle(values["direction"][i], reference) if reference is not None else np.nan))
    pd.DataFrame(case_rows).to_csv(args.output / "direction_cases.csv", index=False)
    pd.DataFrame(candidates).to_csv(args.output / "candidate_directions.csv", index=False)
    radii = model.pocket.covalent_radii.detach().cpu().numpy()
    plot_pair(cases[:2], args.output, "cages", radii)
    plot_pair(cases[2:], args.output, "held_out", radii)
    print(pd.DataFrame(case_rows).to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
