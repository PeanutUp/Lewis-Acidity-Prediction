"""Audit steric baselines, joint direction/FIA errors, and adduct information."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import spearmanr
import torch
from torch.utils.data import DataLoader, Subset
from torch_geometric.utils import to_dense_batch

from lewis_acidity.binding_study import aligned_files, paired_interval
from lewis_acidity.data import Molecules, collate
from lewis_acidity.pocket import candidate_directions


RESULT = Path("reports/pocket/claim_evidence")
DATA = Path(".data/la-PBEh3c.npz")
TARGETS = Path(".data/pocket-donor-poses.npz")
MODEL = Path("runs/vector-norm-pose-s1")
P_NAME = "P(III)"
ANGLE_CUTOFF = 15
FIA_CUTOFF = 20


@torch.inference_mode()
def steric_controls(dataset, indices, target):
    table = Chem.GetPeriodicTable()
    covalent = torch.tensor([0.] + [table.GetRcovalent(z) for z in range(1, 119)])
    vdw = torch.tensor([0.] + [table.GetRvdw(z) for z in range(1, 119)])
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=64, collate_fn=collate)
    rows = []
    for batch in loader:
        z, center, membership = (batch[k] for k in ["z", "center", "batch"])
        relative = batch["r"] - batch["r"][center[membership]]
        nodes, present = to_dense_batch(relative, membership, batch_size=len(center))
        elements, _ = to_dense_batch(z, membership, batch_size=len(center))
        sums = covalent[elements] + covalent[z[center]][:, None]
        directions, valid = candidate_directions(nodes, sums, present)
        valid[:, -1] = False
        radius = 1.22 * (covalent[z[center]] + covalent[9])
        probes = radius[:, None, None] * directions
        distances = (nodes[:, None] - probes[:, :, None]).norm(dim=-1)
        ligands = present & (nodes.norm(dim=-1) > .05)
        surface_gap = distances - vdw[elements][:, None, :] - vdw[9]
        winners = [
            score.masked_fill(~ligands[:, None], torch.inf).amin(dim=-1).masked_fill(~valid, -torch.inf).argmax(-1)
            for score in (distances, surface_gap)
        ]
        index = batch["index"].numpy()
        angle = torch.rad2deg((directions * torch.as_tensor(target[index, :3])[:, None]).sum(-1).clamp(-1., 1.).acos())
        selections = torch.stack([angle[torch.arange(len(index)), winner] for winner in winners], dim=1)
        rows.extend(zip(index, *selections.numpy().T))
    return pd.DataFrame(rows, columns=["index", "replicated_clearance_deg", "vdw_clearance_deg"]).set_index("index")


def rate_bootstrap(data, cutoff, residual):
    # Use the rate of large FIA errors conditional on a correctly predicted angle.
    selected = data[data.learned_deg.le(cutoff)]
    is_p = selected.ca_class.eq(P_NAME)
    high = selected.fia_absolute_error.ge(residual)
    by_group = pd.DataFrame({"p_high": is_p & high, "p_n": is_p,
                             "other_high": ~is_p & high, "other_n": ~is_p},
                            index=selected.index).groupby(selected.group).sum()
    matrix = by_group.to_numpy()
    total = matrix.sum(axis=0)
    ratio = total[0] / total[1] / (total[2] / total[3])
    rng = np.random.default_rng(20261202)
    trials = rng.multinomial(len(matrix), np.full(len(matrix), 1 / len(matrix)), size=2000) @ matrix
    valid = (trials[:, [1, 2, 3]] > 0).all(axis=1)
    trials = trials[valid]
    ratios = trials[:, 0] / trials[:, 1] / (trials[:, 2] / trials[:, 3])
    lo, hi = np.quantile(ratios, [.025, .975])
    return dict(angle_limit_deg=cutoff, fia_error_cutoff=residual, p_high=int(total[0]), p_n=int(total[1]),
                other_high=int(total[2]), other_n=int(total[3]), risk_ratio=ratio, risk_ratio_ci95_low=lo,
                risk_ratio_ci95_high=hi)


def chart(data):
    ink, accent, other = "#23313b", "#ae572d", "#677c8e"
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": ink, "text.color": ink,
                         "font.size": 9, "pdf.fonttype": 42})
    fig, (ax, rx) = plt.subplots(1, 2, figsize=(8.7, 3.75), layout="constrained",
                                 gridspec_kw={"width_ratios": [1.55, 1]})
    p = data.ca_class.eq(P_NAME)
    ax.scatter(data.loc[~p, "learned_deg"], data.loc[~p, "fia_absolute_error"],
               s=8, alpha=.20, color=other, lw=0, rasterized=True, label="Other centers")
    ax.scatter(data.loc[p, "learned_deg"], data.loc[p, "fia_absolute_error"],
               s=14, alpha=.78, color=accent, lw=0, label=P_NAME)
    for axis_line, cutoff in [(ax.axvline, ANGLE_CUTOFF), (ax.axhline, FIA_CUTOFF)]:
        axis_line(cutoff, ls=(0, (4, 4)), color="#7f8a92", lw=.8, zorder=0)
    ax.set(yscale="symlog", xlim=(-2, 182), ylim=(0, data.fia_absolute_error.max() * 1.09),
           xticks=[0, 30, 60, 90, 120, 150, 180], yticks=[0, 5, 10, 20, 50, 100],
           xlabel="Coordination-direction error / degrees", ylabel="Absolute FIA error / kJ mol$^{-1}$")
    ax.set_yticklabels(["0", "5", "10", "20", "50", "100"])
    ax.legend(loc="upper right", frameon=False, markerscale=1.3)
    ax.set_title("(a) Direction and affinity on the same molecules", pad=8, loc="left")

    for is_p, name, color, offset in [(p, P_NAME, accent, -.16), (~p, "Other centers", other, .16)]:
        for row, regime in enumerate([data.learned_deg.le(ANGLE_CUTOFF), data.learned_deg.gt(ANGLE_CUTOFF)]):
            values = data.loc[is_p & regime, "fia_absolute_error"].ge(FIA_CUTOFF)
            share = values.mean()
            rx.barh(row + offset, share, color=color, height=.24)
            rx.text(share + .010, row + offset, f"{values.sum()}/{len(values):,}",
                    color=color, va="center", fontsize=8.5)
    rx.set(xlim=(0, .34), ylim=(1.57, -.57), yticks=[0, 1],
           yticklabels=["≤ 15°", "> 15°"], xlabel="Share with FIA error ≥ 20 kJ mol$^{-1}$")
    rx.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    rx.set_title("(b) Large FIA errors by angle regime", pad=8, loc="left")
    rx.grid(axis="x", color="#e6ebef", lw=.7, zorder=0)
    rx.set_axisbelow(True)
    for axis in (ax, rx):
        axis.spines[["top", "right"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(RESULT / f"joint_direction_fia_errors.{ext}", dpi=250)
    plt.close(fig)


def binding_contrasts(metadata, directions):
    results = []
    aligned_results = []
    arms = {"acid": "acid", "geometry_charge": "acid_adduct_geometry_charge",
            "energy": "acid_adduct_energy"}
    sources = {
        "official": ("runs/binding-input-controls-test", DATA),
        "scaffold": ("runs/binding-scaffold-input-controls", Path(".data/scaffold-PBEh3c.npz")),
    }
    for split, (folder, path) in sources.items():
        with np.load(path, allow_pickle=False) as file:
            keep = file["split"] == "test"
            truth = pd.Series(file["y"][keep], index=file["mol_id"][keep])
        frames, _ = aligned_files([Path(folder) / v for v in arms.values()], "test", truth)
        errors = pd.DataFrame({name: (frame.y_pred - truth).abs() for name, frame in zip(arms, frames)})
        cohort = metadata.loc[truth.index]
        for grouping in ["ca_class", "denticity_class"]:
            for name, selected in cohort.groupby(grouping):
                sample = errors.loc[selected.index]
                contrast = sample.geometry_charge - sample.energy
                (lo, hi), count = paired_interval(contrast, selected.group)
                results.append(dict(split=split, grouping=grouping, cohort=name, n=len(sample), groups=count,
                                    acid_mae=sample.acid.mean(), geometry_charge_mae=sample.geometry_charge.mean(),
                                    energy_mae=sample.energy.mean(), energy_gain_vs_geometry_charge=contrast.mean(),
                                    ci95_low=lo, ci95_high=hi))
        if split == "official":
            aligned = directions[directions.learned_deg.le(ANGLE_CUTOFF)]
            for name, chemistries in [(P_NAME, aligned.ca_class.eq(P_NAME)),
                                      ("other centers", ~aligned.ca_class.eq(P_NAME))]:
                for regime, selected in [
                    ("all accurate directions", aligned.loc[chemistries]),
                    ("accurate directions, large direct-FIA error",
                     aligned.loc[chemistries & aligned.fia_absolute_error.ge(FIA_CUTOFF)]),
                ]:
                    sample = errors.loc[selected.index]
                    contrast = sample.geometry_charge - sample.energy
                    (lo, hi), count = paired_interval(contrast, selected.group)
                    aligned_results.append(dict(cohort=name, regime=regime, n=len(sample), groups=count,
                                                acid_mae=sample.acid.mean(),
                                                geometry_charge_mae=sample.geometry_charge.mean(),
                                                energy_mae=sample.energy.mean(),
                                                energy_gain_vs_geometry_charge=contrast.mean(),
                                                ci95_low=lo, ci95_high=hi))
    return pd.DataFrame(results), pd.DataFrame(aligned_results)


def main():
    torch.set_num_threads(4)
    RESULT.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(".data/FIA49k.csv.gz", usecols=["Compound", "ca_class", "denticity_class",
                                                         "ligand_smiles"]).set_index("Compound")
    group = pd.read_csv("reports/grouped_scaffold/manifest.csv", usecols=["Compound", "group_key"]).set_index("Compound")
    metadata["group"] = group.group_key.fillna(metadata.ligand_smiles).reindex(metadata.index)
    metadata["group"] = metadata.group.fillna(metadata.ligand_smiles)
    metadata["group"] = metadata.group.fillna(pd.Series(metadata.index, index=metadata.index))
    cases = pd.read_csv(MODEL / "test_directions.csv").set_index("Compound", verify_integrity=True)
    pool = Molecules(DATA)
    indices = cases["index"].to_numpy()
    assert np.array_equal(pool.ids[indices], cases.index) and (pool.labels[indices] == "test").all()
    with np.load(TARGETS, allow_pickle=False) as labels:
        assert (labels["pose"][indices, 3] == 1).all() and labels["acid_sha256"].item() == pool.sha256
        assert np.array_equal(labels["mol_id"], pool.ids)
        baseline = steric_controls(pool, indices, labels["pose"])
    cases["vdw_clearance_deg"] = baseline.loc[indices, "vdw_clearance_deg"].to_numpy()
    # Tied, symmetry-equivalent clearance candidates can differ in FP rounding.
    check = baseline.loc[indices, "replicated_clearance_deg"].to_numpy()
    print("Archived vs recalculated nuclear-clearance median:", cases.clearance_deg.median(), np.median(check))
    np.testing.assert_allclose(np.median(check), cases.clearance_deg.median(), atol=.5, rtol=0)
    truth = pd.Series(pool.y[pool.splits["test"]], index=pool.ids[pool.splits["test"]])
    _, prediction = aligned_files([MODEL], "test", truth)
    cases["fia_absolute_error"] = (prediction.y_pred - truth).abs()
    cases["group"] = metadata.group
    assert cases[["fia_absolute_error", "group", "vdw_clearance_deg"]].notna().all().all()
    cases.to_csv(RESULT / "molecule_errors.csv.gz", compression={"method": "gzip", "mtime": 0})

    summaries = []
    for name, sample in [("all", cases), (P_NAME, cases[cases.ca_class.eq(P_NAME)]),
                         ("tridentate", cases[cases.denticity_class.eq("tri")])]:
        for key in ["learned_deg", "clearance_deg", "vdw_clearance_deg", "nearest_deg"]:
            angle = sample[key]
            difference = sample[key].le(45).astype(float) - sample.learned_deg.le(45).astype(float)
            (lo, hi), n = paired_interval(difference, sample.group)
            summaries.append(dict(cohort=name, method=key, n=len(sample), groups=n, median_deg=angle.median(),
                                  fraction_within_45=angle.le(45).mean(), method_minus_model_fraction=difference.mean(),
                                  ci95_low=lo, ci95_high=hi))
    angle_summary = pd.DataFrame(summaries)
    angle_summary.to_csv(RESULT / "steric_direction_comparisons.csv", index=False)

    cases["accurate_direction"] = cases.learned_deg.le(ANGLE_CUTOFF)
    cases["large_fia_error"] = cases.fia_absolute_error.ge(FIA_CUTOFF)
    composition = cases.groupby(["accurate_direction", "large_fia_error", "ca_class"]).size().rename("n")
    composition.to_csv(RESULT / "joint_quadrant_composition.csv")
    sensitivity = pd.DataFrame(
        [rate_bootstrap(cases, angle, fia) for angle in [10, 15, 30] for fia in [15, 20, 25]]
    )
    sensitivity.to_csv(RESULT / "piii_enrichment_threshold_sensitivity.csv", index=False)
    for name, sample in [("overall", cases), (P_NAME, cases[cases.ca_class.eq(P_NAME)])]:
        print(name, "Spearman rho", round(spearmanr(sample.learned_deg, sample.fia_absolute_error).statistic, 4))
    print(angle_summary.round(4).to_string(index=False))
    print(sensitivity.round(3).to_string(index=False))
    chart(cases)
    energy, aligned_energy = binding_contrasts(metadata, cases)
    aligned_energy.to_csv(RESULT / "binding_energy_by_direction_regime.csv", index=False)
    print(aligned_energy.round(3).to_string(index=False))
    energy.to_csv(RESULT / "binding_energy_increment_by_cohort.csv", index=False)
    for split, block in energy[energy.grouping.eq("ca_class")].groupby("split"):
        ranked = block.sort_values("energy_gain_vs_geometry_charge", ascending=False)
        print(split, "cohort gain range", ranked.energy_gain_vs_geometry_charge.min(), ranked.energy_gain_vs_geometry_charge.max())
        print(ranked[["cohort", "n", "energy_gain_vs_geometry_charge", "ci95_low", "ci95_high"]].round(2).head(6).to_string(index=False))


if __name__ == "__main__":
    main()
