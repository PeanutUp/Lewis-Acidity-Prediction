"""One evidence-linked article body shared by both journal variants."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
TITLE='Learning Directional Coordination Environments for Lewis Acidity Prediction'
CORE_CLAIM = (
    'Free-acid geometry encodes a learnable fluoride coordination direction '
    'that can improve gas-phase FIA prediction.'
)
AUTHOR_NAMES = ('Simin Huang', 'Shenqi Zong', 'Han Chen', 'Shaoguang Zhang')
CORRESPONDING_AUTHOR = AUTHOR_NAMES[-1]
CORRESPONDING_DEPARTMENT = 'Department of Chemistry'
CORRESPONDING_EMAIL = 'sgzhang@tsinghua.edu.cn'
AFFILIATIONS = {
    'digital_discovery': 'Tsinghua University, Beijing, China',
    'jcim': 'Tsinghua University, Beijing 100084, China',
}
CORRESPONDENCE = f'{CORRESPONDING_DEPARTMENT}. Email: {CORRESPONDING_EMAIL}'
MARKED_BYLINE = ', '.join(AUTHOR_NAMES[:-1]) + f', and {CORRESPONDING_AUTHOR}*'
PROJECT_URL = 'https://github.com/PeanutUp/Lewis-Acidity-Prediction'
DATA_SOURCES = (
    ('FIA49k targets', 'https://doi.org/10.6084/m9.figshare.24635136.v1'),
    ('geometries', 'https://doi.org/10.6084/m9.figshare.24635157.v1'),
    ('released FIA-GNN predictions', 'https://doi.org/10.6084/m9.figshare.24635187.v1'),
)
DATA_AVAILABILITY = (
    ', '.join(f'{name} ({url})' for name, url in DATA_SOURCES[:-1])
    + f', and {DATA_SOURCES[-1][0]} ({DATA_SOURCES[-1][1]}) '
    + 'are available from Figshare under CC BY 4.0. [11–13] '
    + f'Preparation, training and analysis code and archived artifacts are available at {PROJECT_URL}. '
    + 'The repository provides instructions for retrieving the source data and restoring the frozen '
    + 'checkpoints, prediction tables and split manifests. The accompanying information describes '
    + 'dataset provenance, model configurations, and additional evaluations.'
)
SUPPORTING_DESCRIPTION = (
    'Dataset and geometry provenance, partition definitions, neural configurations, seed and ensemble '
    'errors, probe and alignment protocols, steric controls, paired uncertainty, molecular '
    'structures, geometry-source tests, and binding-input comparisons'
)
AI_ACKNOWLEDGEMENT = (
    'OpenAI Codex assisted with drafting and editing the manuscript and with developing and running '
    'the experiment and analysis scripts.'
)
REFS=[
'L. M. Sigmund, S. Sowndarya S. V., A. Albers, P. Erdmann, R. S. Paton and L. Greb. Predicting Lewis Acidity: Machine Learning the Fluoride Ion Affinity of p-Block-Atom-Based Molecules. Angew. Chem. Int. Ed. 2024, 63, e202401084. https://doi.org/10.1002/anie.202401084.',
'P. Erdmann, J. Leitner, J. Schwarz and L. Greb. An Extensive Set of Accurate Fluoride Ion Affinities for p-Block Element Lewis Acids and Basic Design Principles for Strong Fluoride Ion Acceptors. ChemPhysChem 2020, 21, 987–994. https://doi.org/10.1002/cphc.202000244.',
'J. Fenogli, L. Grimaud and R. Vuilleumier. Constructing and explaining machine learning models for the exploration and design of boron-based Lewis acids. Digital Discovery 2025, 4, 3623–3634. https://doi.org/10.1039/D5DD00212E.',
'V. Garcia Satorras, E. Hoogeboom and M. Welling. E(n) Equivariant Graph Neural Networks. Proceedings of ICML, PMLR 2021, 139, 9323–9332. https://proceedings.mlr.press/v139/satorras21a.html.',
'J. Gasteiger, S. Giri, J. T. Margraf and S. Günnemann. Fast and Uncertainty-Aware Directional Message Passing for Non-Equilibrium Molecules. arXiv 2020, 2011.14115. https://doi.org/10.48550/arXiv.2011.14115.',
'K. T. Schütt, P.-J. Kindermans, H. E. Sauceda, S. Chmiela, A. Tkatchenko and K.-R. Müller. SchNet: A continuous-filter convolutional neural network for modeling quantum interactions. Advances in Neural Information Processing Systems 2017, 30. https://papers.nips.cc/paper_files/paper/2017/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html.',
'R. Ramakrishnan, P. O. Dral, M. Rupp and O. A. von Lilienfeld. Big Data Meets Quantum Chemistry Approximations: The Δ-Machine Learning Approach. J. Chem. Theory Comput. 2015, 11, 2087–2096. https://doi.org/10.1021/acs.jctc.5b00099.',
'Y. Zhu, J. Hwang, K. Adams, Z. Liu, B. Nan, B. Stenfors, Y. Du, J. Chauhan, O. Wiest, O. Isayev, C. W. Coley, Y. Sun and W. Wang. Learning Over Molecular Conformer Ensembles: Datasets and Benchmarks. ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/7eb6233e02f7d9efbb84acd839a996fb-Abstract-Conference.html.',
'M. Lehmann, S. N. Balogun, M. Reimann and M. Kaupp. The Fluoride Ion Affinity Revisited: Do We Need the Anchor-Point Approach? Chem. Eur. J. 2025, 31, e202404662. https://doi.org/10.1002/chem.202404662.',
'A. Mahdian, K. Laasonen and K. Farshadfar. Quantifying Base-Dependent Lewis Acidity in Substituted Boranes through DFT and Machine Learning. Inorg. Chem. 2026, 65, 25557–25566. https://doi.org/10.1021/acs.inorgchem.6c04676.',
'L. M. Sigmund. FIA49k.csv.gz. Figshare, version 1, 2024. https://doi.org/10.6084/m9.figshare.24635136.v1.',
'L. M. Sigmund. FIA49k.zip. Figshare, version 1, 2024. https://doi.org/10.6084/m9.figshare.24635157.v1.',
'L. M. Sigmund. FIA49k_predictions.csv.gz. Figshare, version 1, 2024. https://doi.org/10.6084/m9.figshare.24635187.v1.',
'RDKit: Open-source cheminformatics, version 2026.09.2. https://www.rdkit.org/.',
'F. Pedregosa et al. Scikit-learn: Machine Learning in Python. J. Mach. Learn. Res. 2011, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html.',
'D. Bhattacharya, Y. Liu, V. R. Cooper and W. F. Reinhart. Accelerating proton affinity prediction with multi-fidelity machine learning. Digital Discovery 2026, in press. https://doi.org/10.1039/D6DD00362A.',
'T. Z. Kirsch, T. J. Hannah and S. S. Chitnis. Influence of Pnictogen and Ligand Framework on the Lewis Acidity and Steric Environment in Pnictogen Pincer Complexes. Chem. Eur. J. 2025, 31, e202403258. https://doi.org/10.1002/chem.202403258.',
'P. van Gerwen, K. R. Briling, C. Bunne, V. R. Somnath, R. Laplaza, A. Krause and C. Corminboeuf. 3DReact: Geometric Deep Learning for Chemical Reactions. J. Chem. Inf. Model. 2024, 64, 5771–5785. https://doi.org/10.1021/acs.jcim.4c00104.',
'Q. Zhao, D. M. Anstine, O. Isayev and B. M. Savoie. Δ² machine learning for reaction property prediction. Chem. Sci. 2023, 14, 13392–13401. https://doi.org/10.1039/D3SC02408C.'
'Y. Wang et al. Enhancing geometric representations for molecules with equivariant vector-scalar interactive message passing. Nat. Commun. 2024, 15, 313. https://doi.org/10.1038/s41467-023-43720-2.',
'S.-C. Li, H. Wu, A. Menon, K. A. Spiekermann, Y.-P. Li and W. H. Green. When Do Quantum Mechanical Descriptors Help Graph Neural Networks to Predict Chemical Properties? J. Am. Chem. Soc. 2024, 146, 23103–23120. https://doi.org/10.1021/jacs.4c04670.',
'X. Chen, Z.-J. Zhang, X. Hong and L. Ackermann. Integrating a multitask graph neural network with DFT calculations for site-selectivity prediction of arenes and mechanistic knowledge generation. Nat. Synth. 2025, 4, 877–887. https://doi.org/10.1038/s44160-025-00770-2.',
'L. Falivene et al. SambVca 2. A Web Tool for Analyzing Catalytic Pockets with Topographic Steric Maps. Organometallics 2016, 35, 2286–2293. https://doi.org/10.1021/acs.organomet.6b00371.',
]


def content():
    if json.loads((ROOT / 'reports/neural/status.json').read_text())['partial']:
        raise RuntimeError('The manuscript requires all declared experiments')

    def read(name):
        return pd.read_csv(ROOT / 'reports' / name)

    matched = read('pocket/fia_gnn_matched_comparison.csv').set_index('cohort')
    ablations = read('pocket/vector_metrics.csv').query("cohort == 'overall'").set_index(['split', 'arm'])
    angles = read('pocket/claim_evidence/steric_direction_comparisons.csv').set_index(['cohort', 'method'])
    binding = read('pocket/claim_evidence/binding_energy_by_direction_regime.csv').set_index(['cohort', 'regime'])
    centers = read('pocket/claim_evidence/binding_energy_increment_by_cohort.csv')
    centers = centers.query("split == 'official' and grouping == 'ca_class'").set_index('cohort')
    cages = read('chemistry/coordination_cases.csv').set_index('Compound')
    cases = read('chemistry/molecular_cases.csv').set_index('Compound')
    direction_errors = read('pocket/directional_maps/direction_cases.csv').set_index('Compound')
    masks = read('pocket/directional_maps/masking_summary.csv').query("cohort == 'All main-test acids'").set_index('removed')
    plot_cases = read('pocket/directional_maps/positive_cases.csv').set_index('Compound')
    enrichment = read('pocket/claim_evidence/piii_enrichment_threshold_sensitivity.csv')
    enrichment = enrichment.query('angle_limit_deg == 15 and fia_error_cutoff == 20').iloc[0]
    shifts = read('binding_response/archived_denticity_adjustment.csv').set_index('outcome')

    test = matched.loc['test']
    all_angles = angles.loc['all']
    b, p_cage = cages.loc[['B_3_ZT009074', 'P_3_ZT017132']].itertuples(index=False)
    phenyl_p = direction_errors.loc['P_3_B014413']
    difficult_p = binding.loc['P(III)', 'accurate directions, large direct-FIA error']
    abstract = (
        'Gas-phase fluoride ion affinity (FIA) measures the enthalpy released when a Lewis acid binds fluoride, '
        'and screening large libraries calls for predictions from the free acid alone. '
        'We introduce virtual fluoride probes that sample the ligand environment around the acceptor and train a '
        'three-dimensional graph neural network to recognize the coordination direction found in optimized adducts. '
        f'An ensemble incorporating this model achieves a mean absolute error of {test.pbeh_ensemble_mae:.2f} '
        'kJ mol−1 on the FIA49k main test from a single free-acid geometry. '
        'Direction predictions agree with held-out adducts, and explicit binding calculations improve affinity estimates '
        'for difficult acids, including P(III) compounds whose coordination direction is already well predicted.'
    )

    blocks = []

    def h(text, level=1):
        blocks.append(('h', level, text))

    def p(text):
        blocks.append(('p', text))

    def fig(name, caption):
        count = sum(block[0] == 'figure' for block in blocks) + 1
        blocks.append(('figure', name, f'Figure {count}. {caption}'))

    h('Introduction')
    p('Fluoride ion affinity (FIA) measures the enthalpy released when a Lewis acid binds fluoride in the gas phase. [1,2] '
      'The ligands set the shape of the site that fluoride encounters. A bridge across a ring can crowd one side of the '
      'acceptor, and a tether can hold several donors at characteristic angles. Substituents can also change the electronic '
      'environment at the acceptor through the ligand framework. Both the structure of the free acid and the relaxation of '
      'the adduct contribute to the affinity. [3,17]')
    p('FIA-GNN showed that much of this property can be predicted from molecular connectivity. [1] Three-dimensional '
      'graphs add distances between atoms that may be far apart along the bonds and describe how donors surround an '
      'acceptor. [4,5,20] Examples from chemical prediction show that the value of extra structural or quantum information '
      'depends on the property, and that auxiliary targets can guide a model toward chemically meaningful predictions. [21,22]')
    p('For FIA screening, the free-acid structure is available before the position of fluoride is known. We represent '
      'this missing interaction partner with virtual probes around the acceptor. Optimized adducts teach the network how '
      'to weight the candidate directions, and the fitted model predicts both FIA and a coordination direction from the '
      'free acid. We first examine prediction across coordination environments, then test what the probes learn, and '
      'finally ask what an explicit binding calculation adds when the coordination direction is already well predicted.')

    h('Computational methods')
    h('Dataset and problem formulation', 2)
    p('We used the gas-phase FIA49k reference affinities, calculated at RI-DSD-BLYP-D3(BJ)/def2-QZVPP on optimized '
      'PBEh-3c structures. [1,11,12] Each direct prediction takes one optimized structure of the free acid, its atom '
      'types and the index of the fluoride acceptor. The official main test measures performance on 6,732 acids. '
      'Five further test sets cover crystallographic structures, ring-constrained molecules and published catalysts. '
      'We aligned the released FIA-GNN predictions to the same molecules and target values. [13] A subset of the '
      'official test contains complete ligand-scaffold combinations absent from training and validation. '
      'The Supporting Information also describes a separate split by ligand-scaffold combination.')

    h('Acceptor-centered virtual fluoride probes', 2)
    p('Figure 1 follows a free acid through the model. Starting at the acceptor, we use vectors to nearby donors and '
      'their opposites, normals to pairs of donor vectors, and a vector opposite to the mean donor direction as '
      'candidate orientations. A virtual fluoride probe sits at a fixed radius along each candidate. The radius is '
      '1.22 times the sum of the acceptor and fluoride covalent radii. A probe therefore samples the ligand atoms '
      'that would surround fluoride on that side of the acceptor.')
    fig('probe_architecture', 'Architecture of the virtual fluoride probe model. A graph encoder describes the free acid, '
        'and the probe module gathers the atom features around each candidate direction. The weighted probe features '
        'supply a correction to the molecular FIA estimate. An aligned adduct supplies a direction target during training. '
        'At inference the model returns one FIA estimate and the highest-weight physical candidate. The schematic shows '
        'example probe locations around the acceptor.')
    p('A ViSNet encoder gives every atom scalar and vector features. [20] For each probe, we collect the scalar '
      'features in smooth shells around the virtual fluoride and project the acceptor vectors along the probe direction. '
      'A small network scores the resulting contexts. Their normalized weights determine how much each context '
      'contributes to a correction to the whole-molecule prediction. The most highly weighted physical candidate gives '
      'the predicted direction. This construction keeps the FIA estimate invariant to rotation and lets the predicted '
      'direction rotate with the molecular coordinates.')

    h('Adduct-guided representation learning', 2)
    p('The optimized free acid and adduct can have different orientations in their coordinate files. We place their '
      'acceptors at the origin and find a rigid rotation that aligns corresponding atoms, with the greatest weight on '
      'the donor shell. The acceptor-to-fluoride vector of the aligned adduct defines the reference direction. During '
      'training, candidates nearer to this direction receive more weight in an auxiliary cross-entropy loss. The FIA '
      'loss is the absolute error on the normalized affinity.')
    p('Direction supervision uses training molecules that pass checks on donor alignment and acceptor-to-fluoride '
      'distance. We apply the same checks to the direction evaluation on held-out molecules. FIA is available and '
      'scored for the full test set. This separates the goal of predicting a binding enthalpy from the auxiliary task '
      'of recovering the direction in a relaxed adduct.')

    h('Evaluation and quantum-assisted refinement', 2)
    p('We compare three probe variants on the same ViSNet backbone and training seed. The isotropic control removes '
      'the angular dependence of the probe distances and vector features. The directional variant keeps it, and the '
      'supervised variant additionally learns from the aligned fluoride direction. The six-member screening ensemble '
      'combines three DimeNet++ models, two EGNN models and the supervised ViSNet. Its nonnegative weights are selected '
      'using validation predictions with ligand-scaffold grouping. [4,5,20]')
    p('For the direction comparison, two geometry-only rules rank the same probe positions by the distance to the '
      'nearest ligand nucleus or by the smallest gap between fluoride and ligand van der Waals surfaces. The '
      'SambVca maps show the height of the occupied ligand surface in a bond-aligned view. [17,23] To assess whether '
      'the network uses a candidate for affinity prediction, we remove that candidate from the pooling operation and '
      'renormalize the remaining weights with the structure and model fixed.')
    p('To examine why affinity errors persist, we pair the direction error and FIA error of the same supervised ViSNet '
      'model molecule by molecule. A separate set of gradient-boosting regressors shares the training procedure and '
      'free-acid features, while receiving optimized adduct geometry and charges or the PBEh-3c FIA of the acid and '
      'adduct. We compare the resulting errors on matched molecules. Ligand-scaffold groups are resampled for paired '
      'confidence intervals. Further comparisons with learned corrections to low-level FIA are provided in the '
      'Supporting Information. [7,15]')

    h('Results and discussion')
    h('Geometry-aware prediction across diverse coordination environments', 2)
    p(f'The direct screening ensemble attains an MAE of {test.pbeh_ensemble_mae:.2f} kJ mol−1 on the main test. '
      f'Across the five additional test sets its pooled error is {matched.loc["external pooled", "pbeh_ensemble_mae"]:.2f} '
      'kJ mol−1. The ensemble has lower error than the connectivity predictor on each published test set. '
      'Four-membered-ring acids are among the groups that improve, and the double macrocycles remain the most difficult '
      'group. The Supporting Information reports all splits and the performance of each model family.')
    p(f'On the {matched.loc["unseen scaffold combinations", "n"]:,} official test acids with unseen complete '
      f'ligand-scaffold combinations the ensemble reaches {matched.loc["unseen scaffold combinations", "pbeh_ensemble_mae"]:.2f} '
      'kJ mol−1. Tri- and monodentate acids coexist in 17 acceptor classes. Within this chemical comparison, the '
      f'adjusted tridentate contrast is {shifts.loc["heavy-atom displacement", "adjusted_tri_minus_mono"]:.2f} Å '
      'in the change of heavy-atom pair distances and '
      f'+{shifts.loc["DimeNet++ absolute error", "adjusted_tri_minus_mono"]:.2f} kJ mol−1 in absolute DimeNet++ error. '
      'Thus a ligand framework can move relatively little overall and still present a difficult prediction problem. '
      'The local arrangement of donors and ring substituents offers a more specific way to examine these structures.')
    h('Learning directional coordination environments with virtual fluoride probes', 2)
    p('The tethered boron and phosphorus acids in Figure 2 illustrate how a ligand framework shapes the space around '
      'the acceptor. In each optimized adduct, the fluorine lies on the side with greater clearance from the opposite '
      'ring backbone. The original donors also adjust locally. '
      f'At boron, their angle sum decreases from {b.acid_angle_sum:.0f}° to {b.adduct_angle_sum:.0f}° as the site '
      f'moves away from planarity. In the phosphorus cage it rises from {p_cage.acid_angle_sum:.0f}° to '
      f'{p_cage.adduct_angle_sum:.0f}° as the three sulfur donors approach a plane. Opposite changes in local geometry '
      'are therefore compatible with the spatial constraints imposed by two tethered frameworks.')
    fig('constrained_coordination', 'Local structure of a boron cage and a phosphorus cage before and after fluoride '
        'binding. The drawings identify the ligand framework, and the projected structures show the three original '
        'donors and the fluoride in the adduct. Structures were aligned on the donor vectors. Both molecules are '
        'training-set illustrations.')
    p('We next test whether a network can learn from this local information. On the main test, the fixed-size '
      f'ViSNet isotropic, directional, and direction-supervised variants give MAEs of '
      f'{ablations.loc[("test", "isotropic pocket"), "mae"]:.2f}, '
      f'{ablations.loc[("test", "directional pocket"), "mae"]:.2f}, and '
      f'{ablations.loc[("test", "donor-frame supervision"), "mae"]:.2f} kJ mol−1, respectively. '
      'The direction-supervised model has the smallest error in this single-seed comparison. The DimeNet++ '
      'warm-start control also recovers the adduct orientation with auxiliary supervision and has a smaller FIA '
      'response to the modification (Supporting Information).')
    p(f'On the {int(all_angles.loc["learned_deg", "n"]):,} main-test acids with reliable alignments, the supervised '
      f'ViSNet predicts the fluoride direction with a median error of {all_angles.loc["learned_deg", "median_deg"]:.1f}°. '
      f'The nuclear and van der Waals clearance rules give medians of '
      f'{all_angles.loc["clearance_deg", "median_deg"]:.1f}° and '
      f'{all_angles.loc["vdw_clearance_deg", "median_deg"]:.1f}°, respectively. '
      'The gap between these results shows that the trained network extracts directional structure beyond the '
      'maximum-clearance criterion. Figure 3 illustrates this difference for a tridentate boron acid, where the '
      'largest nuclear clearance lies nearly opposite the observed direction and the model identifies the '
      'fluoride-facing side.')
    fig('sambvca_steric_maps', 'SambVca maps of two selected positive held-out cases. Color indicates the height of '
        'the occupied ligand surface within 3.5 Å of the acceptor, viewed along the acceptor–sulfur axis. Circles '
        'and stars mark the model and optimized-adduct directions projected at the same radius for each compound. '
        'The angle errors are calculated in three dimensions.')
    p('Masking the preferred candidate increases the absolute FIA error in both examples by '
      f'{plot_cases.loc["B_3_YT009201", "error_increase_on_masking"]:.1f} and '
      f'{plot_cases.loc["P_3_YB005906", "error_increase_on_masking"]:.1f} kJ mol−1. Across the full main test, '
      f'masking the highest-weight direction raises MAE by '
      f'{masks.loc["Highest weight", "mean_absolute_error_increase"]:.2f} kJ mol−1, compared with '
      f'{masks.loc["Uniform random (expected)", "mean_absolute_error_increase"]:.2f} kJ mol−1 for a uniformly '
      'chosen candidate. This perturbation connects the preferred directions to the affinity output of the fitted model.')

    h('Beyond coordination geometry: the information required for binding affinity', 2)
    affinity = cases['fia_gas-DSDBLYP']
    delta = affinity['As_3_ZT018778'] - affinity['As_3_ZT018788']
    p('Two tridentate As(III) macrocycles have similar C–As–C angle sums and very different affinities (Figure 4). '
      'One bears dimethylamino substituents, whereas the other contains trichloromethyl groups. The latter has a lower '
      f'calculated LUMO energy and a reference FIA about {delta:.0f} kJ mol−1 higher. '
      'The comparison draws attention to the electronic environment of the arsenic center at similar local '
      'geometries. In related pnictogen complexes, conjugation and pyramidalization can change the availability '
      'of acceptor orbitals at the central atom. [17]')
    fig('arsenic_macrocycles', 'Two tridentate As(III) macrocycles with comparable sums of the three C–As–C bond angles '
        'and different reference affinities. Structures are redrawn from FIA49k SMILES. The molecules illustrate '
        'variation in donor geometry and ligand electronics across the dataset.')
    p(f'A chlorinated P(III) heterocycle illustrates the resulting prediction problem. Its predicted direction is '
      f'{phenyl_p.direction_error_deg:.1f}° from the reference, while the fitted ViSNet underestimates FIA by '
      f'{phenyl_p.reference_FIA - phenyl_p.predicted_FIA:.1f} kJ mol−1. Among main-test acids with direction error at '
      f'most 15°, the proportion with FIA error of at least 20 kJ mol−1 is '
      f'{enrichment.p_high / enrichment.p_n:.1%} for P(III) and '
      f'{enrichment.other_high / enrichment.other_n:.1%} for other acceptors (Figure 5). These exploratory cuts '
      'identify P(III) acids whose affinity remains difficult to estimate after the coordination side is recovered. '
      'The Supporting Information gives sensitivity to the angle and affinity cutoffs.')
    fig('joint_direction_fia_errors', 'Joint direction and FIA prediction errors for the supervised ViSNet on the '
        'direction-scored main test. The dashed lines mark exploratory thresholds of 15° and 20 kJ mol−1. '
        'P(III) acids are highlighted. The bar chart shows the fraction with large FIA error within each angle range.')
    p(f'The energy comparison addresses the same molecules. On the {int(difficult_p.n)} P(III) acids in the '
      f'low-angle, high-FIA-error group, the regression using adduct geometry and charges has an MAE of '
      f'{difficult_p.geometry_charge_mae:.1f} kJ mol−1. With the calculated binding energy as its adduct input, '
      f'the MAE is {difficult_p.energy_mae:.1f} kJ mol−1. On the full main test, the mean error reduction from '
      f'this change ranges from {centers.energy_gain_vs_geometry_charge.min():.1f} to '
      f'{centers.energy_gain_vs_geometry_charge.max():.1f} kJ mol−1 across the 21 acceptor classes. '
      'The P(III) examples clarify why the geometry of a final coordination direction and the enthalpy '
      'of producing that adduct are complementary. A binding calculation includes the cost of adjusting '
      'the acid and the net interaction with fluoride.')

    h('Conclusions')
    p(CORE_CLAIM + ' Virtual fluoride probes give the model a way to represent the coordination environment around '
      'an empty acceptor site, and adduct supervision ties the learned directions to relaxed structures. The '
      'direction and affinity comparisons identify cases in which a good description of local coordination is '
      'accompanied by a large affinity error. For these acids, P(III) among them, a calculated binding affinity '
      'provides complementary information for refining a screen based on the free acid.')
    return abstract, blocks
