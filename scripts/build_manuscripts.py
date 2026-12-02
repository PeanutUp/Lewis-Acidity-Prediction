"""Build editable journal variants, supporting information and TeX sources.

Run with python-docx installed. Numerical tables are read from the frozen reports;
partial experiments cannot silently enter the final article.
"""
from pathlib import Path
import json,re,sys,shutil
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from article_content import (
 AFFILIATIONS, AI_ACKNOWLEDGEMENT, AUTHOR_NAMES, CORRESPONDENCE,
 CORRESPONDING_AUTHOR, CORRESPONDING_DEPARTMENT, CORRESPONDING_EMAIL, CORE_CLAIM, DATA_AVAILABILITY,
 MARKED_BYLINE, REFS, ROOT, SUPPORTING_DESCRIPTION, TITLE, content,
)
from latex_manuscripts import build_latex
MAN=ROOT/'manuscript'


def style_document(doc,journal='Digital Discovery',small=False,chinese=False):
 sec=doc.sections[0];sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
 sec.top_margin=sec.bottom_margin=Inches(.8);sec.left_margin=sec.right_margin=Inches(.85)
 normal=doc.styles['Normal'];normal.font.name='Times New Roman';normal.font.size=Pt(10 if small else (11 if journal=='Digital Discovery' else 12))
 normal.paragraph_format.space_after=Pt(5 if small else 7)
 normal.paragraph_format.line_spacing=1.12 if small else (1.15 if journal=='Digital Discovery' else 1.35)
 normal.paragraph_format.widow_control=True
 if chinese:
  normal.font.name='Noto Serif CJK SC'
  normal.element.rPr.rFonts.set(qn('w:eastAsia'),'Noto Serif CJK SC')
 for level in range(1,4):
  st=doc.styles[f'Heading {level}'];st.font.name='Arial';st.font.color.rgb=RGBColor(30,48,62)
  st.font.size=Pt(14-level);st.paragraph_format.keep_with_next=True
 caption=doc.styles['Caption'];caption.font.name='Times New Roman';caption.font.size=Pt(9)
 caption.font.italic=False;caption.font.color.rgb=RGBColor(35,35,35)
 footer=sec.footer.paragraphs[0];footer.alignment=1
 field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)


def add_table(doc,headers,rows):
 t=doc.add_table(rows=1, cols=len(headers));t.style='Light Shading Accent 1'
 for c,value in zip(t.rows[0].cells,headers):c.text=str(value)
 repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
 for values in rows:
  cells=t.add_row().cells
  for cell,value in zip(cells,values):cell.text=str(value)
 for row in t.rows:
  marker=OxmlElement('w:cantSplit');row._tr.get_or_add_trPr().append(marker)
  for cell in row.cells:
   for para in cell.paragraphs:
    para.paragraph_format.space_after=Pt(3);para.paragraph_format.line_spacing=1.05
    for run in para.runs:run.font.size=Pt(8.5 if len(headers)>5 else 9)
 return t


def add_figure(doc,name,caption,width=6.2):
 doc.add_picture(str(MAN/'figures'/f'{name}.png'),width=Inches(width))
 doc.paragraphs[-1].paragraph_format.keep_with_next=True
 doc.add_paragraph(caption,style='Caption')


def endmatter(doc,journal):
 acs = journal == 'JCIM'
 doc.add_heading('Supporting Information' if acs else 'Supplementary information',1)
 doc.add_paragraph(SUPPORTING_DESCRIPTION + ' (PDF).')
 doc.add_heading('Data and Software Availability' if acs else 'Data availability',1)
 doc.add_paragraph(DATA_AVAILABILITY)
 doc.add_heading('Acknowledgments' if acs else 'Acknowledgements',1)
 doc.add_paragraph(AI_ACKNOWLEDGEMENT)
 doc.add_heading('References',1)
 for n,ref in enumerate(REFS,1):doc.add_paragraph(f'[{n}] {ref}')


def byline(doc, affiliation):
 paragraph = doc.add_paragraph(MARKED_BYLINE.removesuffix('*'))
 paragraph.add_run('*').font.superscript = True
 contact = doc.add_paragraph(affiliation + '\n')
 contact.add_run('*').font.superscript = True
 contact.add_run(CORRESPONDENCE)


def article(journal,abstract,blocks):
 doc=Document();style_document(doc,journal)
 journal_key = 'jcim' if journal == 'JCIM' else 'digital_discovery'
 doc.add_heading(TITLE,0);byline(doc, AFFILIATIONS[journal_key])
 doc.add_heading('Abstract',1);doc.add_paragraph(abstract)
 doc.add_paragraph('Keywords: fluoride ion affinity; Lewis acidity; geometric learning; quantum-chemical correction; chemical generalization; model validation')
 for block in blocks:
  if block[0]=='h':doc.add_heading(block[2],block[1])
  elif block[0]=='p':doc.add_paragraph(block[1])
  elif block[0]=='equation':doc.add_paragraph(block[2])
  elif block[0]=='table':
   p=doc.add_paragraph(block[1],style='Caption');p.paragraph_format.keep_with_next=True
   add_table(doc,block[2],block[3])
  elif block[0]=='figure':add_figure(doc,block[1],block[2])
 endmatter(doc,journal)
 if journal == 'JCIM':
  doc.add_page_break();doc.add_heading('For Table of Contents Only',1)
  doc.add_picture(str(MAN/'figures'/'toc_graphic.png'),width=Inches(3.25))
 path=MAN/('Digital_Discovery.docx' if journal=='Digital Discovery' else 'JCIM.docx');doc.save(path)


def si(heading, affiliation, filename):
 doc=Document();style_document(doc,small=True)
 doc.add_heading(heading,0);doc.add_paragraph(TITLE);byline(doc, affiliation)
 doc.add_heading('S1. Versioned data and complete geometry preparation',1)
 from importlib.util import spec_from_file_location,module_from_spec
 spec=spec_from_file_location('prepare',ROOT/'lewis_acidity/prepare.py');module=module_from_spec(spec);spec.loader.exec_module(module)
 provenance=json.loads((ROOT/'reports/geometry_provenance.json').read_text())
 add_table(doc,['File','Figshare file ID','Verified MD5'],[[name,values[0],values[1]] for name,values in module.PUBLIC_FILES.items()])
 doc.add_paragraph(f'All {provenance["n_molecules"]:,} molecules and {provenance["total_atoms"]:,} atoms are retained; maximum atom count {provenance["max_atoms"]}. Atomic numbers: '+', '.join(str(z) for z in provenance['atom_types'])+'. SHA256 fingerprints for the source archives and prepared NPZ are in reports/geometry_provenance.json.')
 add_table(doc,['Assignment','n'],list(provenance['split_counts'].items()))
 doc.add_paragraph('All atom and target arrays are finite, coordinate row counts are exact, unknown atomic symbols raise an error, and Compound identifiers are unique. No fallback from acid to fluoride-adduct geometry is allowed. The first-atom accepting-center convention is checked against central-element identity for every record. Element-sequence agreement cannot alone exclude permutations of chemically equivalent atoms. ')
 doc.add_heading('S2. Partition definitions and regression checks',1)
 doc.add_paragraph('We use the official FIA49k partitions for the comparison with the published FIA-GNN predictions. The Cambridge Structural Database contributes molecules to all three partitions. The two small catalyst tests are interpreted as case studies.')
 doc.add_paragraph('For the ligand-scaffold split, we pool the official training, validation and main test sets (46,066 molecules). We represent cyclic ligands by generic Bemis–Murcko scaffolds and acyclic ligands by their generic full graphs. The sorted list of ligand representations, including repeated ones, defines a group independently of the acceptor. A fixed-seed hash assigns groups to training, validation and test partitions with nominal probabilities of 0.70, 0.15 and 0.15.')
 for directory,label in [('grouped_scaffold','Generic ligand-scaffold multiset'),('grouped','Exact complete ligand set')]:
  a=json.loads((ROOT/f'reports/{directory}/audit.json').read_text())
  counts=a['counts'];overlap=a['individual_ligand_overlap']
  groups=a.get('n_groups',a['n_ligand_sets'])
  doc.add_paragraph(f'{label}: {groups:,} groups containing {a["n_molecules"]:,} molecules, assigned as {counts["train"]:,} training, {counts["validate"]:,} validation and {counts["test"]:,} test records. Individual-ligand overlap with training is {100*overlap["validate"]:.1f}% in validation and {100*overlap["test"]:.1f}% in test.')
 doc.add_paragraph('Canonical acid identity checking found zero records crossing partitions under the defined RDKit canonicalization. The full canonical grouping keys and molecule identities are included in the machine-readable manifests. Generic scaffold keys retain the multiset of ligand scaffolds; an individual scaffold may recur in a different multiset. Related ligand families and other chemical relationships can consequently span these partitions.')
 doc.add_paragraph('Regression checks cover reproducible disjoint splits, prediction identities and targets, strict geometry parsing, geometric invariance, independent batching, exact checkpoint restoration, training-derived preprocessing, source fingerprints and deterministic ligand grouping. The validation record accompanies the code.')
 doc.add_heading('S3. Neural configurations and seed-level test results',1)
 doc.add_paragraph('Geometric models use trainable atomic-number embeddings and 5.0 Å radius graphs. The radial-filter model has four interaction layers of width 128, 32 Gaussian radial basis functions and a cosine cutoff envelope. [6] We compare sum pooling with a readout that concatenates the acceptor-atom embedding with the mean-pooled and sum-pooled embeddings. Following the archive convention, the first atom is the acceptor, whose element is checked against the metadata. Our EGNN baseline has seven residual layers of width 128 and keeps input coordinates fixed, as in the upstream QM9 implementation. [4] DimeNet++ has four interaction blocks, hidden width 128, interaction width 64, seven spherical and six radial basis functions, and a neighbor cap of 118. [5] The full configurations accompany the saved checkpoints.')
 doc.add_paragraph('We initialize each neural network from scratch and train it with AdamW and an L1 loss on normalized targets, using a learning rate of 0.001 and weight decay of 0.000001. The learning-rate scheduler monitors validation MAE and has a patience of eight epochs. Training runs for at most 100 epochs, with early stopping after 25 epochs of unchanged best validation MAE. The batch size is 64 for the radial and EGNN models and 32 for DimeNet++. For each of three random seeds, we select the checkpoint with the lowest validation MAE. Target normalization and feature preprocessing are fitted on training molecules.')
 doc.add_paragraph('The acid-QM model combines geometric features with PBEh-3c properties of the free acid and four numerical metadata fields. The electronic properties are the Mulliken and Löwdin charges at the acceptor, dipole magnitude, electrophilicity, and HOMO and LUMO energies. Composition controls use the radial architecture on complete graphs with all pair distances set to zero, both with and without the global features. We fit histogram-based gradient boosting (HGB) models using metadata, 190 nonconstant RDKit 2D descriptors, free-acid electronic properties or combinations of these features. [14,15] Metadata describe the acceptor element, oxidation state, period, group, ligand count and denticity. HGB uses a learning rate of 0.05, at most 31 leaves and an L2 regularization coefficient of 1. We select among 100, 400 and 1,000 boosting iterations using validation MAE. The authors’ released FIA-GNN predictions provide the connectivity baseline. [13]')
 runmeta=json.loads((ROOT/'reports/neural/run_metadata.json').read_text())
 seed=pd.read_csv(ROOT/'reports/neural/per_seed_metrics.csv')
 rows=[]
 for r in runmeta:
  main=seed[(seed.run==r['run'])&(seed.split=='test')].iloc[0]
  rows.append([r['run'],f'{r["parameters"]:,}',r['epochs'],r['best_epoch'],f'{r["best_validation_mae"]:.3f}',f'{main.mae:.3f}',f'{main.rmse:.3f}'])
 add_table(doc,['Run','Parameters','Epochs','Selected','Val MAE','Test MAE','Test RMSE'],rows)
 doc.add_paragraph('Scaffold runs report their respective scaffold test. All errors are kJ/mol. Ensemble and seed-average MAEs are reported separately. Runtime records describe observed shared-host epoch wall time. CUDA index_add may produce nondeterministic rounding with fixed RNG seeds. Full configurations, data fingerprints and history logs accompany each checkpoint.')
 doc.add_heading('S4. Neural ensemble errors across partitions',1)
 e=pd.read_csv(ROOT/'reports/neural/ensemble_metrics.csv')
 add_table(doc,['Model','Split','n','MAE','RMSE','R2'],[[r.model,r.split,r.n,f'{r.mae:.3f}',f'{r.rmse:.3f}',f'{r.r2:.4f}'] for r in e.itertuples() if r.split!='validate'])
 doc.add_heading('S5. Classical baselines and quantum-refinement controls',1)
 for name in ['qm_baseline','rdkit_baseline','refinement','grouped_scaffold']:
  d=pd.read_csv(ROOT/f'reports/{name}/metrics.csv')
  doc.add_paragraph(name)
  add_table(doc,['Model','Split','n','MAE','RMSE'],[[r.model,r.split,r.n,f'{r.mae:.3f}',f'{r.rmse:.3f}'] for r in d.itertuples() if r.split!='validate'])
 doc.add_paragraph('The final HGB stage budget is matched across primary, grouped and refinement experiments: stages 100/400/1000 are selected on validation only. Every fitted feature list and selection score is saved in the corresponding config.json. The lower-level FIA in refinement is an explicit adduct-dependent input; it is not included in the acid-QM fusion models.')
 doc.add_heading('S6. Paired uncertainty and subgroup interpretation',1)
 doc.add_paragraph('We calculate MAE, root mean squared error, mean signed error and pooled coefficient of determination on the same reference targets. Each paired interval uses 2,000 molecule-level resamples stratified by acceptor class, with the fitted model weights held fixed.')
 b=pd.read_csv(ROOT/'reports/neural/paired_bootstrap.csv')
 add_table(doc,['Model','Split','Δ MAE','95% lower','95% upper'],[[r.model,r.split,f'{r.delta_mae:.3f}',f'{r.ci95_low:.3f}',f'{r.ci95_high:.3f}'] for r in b.itertuples()])
 doc.add_paragraph('Δ MAE is new-model ensemble error minus reference error; negative values favor the new model. Official-partition reference: released FIA-GNN. Scaffold reference: the independently refitted RDKit HGB baseline. Each bootstrap resample preserves central-class counts and pairs predictions on the same molecules. These intervals condition on the fitted weights. The complete by_class.csv contains per-class n, target variance, MAE, RMSE and R2; small classes and low-variance targets require caution.')
 doc.add_heading('S7. Geometry-source and paired-structure diagnostics',1)
 doc.add_paragraph('Each molecule is represented by one optimized PBEh-3c structure and one GFN2-xTB structure. For the geometry-source comparison, we rebuild the radius graph from each set of coordinates and apply the same radial model trained on PBEh-3c geometries to both. Reference targets stay fixed.')
 d=pd.read_csv(ROOT/'reports/geometry_shift/per_seed_metrics.csv')
 add_table(doc,['Seed','Split','xTB MAE','PBEh MAE','Δ MAE','Mean |Δ prediction|'],[[r.seed,r.split,f'{r.mae:.3f}',f'{r.original_PBEh_mae:.3f}',f'{r.mae_change:.3f}',f'{r.mean_absolute_prediction_shift:.3f}'] for r in d.itertuples()])
 diagnostic=json.loads((ROOT/'reports/geometry_diagnostics.json').read_text())
 doc.add_paragraph('Paired acid/adduct structure check: '+diagnostic['correspondence']+'. '+diagnostic['caveat'])
 doc.add_paragraph('The heavy-atom pair-distance RMS change is sqrt(mean[(d_ij,adduct − d_ij,acid)^2]) over unordered heavy-atom pairs. The 2.7 Å center-shell cutoff is geometric and does not assign covalent bonds. Distances are in Å. The added fluoride is the final atom in the checked archive convention. These released geometries are used for structural diagnostics, independently of any energetic deformation analysis. The full 48,986-row geometry diagnostic export is included in the archive.')
 doc.add_heading('S8. Matched-ligand reference-method corrections',1)
 matched=pd.read_csv(ROOT/'reports/train_matched_ligand_corrections.csv')
 add_table(doc,['Center A','Center B','Ligand sets','B − A','95% lower','95% upper'],[[r.class_a,r.class_b,r.n_ligand_sets,f'{r.mean_correction_b_minus_a:.3f}',f'{r.ci95_low:.3f}',f'{r.ci95_high:.3f}'] for r in matched.itertuples()])
 doc.add_paragraph('The correction is FIA(DSD-BLYP) minus FIA(PBEh-3c), in kJ/mol. Comparisons use only training molecules. Repeated records are averaged within each canonical ligand-set/center-class cell before pairing. The nine neighboring-center contrasts were defined before inspection and are all retained. Intervals use 2,000 bootstrap samples over matched ligand sets with seed 20261113; they are descriptive, without a multiple-testing significance claim.')
 doc.add_heading('S9. Reproduction and provenance',1)
 doc.add_paragraph('README.md gives the preparation, training, evaluation and analysis commands. reports/experiment_plan.json distinguishes the initial fixed comparisons from exploratory acid-QM and geometry-source extensions. requirements-benchmark.txt and run configurations record the software environment; THIRD_PARTY.md records upstream code commits and licenses. A frozen archive contains split identities, all prediction exports, histories and checkpoints, together with a checksum manifest. The storage manifest provides SHA256 verification for each restored file.')
 doc.add_heading('S10. Chemical environments and paired-structure analysis',1)
 protocol=json.loads((ROOT/'reports/chemistry/protocol.json').read_text())
 binding=protocol['binding_information']
 displacement=binding['median_displacement_by_denticity_angstrom']
 doc.add_paragraph(f'The median heavy-atom pair-distance change on binding is {displacement["mono"]:.3f} Å for monodentate, {displacement["bi"]:.3f} Å for bidentate and {displacement["tri"]:.3f} Å for tridentate acids. We also compare the medians within each acceptor class containing both monodentate and tridentate molecules. The tridentate median is lower in {binding["centers_with_lower_tri_median"]} of the {binding["centers_with_mono_and_tri"]} shared classes.')
 doc.add_paragraph(f'Raw PBEh-3c FIA for the main-test P(III) compounds has an MAE of {binding["phosphorus_PBEh3c_raw_mae"]:.2f} kJ/mol and a mean signed error of {binding["phosphorus_PBEh3c_mean_signed_error"]:.2f} kJ/mol. Correcting it by the mean reference-minus-PBEh-3c difference among the P(III) training molecules gives {binding["phosphorus_PBEh3c_class_bias_mae"]:.2f} kJ/mol MAE on the same test molecules.')
 coordination = pd.read_csv(ROOT/'reports/chemistry/coordination_cases.csv')
 clearances = [f'{r.Compound}: {r.observed_backbone_distance_angstrom:.2f} Å at the observed position and {r.opposite_backbone_distance_angstrom:.2f} Å on the opposite side' for r in coordination.itertuples()]
 doc.add_paragraph('To compare steric clearance across the ring, we reflect fluoride through the acceptor center in the optimized PBEh-3c adduct, keeping the acceptor–fluoride distance and all ligand coordinates fixed. We measure the nearest distance to a ligand heavy atom outside the original donor set.')
 doc.add_paragraph('. '.join(clearances) + '.')
 doc.add_paragraph('Chemical subgroup analyses are exploratory evaluations of frozen models on all 6,732 main-test molecules. Bins use training-set percentiles. The binding-induced heavy-atom pair-distance RMS thresholds are '+', '.join(f'{x:.6f}' for x in protocol['thresholds']['reorganization'])+' Å. The PBEh-3c/GFN2-xTB geometry-disagreement thresholds are '+', '.join(f'{x:.6f}' for x in protocol['thresholds']['geometry_source'])+' Å. Intervals use 2,000 central-class-stratified molecule bootstrap samples with seed 20261114 and fixed fitted models.')
 for source,label in [('by_denticity','All main-test molecules by ligand denticity'),('phosphorus_denticity','P(III) by ligand denticity'),('phosphorus_angles','P(III) by training-defined angle-sum quartile')]:
  d=pd.read_csv(ROOT/f'reports/chemistry/{source}.csv')
  d=d[d.model.isin(['FIA-GNN','DimeNet++','Refinement','3D gain over FIA-GNN'])]
  doc.add_paragraph(label)
  add_table(doc,['Group','Model / contrast','n','MAE / gain','95% lower','95% upper'],[[r.group,r.model,r.n,f'{r.mae:.3f}',f'{r.ci95_low:.3f}',f'{r.ci95_high:.3f}'] for r in d.itertuples()])
 denticity=pd.read_csv(ROOT/'reports/chemistry/by_denticity.csv').set_index(['group','model'])
 doc.add_paragraph('Absolute MAE reductions relative to FIA-GNN by denticity, in kJ/mol. Each neural-model row uses its ensemble predictions on the same test molecules. The largest observed reduction for DimeNet++ is in the tridentate group; the trends differ for the other representations.')
 add_table(doc,['Model','Monodentate','Bidentate','Tridentate'],[[model]+[f'{denticity.loc[(group,"FIA-GNN"),"mae"]-denticity.loc[(group,model),"mae"]:.3f}' for group in ['mono','bi','tri']] for model in ['DimeNet++','EGNN','Radial','Acid QM']])
 doc.add_paragraph('Gain is FIA-GNN absolute error minus model absolute error on the same molecules. Positive values favor the geometric predictor. Local geometry is represented by the sum of three first-shell interligand angles; P(III) quartile thresholds are '+', '.join(f'{x:.4f}' for x in protocol['thresholds']['phosphorus_angles'])+' degrees. First-shell assignments match the reported element composition with the nearest atoms of each element. Across 19,691 three-coordinate structures, the maximum assigned distance divided by the sum of covalent radii is '+f'{protocol["max_bond_radius_ratio"]:.4f}'+'. Assigned atom indices and geometry descriptors are regenerated by lewis_acidity.chemistry_insights.')
 d=pd.read_csv(ROOT/'reports/chemistry/by_center.csv')
 classes=sorted(d.group.unique());lookup=d.set_index(['group','model'])
 add_table(doc,['Center','n','DimeNet++','EGNN','Acid QM','Refinement'],[[cl,int(lookup.loc[(cl,'DimeNet++'),'n'])]+[f'{lookup.loc[(cl,m),"mae"]:.3f}' for m in ['DimeNet++','EGNN','Acid QM','Refinement']] for cl in classes])
 d=pd.read_csv(ROOT/'reports/chemistry/geometry_shift_penalty.csv').set_index('group').loc[['P0–50','P50–75','P75–90','P90–100']]
 add_table(doc,['Source percentile','n','MAE increase','95% lower','95% upper'],[[g,r.n,f'{r.mae_increase:.3f}',f'{r.ci95_low:.3f}',f'{r.ci95_high:.3f}'] for g,r in d.iterrows()])
 doc.add_paragraph('Giving each of the 21 center classes equal weight yields geometry-source penalties of 1.679 kJ/mol below the training upper-decile threshold and 3.761 kJ/mol above it. Paired-geometry disagreement is evaluated where both protocols are available. The source-change experiment retains PBEh-trained weights; independent xTB-domain training is a separate modeling task.')
 doc.add_heading('S11. Relationship to contemporary studies',1)
 add_table(doc,['Study','Endpoint and domain','Molecular information','Contribution and relationship'],[
  ['Sigmund et al. [1]','Gas/solution FIA; 48,986 p-block acids','Connectivity and chemical metadata','FIA49k and broad FIA-GNN prediction. Released predictions provide the same-molecule reference in the present work.'],
  ['Fenogli et al. [3]','FIA; 594 boron acids in four scaffold families','Quantum, substituent-based and cheminformatics descriptors','Interpretable substituent design rules in focused chemical spaces. The present study evaluates broad p-block coordination classes and ligand-combination transfer.'],
  ['Kirsch et al. [17]','FIA and electronic/steric properties; 16 pincer frameworks and four pnictogens','Quantum-chemical structures and electronic analysis','Geometry and ligand-dependent pnictogen chemistry. The present analysis examines predictive information across the broader FIA49k population.'],
  ['Mahdian et al. [10]','3,927 adduct free energies; 816 boranes and five bases','DFT and chemically informed descriptors','Quantifies substituent effects and base-dependent acidity rankings. The present target is gas-phase fluoride-binding enthalpy.'],
  ['Bhattacharya et al. [16]','Gas-phase proton affinities; experimental and DFT references','PM7 binding estimates, electronic and cheminformatics descriptors','Multi-fidelity correction and prospective screening. The present work resolves coordination, acceptor-element and geometry-source dependence in FIA prediction.'],
  ['van Gerwen et al. [18]','Reaction properties across several datasets','Reactant and product structures; geometric neural networks','Evaluates geometric information and structural inputs for reaction prediction. The present analysis relates geometric prediction to ligand denticity in Lewis acids.'],
  ['Zhao et al. [19]','Reaction properties','Low-level quantum calculations and learned corrections','Extends correction learning to reaction properties. The present work evaluates binding-energy refinement across Lewis-acid coordination classes.']])
 doc.add_paragraph('The main-text comparisons connect the choice of model inputs to ligand denticity and acceptor class. Free-acid models are compared with released FIA-GNN predictions on the same FIA49k molecules. The binding calculation adds an affinity computed from the acid and its fluoride adduct, which we refine using established Δ-learning. [7] The studies above cover different chemical populations, reference methods and endpoints.')
 doc.save(MAN/filename)


def main():
 MAN.mkdir(exist_ok=True)
 abstract,blocks=content()
 article_data = dict(
  title=TITLE, core_claim=CORE_CLAIM, authors=AUTHOR_NAMES, affiliations=AFFILIATIONS,
  corresponding_author=dict(name=CORRESPONDING_AUTHOR, department=CORRESPONDING_DEPARTMENT,
                            email=CORRESPONDING_EMAIL),
  abstract=abstract, blocks=blocks, references=REFS,
 )
 (MAN/'article_content.json').write_text(json.dumps(article_data,ensure_ascii=False,indent=2)+'\n')
 for journal in ['Digital Discovery','JCIM']:article(journal,abstract,blocks)
 si('Supporting Information', AFFILIATIONS['jcim'], 'Supporting_Information.docx')
 si('Supplementary Information', AFFILIATIONS['digital_discovery'], 'Digital_Discovery_Supplementary_Information.docx')
 build_latex(abstract,blocks)
 review=MAN/'review';review.mkdir(exist_ok=True)
 for path in MAN.glob('*.docx'):shutil.copy2(path,review/path.name)
 print('Built both journal manuscripts, SI and TeX sources',flush=True)
if __name__=='__main__':main()
