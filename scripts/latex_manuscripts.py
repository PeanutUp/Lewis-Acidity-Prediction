"""Native journal manuscripts with shared prose, BibTeX and separate SI."""
from pathlib import Path
import re
from article_content import (
    AFFILIATIONS, AI_ACKNOWLEDGEMENT, AUTHOR_NAMES, CORRESPONDENCE,
    CORRESPONDING_AUTHOR, CORRESPONDING_DEPARTMENT, CORRESPONDING_EMAIL,
    DATA_AVAILABILITY, DATA_SOURCES, MARKED_BYLINE, PROJECT_URL,
    SUPPORTING_DESCRIPTION, TITLE,
)

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / 'manuscript'
KEYS = ['sigmund2024fia', 'erdmann2020fia', 'fenogli2025boron',
        'satorras2021egnn', 'gasteiger2020dimenet', 'schutt2017schnet',
        'ramakrishnan2015delta', 'zhu2024marcel', 'lehmann2025fia',
        'mahdian2026base', 'fia49ktargets', 'fia49kgeometries',
        'fia49kpredictions', 'rdkit', 'pedregosa2011sklearn', 'bhattacharya2026proton', 'kirsch2025pnictogen',
        'vangerwen2024react', 'zhao2023delta2', 'wang2024visnet',
        'li2024qmdescriptors', 'chen2025siteselectivity', 'falivene2016sambvca']


def tex_text(value):
    special = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%',
               '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
               '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    text = ''.join(special.get(c, c) for c in str(value))
    text = text.replace(r'\_', r'\_\allowbreak{}')
    for old, new in [('−', '-'), ('–', '--'), ('—', '---'), ('’', "'"), ('‘', "'"), ('“', '``'), ('”', "''"),
                     ('Δ', r'$\Delta$'), ('±', r'$\pm$'),
                     ('°', r'\ensuremath{^{\circ}}'), ('²', r'$^2$'), ('θ', r'$\theta$'),
                     ('×', r'$\times$'), ('⁻', r'$^-$'), ('¹', r'$^1$')]:
        text = text.replace(old, new)
    text = text.replace('R$^2$', '$R^2$')
    text = text.replace('kJ mol-1', r'kJ\,mol$^{-1}$').replace('F-', r'F$^-$')
    def citation(match):
        numbers = [int(n) for n in re.findall(r'\d+', match[1])]
        if '-' in match[1] or '–' in match[1]:
            numbers = list(range(numbers[0], numbers[-1] + 1))
        if not all(1 <= n <= len(KEYS) for n in numbers):
            return match[0]
        return r'\cite{' + ','.join(KEYS[n-1] for n in numbers) + '}'
    return re.sub(r'\[([0-9]+(?:(?:,|--|-|–)[0-9]+)*)\]', citation, text)


def body_tex(blocks):
    parts = []
    for block in blocks:
        kind = block[0]
        if kind == 'h':
            parts.append(('\\section' if block[1] == 1 else '\\subsection') +
                         '{' + tex_text(block[2]) + '}')
        elif kind == 'p':
            parts.append(tex_text(block[1]))
        elif kind == 'equation':
            parts.append('\\begin{equation}\n' + block[1] + '\n\\end{equation}')
        elif kind == 'figure':
            height = {
                'fluoride_probe_pipeline': '.24',
                'chemical_generalization': '.27',
                'constrained_coordination': '.29',
                'sambvca_steric_maps': '.30',
                'arsenic_macrocycles': '.27',
                'joint_direction_fia_errors': '.30',
            }.get(block[1], '.30')
            parts.append(r'\begin{figure*}[tb]' + '\n' + r'\centering' + '\n' +
                         r'\includegraphics[width=.90\textwidth,height=' + height + r'\textheight,keepaspectratio]{figures/' +
                         block[1] + '.pdf}\n\\caption{' + tex_text(block[2].split('. ', 1)[1]) +
                         '}\n\\label{fig:' + block[1] + '}\n\\end{figure*}')
        elif kind == 'table':
            headers, rows = block[2], block[3]
            spec = r'@{}>{\raggedright\arraybackslash}p{.27\textwidth}'
            if len(headers) == 4:
                spec += r'>{\raggedright\arraybackslash}Xrr@{}'
            else:
                spec += 'r' * (len(headers)-1) + '@{}'
            lines = [' & '.join(tex_text(v) for v in headers) + r' \\ \midrule']
            lines += [' & '.join(tex_text(v) for v in row) + r' \\' for row in rows]
            parts.append(r'\begin{table*}[t]' + '\n' + r'\centering\small\setlength{\tabcolsep}{4pt}' + '\n' +
                         r'\caption{' + tex_text(block[1].split('. ', 1)[1]) + '}\n' +
                         r'\begin{tabularx}{.90\textwidth}{' + spec + '}\n\\toprule\n' +
                         '\n'.join(lines) + '\n\\bottomrule\n\\end{tabularx}\n\\end{table*}')
    return '\n\n'.join(parts) + '\n'


def byline_tex():
    return tex_text(MARKED_BYLINE.removesuffix('*')) + r'\textsuperscript{*}'


def correspondence_tex():
    return (r'\textsuperscript{*}' + tex_text(CORRESPONDING_DEPARTMENT)
            + r'. Email: \href{mailto:' + CORRESPONDING_EMAIL + '}{'
            + tex_text(CORRESPONDING_EMAIL) + '}')


def pdf_metadata(title):
    return (r'\hypersetup{hidelinks,pdftitle={' + tex_text(title)
            + '},pdfauthor={' + ', '.join(AUTHOR_NAMES) + '}}\n')


def endmatter(acs=False):
    data = tex_text(DATA_AVAILABILITY)
    for label, url in DATA_SOURCES:
        data = data.replace(tex_text(f'{label} ({url})'), r'\href{' + url + '}{' + tex_text(label) + '}')
    data = data.replace('at ' + tex_text(PROJECT_URL), r'in the \href{' + PROJECT_URL + '}{project repository}')
    parts = []
    if acs:
        parts.append(r'\begin{suppinfo}' + '\n' + tex_text(SUPPORTING_DESCRIPTION)
                     + r' (PDF).' + '\n' + r'\end{suppinfo}')
    else:
        parts.append(r'\section*{Supplementary information}' + '\n'
                     + tex_text(SUPPORTING_DESCRIPTION) + ' are provided in the Supplementary Information.')
        parts.append(r'''% Insert the author-approved CRediT statement here.
% \section*{Author contributions}
% Insert the author-approved conflict of interest statement here before submission.
% \section*{Conflicts of interest}''')
    data_heading = r'Data and Software \mbox{Availability}' if acs else 'Data availability'
    acknowledgement = 'Acknowledgments' if acs else 'Acknowledgements'
    parts.extend((
        r'\section*{' + data_heading + '}\n' + data,
        r'\section*{' + acknowledgement + '}\n' + tex_text(AI_ACKNOWLEDGEMENT)
        + '\n% Add author-confirmed funding and other acknowledgments here.',
    ))
    return '\n\n'.join(parts) + '\n'


def direction_si_parts():
    import pandas as pd

    reports = ROOT / 'reports'
    pocket = reports / 'pocket'

    def heading(title):
        return r'\Needspace{5\baselineskip}\section*{' + title + '}'

    def table(headers, rows, spec):
        def line(row):
            return ' & '.join(tex_text(x) for x in row) + r' \\'
        header = line(headers)
        return '\n'.join([
            r'{\footnotesize\setlength{\tabcolsep}{5pt}',
            r'\begin{longtable}{@{}' + spec + '@{}}',
            r'\toprule', header, r'\midrule', r'\endfirsthead',
            r'\toprule', header, r'\midrule', r'\endhead',
            *(line(row) for row in rows), r'\bottomrule', r'\end{longtable}}',
        ])

    def graphic(name, caption):
        return '\n'.join([
            r'\par\smallskip\noindent\begin{minipage}{\textwidth}',
            r'\centering\includegraphics[width=.84\textwidth,keepaspectratio]{figures/' + name + '.pdf}',
            r'\suppcaption{' + tex_text(caption) + '}', r'\end{minipage}\par',
        ])

    variants = pd.read_csv(pocket / 'vector_metrics.csv').query("cohort == 'overall'")
    variants = variants.pivot(index='arm', columns='split', values='mae')
    matched = pd.read_csv(pocket / 'fia_gnn_matched_comparison.csv').iloc[:7]
    members = pd.read_csv(pocket / 'six_model_metrics.csv').query("cohort == 'overall'")
    members = members.pivot(index='model', columns='split', values='mae').loc[
        ['egnn', 'dimenet', 'supervised', 'weighted']
    ].rename(index={'egnn': 'EGNN (2 networks)', 'dimenet': 'DimeNet++ (3 networks)',
                    'supervised': 'Direction-supervised ViSNet', 'weighted': 'Screening ensemble'})
    angles = pd.read_csv(pocket / 'claim_evidence/steric_direction_comparisons.csv').query("method != 'nearest_deg'")
    sensitivity = pd.read_csv(pocket / 'claim_evidence/piii_enrichment_threshold_sensitivity.csv')
    energy = pd.read_csv(pocket / 'claim_evidence/binding_energy_increment_by_cohort.csv')
    by_center = energy.query("grouping == 'ca_class'").pivot(index='cohort', columns='split',
                                                             values='energy_gain_vs_geometry_charge')
    direction = pd.read_csv(pocket / 'claim_evidence/binding_energy_by_direction_regime.csv')
    clearance = {'learned_deg': 'Supervised ViSNet', 'clearance_deg': 'Nuclear clearance',
                 'vdw_clearance_deg': 'van der Waals clearance'}

    return [
        heading('S16. Probe geometry and adduct supervision'),
        tex_text('We rank neighbors by their acceptor distance divided by the sum of the two covalent radii. '
                 'At most five neighbors with a ratio at most 1.35 define the directions, with the nearest atom '
                 'always eligible. The two signs of each donor axis and each pair normal are included, along with '
                 'the direction opposite the sum of the donor unit vectors. Near-degenerate normals and a near-zero '
                 'sum are discarded. A zeroth context at the acceptor participates in pooling. The winning '
                 'direction is selected from the physical candidates. The probe radius is 1.22 times the sum of '
                 'the acceptor and fluoride covalent radii.'),
        tex_text('Eight radial shells centered at 0.9, 1.4, 1.9, 2.5, 3.2, 4.1, 5.3 and 7.0 Å gather smooth '
                 'distance-weighted atom features. The isotropic control drops the angular cross-term in the '
                 'probe–atom distance and uses the norm of the acceptor vectors in place of their projections. '
                 'The directional model projects these vectors along each probe axis. Both variants have the same '
                 'parameter count.'),
        tex_text('For direction labels, corresponding acid and adduct atoms are centered at the acceptor. We use '
                 'a proper rotation fitted by weighted singular-value decomposition. Weights emphasize neighbors '
                 'within their summed covalent radii, with Gaussian decay in the excess reduced distance beyond '
                 'that radius sum and a width of 0.23. We retain alignments with a second-to-first singular-value '
                 'ratio greater than 0.04, donor-weighted RMS displacement below 0.8 Å and acceptor–fluoride '
                 'distance between 1 and 3 Å. This retains 20,737 training and 4,297 main-test directions.'),
        tex_text('The direction target is a soft distribution over physical candidates, obtained by applying a '
                 'softmax to the cosines with the aligned reference direction at temperature 0.14. The training '
                 'objective is the absolute error of the normalized FIA plus the cross-entropy with this '
                 'distribution weighted by 0.025 in the reported ViSNet experiment. Training uses 96 channels, '
                 'five layers, a cutoff of 5 Å, exponential moving averaging and a 48-epoch budget. We select '
                 'checkpoints by validation FIA error. The directional ViSNet study uses one training seed. [20]'),
        heading('S17. Directional ablations and screening accuracy'),
        graphic('chemical_generalization', 'FIA errors by ligand denticity and binding-induced structural '
                'displacement for the published connectivity model, the DimeNet++ ensemble and quantum-assisted refinement.'),
        table(['PBEh-3c model', 'Main MAE', 'Pooled additional MAE'],
              [[name, f'{row["test"]:.2f}', f'{row["external pooled"]:.2f}']
               for name, row in members.iterrows()], 'lrr'),
        tex_text('The first comparison changes the probe inputs and supervision while controlling the ViSNet '
                 'backbone and training seed. The DimeNet++ warm-start study uses matched checkpoints and '
                 'optimization schedules. Donor-frame supervision improves its median angular prediction, with a '
                 'smaller change in mean FIA error. The 95% paired interval for its FIA gain over matched '
                 'fine-tuning is −0.012 to 0.049 kJ mol−1.'),
        table(['ViSNet variant', 'Main MAE', 'Pooled additional MAE'],
              [[arm, f'{row["test"]:.2f}', f'{row["external pooled"]:.2f}']
               for arm, row in variants.iterrows()], 'lrr'),
        graphic('adduct_direction', 'Angular error distributions for the matched DimeNet++ warm-start study. '
                'Axes report the fraction of scored molecules within each deviation from the aligned adduct.'),
        tex_text('The weighted PBEh-3c ensemble uses three DimeNet++ checkpoints, two EGNN checkpoints and one '
                 'direction-supervised ViSNet checkpoint. Ligand-scaffold grouped cross-validation on the validation '
                 'predictions selects global weights. The adjusted weights at the family level are 60.87%, 11.64% '
                 'and 27.49%, respectively. A separate three-member xTB ensemble is optimized for GFN2-xTB acid '
                 'structures. The reference FIA and the test molecules are shared.'),
        table(['Test partition', 'Molecules', 'FIA-GNN', 'PBEh-3c input', 'xTB input'],
              [[row.cohort, str(row.n), f'{row.published_fia_gnn_mae:.2f}', f'{row.pbeh_ensemble_mae:.2f}',
                f'{row.xtb_ensemble_mae:.2f}'] for row in matched.itertuples()], 'lrrrr'),
        heading('S18. Steric controls and direction dependence'),
        tex_text('For the nuclear-clearance rule, we maximize the minimum distance between the virtual fluoride '
                 'and a ligand atom nucleus. For the surface-clearance rule, we subtract the van der Waals radii '
                 'of fluoride and the ligand atom from each distance before maximizing the minimum gap. The two '
                 'rules and the model use the same geometric candidates at the same acceptor–fluoride radius.'),
        table(['Subgroup', 'Method', 'N', 'Median angle (degrees)', 'Within 45 degrees'],
              [[row.cohort, clearance[row.method], str(row.n), f'{row.median_deg:.1f}', f'{row.fraction_within_45:.1%}']
               for row in angles.itertuples()], 'llrrr'),
        tex_text('The SambVca surface uses a 3.5 Å sphere, a 0.10 Å mesh and the standard radii scaled by 1.17, '
                 'excluding the acceptor and hydrogen atoms from the occupancy calculation. The sulfur vector '
                 'defines the viewing axis, and the nearest bonded carbon sets the azimuth. The illustrative '
                 'held-out pair was selected after evaluation using direction accuracy, gain against both same-size '
                 'ViSNet controls and sensitivity to masking. The full-test masking results are reported separately. [23]'),
        graphic('positive_direction_cases', 'Clearance, model direction and FIA errors of the same two held-out '
                'illustrations shown in the main text. The three affinity errors use the matched ViSNet variants.'),
        heading('S19. Joint errors and the value of calculated binding energies'),
        tex_text('The joint error analysis uses direction and FIA outputs of the same ViSNet for 4,297 aligned '
                 'test acids. The angle and affinity cutoffs are exploratory. The following sensitivity analysis '
                 'reports the ratio of large-error rates for P(III) relative to other acceptors within the indicated '
                 'angle limit. Intervals resample complete ligand-scaffold groups.'),
        table(['Angle limit', 'FIA error cutoff', 'P(III) count', 'Other count', 'Ratio [95% CI]'],
              [[f'{row.angle_limit_deg:.0f}°', f'{row.fia_error_cutoff:.0f}', f'{row.p_high}/{row.p_n}',
                f'{row.other_high}/{row.other_n}', f'{row.risk_ratio:.2f} [{row.risk_ratio_ci95_low:.2f}, '
                f'{row.risk_ratio_ci95_high:.2f}]'] for row in sensitivity.itertuples()], 'rrrrl'),
        tex_text('The matched input comparisons use the same acid descriptors and regression settings. The '
                 'geometry-and-charge condition receives binding-induced distance changes, the acceptor–fluoride '
                 'distance, change in the acceptor Löwdin charge and the fluoride charge. The energy condition '
                 'receives the PBEh-3c affinity instead. Gain below is the decrease in MAE in kJ mol−1 when the '
                 'binding-energy input is used. Official and held-out scaffold models are trained separately.'),
        table(['Acceptor class', 'Official test gain', 'Scaffold test gain'],
              [[group, f'{row.official:.2f}', f'{row.scaffold:.2f}']
               for group, row in by_center.iterrows()], 'lrr'),
        table(['Direction regime and acceptor', 'N', 'Geom. + charge', 'Energy'],
              [[f'{row.cohort}, ' + ('within 15°' if row.regime == 'all accurate directions' else 'within 15°, large FIA error'),
                str(row.n), f'{row.geometry_charge_mae:.2f}', f'{row.energy_mae:.2f}']
               for row in direction.itertuples()], 'lrrr'),
        graphic('observed_binding_inputs', 'Effect of adding observed adduct geometry, charge or binding energy '
                'to the free-acid input in matched regressors. These comparisons require an explicit adduct calculation.'),
    ]


def si_tex():
    """Export the scientific supporting information."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    doc = Document(MAN / 'Supporting_Information.docx')
    front_matter = {'Supporting Information', TITLE, MARKED_BYLINE,
                    AFFILIATIONS['jcim'] + '\n*' + CORRESPONDENCE}
    parts = []
    for child in doc.element.body.iterchildren():
        if child.tag.endswith('}p'):
            paragraph = Paragraph(child, doc)
            text = paragraph.text.rstrip()
            if not text or text in front_matter:
                continue
            if paragraph.style.name.startswith('Heading'):
                parts.append(r'\Needspace{5\baselineskip}\section*{' + tex_text(text) + '}')
            else:
                parts.append(tex_text(text))
        elif child.tag.endswith('}tbl'):
            table = Table(child, doc)
            rows = [[c.text.replace('\n', ' ') for c in r.cells] for r in table.rows]
            n = len(rows[0])
            first = .25 if n >= 6 else (.31 if n == 5 else .38)
            widths = [first] + [(1-first-.025*n)/(n-1)]*(n-1) if n > 1 else [.92]
            if rows[0] == ['File', 'Figshare file ID', 'Verified MD5']:
                widths = [.30, .19, .45]
            if rows[0][0] == 'Study':
                widths = [.16, .24, .24, .28]
            columns = ''.join(r'>{\raggedright\arraybackslash}p{' + f'{w:.3f}' + r'\textwidth}' for w in widths)
            header = ' & '.join(tex_text(v) for v in rows[0]) + r' \\ \midrule'
            lines = [' & '.join(tex_text(v) for v in row) + r' \\' for row in rows[1:]]
            parts.append(r'{\footnotesize\setlength{\tabcolsep}{3pt}' + '\n' +
                         r'\begin{longtable}{@{}' + columns + '@{}}\n\\toprule\n' + header +
                         '\n\\endfirsthead\n\\toprule\n' + header + '\n\\endhead\n' +
                         '\n'.join(lines) + '\n\\bottomrule\n\\end{longtable}\n}')
    displays = [
        ('S12. External test groups', 'external_groups', 'Ensemble MAE across all published test groups. The final row uses acid-plus-adduct quantum input; the other neural rows use optimized acid input.'),
        ('S13. Pnictogen-center comparison', 'pnictogen_prediction', 'Main-test class MAE for frozen ensembles and the quantum correction, with sample counts. Full 21-class exports accompany the code.'),
        ('S14. Molecular structure atlas', 'chemical_structure_atlas', 'Nine chemically diverse FIA49k structures redrawn from released SMILES, with reference FIA, first-shell angle sum and partition membership. Training structures are illustrations; their fitted predictions are omitted.'),
        ('S15. Geometry-source overview', 'geometry_source_shift', 'Frozen radial-ensemble errors for all six official test groups with PBEh-3c and GFN2-xTB acid coordinates.')]
    for heading, name, caption in displays:
        width = '.80' if name == 'geometry_source_shift' else '.84'
        parts.append(r'\par\smallskip\noindent\begin{minipage}{\textwidth}' + '\n' +
                     r'\section*{' + tex_text(heading) + '}\n' + r'\centering' + '\n' +
                     r'\includegraphics[width=' + width + r'\textwidth,keepaspectratio]{figures/' + name + '.pdf}\n' +
                     r'\suppcaption{' + tex_text(caption) + '}\n' + r'\end{minipage}\par')
    parts.extend(direction_si_parts())
    parts.append(r'''\begingroup
\makeatletter
\def\@openbib@code{\setlength{\itemsep}{2pt}\setlength{\parsep}{0pt}}
\makeatother
\bibliographystyle{unsrt}
\bibliography{references}
\endgroup''')
    (MAN / 'supporting_information_body.tex').write_text('\n\n'.join(parts) + '\n')

    variants = (
        ('digital_discovery', 'digital_discovery_si', 'Supplementary Information'),
        ('jcim', 'supporting_information', 'Supporting Information'),
    )
    for journal, stem, heading in variants:
        document = r'''\documentclass[10pt,a4paper]{article}
\usepackage[margin=2.1cm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,graphicx,booktabs,array,longtable,needspace}
\usepackage{url}
\usepackage{hyperref}
''' + pdf_metadata(heading + ' for ' + TITLE) + r'''
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\LTpre}{5pt}
\setlength{\LTpost}{5pt}
\makeatletter
\newcommand{\suppcaption}[1]{\def\@captype{figure}\caption{#1}}
\makeatother
\emergencystretch=2em
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thepage}{S\arabic{page}}
\begin{document}
\begin{center}
{\LARGE ''' + tex_text(heading) + r'''}\\[8pt]
{\large ''' + tex_text(TITLE) + r'''}\\[6pt]
''' + byline_tex() + r'''\\
''' + tex_text(AFFILIATIONS[journal]) + r'''\\
{\small ''' + correspondence_tex() + r'''}
\end{center}
\input{supporting_information_body}
\end{document}
'''
        (MAN / f'{stem}.tex').write_text(document)


def build_latex(abstract, blocks):
    (MAN / 'body.tex').write_text(body_tex(blocks))
    common = r'''\usepackage{amsmath,graphicx,booktabs,tabularx,array}
\usepackage{url}
\usepackage{hyperref}
''' + pdf_metadata(TITLE) + r'''
\emergencystretch=2em
\setcounter{topnumber}{1}
\setcounter{bottomnumber}{0}
\setcounter{totalnumber}{2}
\setcounter{dbltopnumber}{1}
\renewcommand{\dbltopfraction}{.86}
\renewcommand{\textfraction}{.13}
\setlength{\dblfloatsep}{9pt plus 2pt minus 2pt}
\setlength{\dbltextfloatsep}{12pt plus 2pt minus 2pt}
'''
    rsc = r'''% RSC author-template layout; see rsc_official_article_template.tex and rsc_review.sty.
\PassOptionsToPackage{hyphens}{url}
\documentclass[twoside,twocolumn,9pt]{article}
\usepackage{rsc_review}
\usepackage{stfloats,placeins}
''' + common + '\n\\begin{document}\n'
    rsc += r'''\twocolumn[\begin{@twocolumnfalse}
\vspace*{-.4cm}
{\sffamily\Large\bfseries ''' + tex_text(TITLE) + r'''}\par\medskip
{\large ''' + byline_tex() + r'''}\par\smallskip
{\small ''' + tex_text(AFFILIATIONS['digital_discovery']) + r'''}\par
{\small ''' + correspondence_tex() + r'''}\par\medskip
{\small\bfseries Abstract}\par
{\small ''' + tex_text(abstract) + r'''}\par\vspace{.7cm}
\end{@twocolumnfalse}]
'''
    rsc += '\\input{body}\n\\FloatBarrier\n\n' + endmatter()
    rsc += '\\balance\n\\bibliographystyle{rsc}\n{\\setlength{\\bibsep}{0pt}\\setstretch{1.03}\\bibliography{references}}\n\\end{document}\n'
    (MAN / 'digital_discovery.tex').write_text(rsc)
    acs = r'''% ACS manuscript class, journal identifier jcisd8.
\PassOptionsToPackage{hyphens}{url}
\documentclass[journal=jcisd8,manuscript=article,layout=twocolumn]{achemso}
''' + common + r'''\setkeys{acs}{articletitle=true,doi=true}
\title{''' + tex_text(TITLE) + '}\n'
    acs += (r'\renewcommand*{\emailfont}{\small\textsuperscript{*}'
            + tex_text(CORRESPONDING_DEPARTMENT) + r'.\ }' + '\n')
    for name in AUTHOR_NAMES:
        acs += '\\author{' + tex_text(name) + '}\n'
        if name == CORRESPONDING_AUTHOR:
            acs += '\\email{' + CORRESPONDING_EMAIL + '}\n'
        acs += '\\affiliation{' + tex_text(AFFILIATIONS['jcim']) + '}\n'
    acs += '\\begin{document}\n\\begin{abstract}\n' + tex_text(abstract) + '\n\\end{abstract}\n\\input{body}\n'
    acs += '\n' + endmatter(acs=True) + '\n\\setlength{\\bibsep}{1pt}\n\\bibliography{references}\n'
    acs += r'''\par\medskip\noindent\begin{minipage}{\columnwidth}
\section*{For Table of Contents Only}
\centering\includegraphics[width=3.25in]{figures/toc_graphic.pdf}
\end{minipage}\par
\end{document}
'''
    (MAN / 'jcim.tex').write_text(acs)
    si_tex()
    # Historical hand-numbered bibliography is superseded by the BibTeX source.
    (MAN / 'references.tex').unlink(missing_ok=True)
