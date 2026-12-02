# Manuscript sources

- `digital_discovery.tex`: RSC two-column article layout, using `rsc_review.sty`.
  The original RSC template is retained in `rsc_official_article_template.tex`.
  Publisher logos and placeholder DOI/acceptance dates are omitted from the draft.
- `jcim.tex`: ACS `achemso` class, journal code `jcisd8`, two-column preview.
- `body.tex`: shared scientific text, equations, figures and tables.
- `references.bib`: BibTeX bibliography used by both journal variants.
- `digital_discovery_si.tex` and `supporting_information.tex`: separate
  supplementary PDFs for Digital Discovery and JCIM, respectively.
- `supporting_information_body.tex`: shared scientific content for both supplements.
- `compiled/`: PDFs compiled directly from these LaTeX sources.
- [`submission/`](submission/README.md): journal-specific cover letters, TOC assets,
  and the remaining author checks.
- `review/`: optional local Word exports and PDF copies.

Regenerate the sources and compile from the repository root:

```bash
python scripts/plot_direction_manuscript.py
python scripts/build_manuscripts.py
bash scripts/compile_manuscripts.sh
```

Create editable journal projects with `python scripts/package_latex.py --output
/absolute/path/to/delivery`. Each ZIP opens with `main.tex` as the article
and `supplement.tex` as the supplement. Edit `body.tex` and
`supporting_information_body.tex` directly within that project.

Figure 1 uses generated raster pictograms in `figures/pipeline_icons/`.
Edit the layout in `scripts/draw_probe_pipeline.py` and run that script
to regenerate the PDF and PNG. The journal ZIPs include the layout source,
pictograms, fonts, and the stored probe weights for the held-out boron acid.
The data file identifies the evaluated checkpoint and records each candidate
direction and its learned weight. The hemisphere colors use the nearest
sampled candidate.

Install `python-docx` and `pandas` for the source generator, and `matplotlib`, `rdkit`, and `cairosvg` for the figure generator. The compile script
uses Tectonic (or the executable in `TECTONIC`); it downloads missing TeX packages
on first use. Alternatively, upload the whole manuscript directory to Overleaf,
choose the article or supplement root file for the target journal, and use XeLaTeX
with BibTeX. Include the figure PDFs and both local style/BibTeX files.

Official guidance:
[Digital Discovery](https://www.rsc.org/publishing/publish-with-us/publish-a-journal-article/digital-discovery),
[JCIM](https://researcher-resources.acs.org/publish/author_guidelines?coden=jcisd8),
[ACS TeX support](https://pubs.acs.org/page/4authors/submission/tex.html).
