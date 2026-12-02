"""Create journal-specific, directly editable LaTeX projects."""
import argparse
from pathlib import Path
import re
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / 'manuscript'
FIGURES = re.compile(r'\bincludegraphics(?:\s*\[[^\]]*\])?\s*\{(figures/[^}]+\.pdf)\}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    variants = (
        ('Digital_Discovery', 'digital_discovery', 'digital_discovery_si'),
        ('JCIM', 'jcim', 'supporting_information'),
    )
    for journal, article, supplement in variants:
        project = output / journal
        sources = {
            'main.tex': MANUSCRIPT / f'{article}.tex',
            'supplement.tex': MANUSCRIPT / f'{supplement}.tex',
            'body.tex': MANUSCRIPT / 'body.tex',
            'supporting_information_body.tex': MANUSCRIPT / 'supporting_information_body.tex',
            'references.bib': MANUSCRIPT / 'references.bib',
            'main.bbl': MANUSCRIPT / 'compiled' / f'{article}.bbl',
            'supplement.bbl': MANUSCRIPT / 'compiled' / f'{supplement}.bbl',
            'article_preview.pdf': MANUSCRIPT / 'compiled' / f'{article}.pdf',
            'supplement_preview.pdf': MANUSCRIPT / 'compiled' / f'{supplement}.pdf',
            'figure_source/draw_probe_pipeline.py': ROOT / 'scripts' / 'draw_probe_pipeline.py',
        }
        figure_paths = {
            figure for source in sources.values() if source.suffix == '.tex'
            for figure in FIGURES.findall(source.read_text())
        }
        sources.update({figure: MANUSCRIPT / figure for figure in figure_paths})
        for folder in ('pipeline_icons', 'pipeline_fonts', 'pipeline_data'):
            for asset in (MANUSCRIPT / 'figures' / folder).iterdir():
                if asset.is_file():
                    sources[f'figure_source/{folder}/{asset.name}'] = asset
        if journal == 'Digital_Discovery':
            sources['rsc_review.sty'] = MANUSCRIPT / 'rsc_review.sty'

        for target, source in sources.items():
            path = project / target
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, path)

        attribution = (
            'The RSC layout derives from the Royal Society of Chemistry author template '
            '(copyright Royal Society of Chemistry, 2016).\n'
            'https://www.rsc.org/publishing/publish-with-us/publish-a-journal-article/article-templates\n'
            if journal == 'Digital_Discovery' else
            'The ACS layout uses the standard TeX Live achemso class and bibliography style '
            '(LPPL 1.3c or later, https://github.com/josephwright/achemso).\n'
        )
        (project / 'TEX_SOURCES.txt').write_text(attribution, encoding='utf-8')
        (project / 'README_ZH.txt').write_text(
            f'{journal} · LaTeX 项目\n\n'
            '上传此 ZIP 后，将主文件选为 main.tex，编译器选 XeLaTeX。\n'
            '正文直接编辑 body.tex，摘要、题目、作者和文末声明编辑 main.tex。\n'
            '补充材料直接编辑 supporting_information_body.tex。\n'
            '编译补充材料时，把主文件改为 supplement.tex。\n'
            '参考文献编辑 references.bib，图片位于 figures/。\n'
            '架构图的布局、字体、图标和权重数据位于 figure_source/。安装 Matplotlib 和 Pillow 后，\n'
            '运行 python figure_source/draw_probe_pipeline.py --assets figure_source/pipeline_icons --output figures 重建架构图。\n'
            '本地编译可用 latexmk -xelatex main.tex，或依次运行 XeLaTeX、BibTeX、XeLaTeX、XeLaTeX。\n'
            '使用标准 TeX Live 环境，其中包括 achemso、RSC 文献样式和所用字体。\n'
            '随包的 bbl 是已生成的参考文献排版文件，更新引用后请重新运行 BibTeX。\n',
            encoding='utf-8',
        )
        archive = output / f'{journal}_LaTeX_Project.zip'
        members = [*sources, 'TEX_SOURCES.txt', 'README_ZH.txt']
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
            for member in sorted(members):
                zipped.write(project / member, member)
        with zipfile.ZipFile(archive) as zipped:
            if corrupt := zipped.testzip():
                raise ValueError(f'Invalid LaTeX archive member: {corrupt}')
        print(archive)


if __name__ == '__main__':
    main()
