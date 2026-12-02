"""Create journal-specific, directly editable LaTeX projects."""
import argparse
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / 'manuscript'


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
        project.mkdir(exist_ok=True)
        for source, target in (
            (article + '.tex', 'main.tex'),
            (supplement + '.tex', 'supplement.tex'),
            ('body.tex', 'body.tex'),
            ('supporting_information_body.tex', 'supporting_information_body.tex'),
            ('references.bib', 'references.bib'),
            ('compiled/' + article + '.bbl', 'main.bbl'),
            ('compiled/' + supplement + '.bbl', 'supplement.bbl'),
            ('compiled/' + article + '.pdf', 'article_preview.pdf'),
            ('compiled/' + supplement + '.pdf', 'supplement_preview.pdf'),
        ):
            shutil.copy2(MANUSCRIPT / source, project / target)
        figures = project / 'figures'
        figures.mkdir(exist_ok=True)
        for source in (MANUSCRIPT / 'figures').glob('*.pdf'):
            if source.name != 'probe_architecture.pdf':
                shutil.copy2(source, figures / source.name)
        figure_source = project / 'figure_source'
        figure_source.mkdir(exist_ok=True)
        shutil.copy2(ROOT / 'scripts' / 'draw_probe_pipeline.py', figure_source)
        for folder in ('pipeline_icons', 'pipeline_fonts', 'pipeline_data'):
            shutil.copytree(MANUSCRIPT / 'figures' / folder, figure_source / folder, dirs_exist_ok=True)
        if journal == 'Digital_Discovery':
            shutil.copy2(MANUSCRIPT / 'rsc_review.sty', project / 'rsc_review.sty')
            reference = project / 'template_reference'
            reference.mkdir(exist_ok=True)
            shutil.copy2(MANUSCRIPT / 'rsc_official_article_template.tex', reference / 'rsc_official_article_template.tex')
        attribution = (
            'The RSC layout derives from the Royal Society of Chemistry author template '
            '(copyright RSC 2016); the retained publisher template is in template_reference/.\n'
            if journal == 'Digital_Discovery' else
            'The ACS layout uses the standard TeX Live achemso class and bibliography style '
            '(LPPL 1.3c or later; https://github.com/josephwright/achemso).\n'
        )
        (project / 'TEX_SOURCES.txt').write_text(attribution, encoding='utf-8')
        (project / 'README_ZH.txt').write_text(
            f'{journal} · LaTeX 项目\n\n'
            '上传此 ZIP 后，将主文件选为 main.tex，编译器选 XeLaTeX。\n'
            '正文直接编辑 body.tex，摘要、题目、作者和文末声明编辑 main.tex。\n'
            '补充材料直接编辑 supporting_information_body.tex。\n'
            '编译补充材料时，把主文件改为 supplement.tex。\n'
            '参考文献编辑 references.bib，图片位于 figures/。\n'
            '项目包含正文、PDF 插图和参考文献源文件，可直接在 Project 或 Overleaf 修改。\n'
            '架构图的布局和原始图标位于 figure_source/。安装 Matplotlib 和 Pillow 后，\n'
            '运行 python figure_source/draw_probe_pipeline.py --assets figure_source/pipeline_icons --output figures 重建架构图。\n'
            '本地编译使用 XeLaTeX、BibTeX、XeLaTeX、XeLaTeX，或 latexmk -xelatex main.tex。\n'
            '使用标准 TeX Live 环境，其中包括 achemso、rsc 文献样式和所用字体。\n'
            '随包的 bbl 是已生成的参考文献排版文件，更新引用后请重新运行 BibTeX。\n',
            encoding='utf-8',
        )
        archive = output / f'{journal}_LaTeX_Project.zip'
        with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
            for path in sorted(project.rglob('*')):
                if path.is_file():
                    zipped.write(path, path.relative_to(project))
        with zipfile.ZipFile(archive) as zipped:
            assert zipped.testzip() is None
        print(archive)


if __name__ == '__main__':
    main()
