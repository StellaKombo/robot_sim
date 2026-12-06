#!/usr/bin/env python3
"""Prepare native vector equations and an Inkscape-cropped hardware image."""
import base64
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'data/data/paper_framework/inkscape'
WORK = OUT / '_working'
ASSETS = OUT / 'assets'
MATH = {
    'lift': r'z_k=H_\theta(x_k)=[\bar{x}_k^\top\;h_\theta(\bar{x}_k)^\top]^\top',
    'raw_next': r'\widetilde z_{k+1}',
    'operator': r'A_\phi(u_k)',
    'physics': r'\widehat x_{k+1}=\Phi(x_k,\mathcal C\widetilde z_{k+1})',
    'relift': r'z_{k+1}=H_\theta(\widehat x_{k+1})',
    'transfer': r'(H_\theta,A_\phi,\Phi)',
    'objective': r'U^\star\approx\underset{U\in\mathcal U^N}{\operatorname{arg\,min}}\;J(\widehat X,U;r,\mathcal O)',
    'rollout_raw': r'\widetilde z_{i+1}=A_\phi(u_i)H_\theta(\widehat x_i)',
    'rollout_physics': r'\widehat x_{i+1}=\Phi(\widehat x_i,\mathcal C\widetilde z_{i+1})',
    'initial': r'\widehat x_0=x_k,\qquad i=0,\ldots,N-1',
    'command': r'u_k^\star',
    'state': r'x_k',
    'qdes': r'q_k^{\mathrm{des}}',
    'torque': r'\tau_k',
    'policy': r'\pi',
    'xbar': r'\bar x',
    'htheta': r'h_\theta',
}


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    math_dir = WORK / 'equations'
    math_dir.mkdir(parents=True, exist_ok=True)
    tex = '\\documentclass{article}\n\\usepackage{times,mathptmx,amsmath}\n'
    tex += '\\usepackage[active,tightpage]{preview}\n\\setlength{\\PreviewBorder}{0pt}\n'
    tex += '\\pagestyle{empty}\n\\begin{document}\n'
    for value in MATH.values():
        tex += '\\begin{preview}\\fontsize{12}{14}\\selectfont$\\displaystyle ' + value + '$\\end{preview}\n'
    tex += '\\end{document}\n'
    (math_dir / 'equations.tex').write_text(tex)
    with (math_dir / 'build.log').open('w') as log:
        subprocess.run(['latex', '-interaction=nonstopmode', '-halt-on-error',
            'equations.tex'], cwd=math_dir, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run(['dvisvgm', '--no-fonts', '--exact-bbox', '--bbox=min',
            '--page=1-', '--output=equation-%p.svg', 'equations.dvi'],
            cwd=math_dir, stdout=log, stderr=subprocess.STDOUT, check=True)
    for page, name in enumerate(MATH, 1):
        (ASSETS / (name + '.svg')).write_bytes((math_dir / f'equation-{page:02d}.svg').read_bytes())
    (ASSETS / 'equations.json').write_text(json.dumps(MATH, indent=2)+'\n')
    # A direct crop of an existing hardware recording, rendered by Inkscape.
    # No synthesized pixels, stretching, recoloring or background replacement.
    source = ROOT / 'data/data/paper_r1/_working/full_task_source_frames/kcf_017s.png'
    encoded = base64.b64encode(source.read_bytes()).decode()
    x0, y0, width, height = 760, 560, 940, 1040
    crop = f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="{width}px" height="{height}px" viewBox="0 0 {width} {height}">
        <image x="{-x0}" y="{-y0}" width="3840" height="2160"
        xlink:href="data:image/png;base64,{encoded}"/></svg>'''
    crop_path = WORK / 'hardware_crop.svg'
    crop_path.write_text(crop)
    env = dict(os.environ, OMP_NUM_THREADS='1', INKSCAPE_PROFILE_DIR=str(WORK / 'export_profile'))
    with (WORK / 'crop_export.log').open('w') as log:
        subprocess.run(['inkscape', str(crop_path), '--export-area-page',
            f'--export-width={width}', f'--export-filename={ASSETS / "hardware.png"}'],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (WORK / 'asset_provenance.json').write_text(json.dumps({
        'hardware_source':str(source), 'crop_xywh':[x0,y0,width,height],
        'image_processing':'Direct native Inkscape crop; no synthetic content.',
        'equations':'Native vector paths generated from the accompanying Times-style LaTeX.'},indent=2)+'\n')
    print('Prepared', len(MATH), 'vector equations and the human-free native hardware crop.')


if __name__ == '__main__':
    main()
