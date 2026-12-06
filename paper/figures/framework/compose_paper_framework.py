"""Native Inkscape composition for the current RSS manuscript.

Prepare LaTeX and preserved vector assets with ``prepare``; apply ``compose``
through inkscape_live.execute_inkex to retain a native editable Inkscape master.
The supplied original and earlier refinement are never overwritten.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import math as scalar_math
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'data/data/paper_framework/inkscape/hero_refined.svg'
ORIGINAL = Path('/home/subuntu/Downloads/hero(1).svg')
MANUSCRIPT = Path('/home/subuntu/.codex/attachments/cc58b17c-e939-4f5c-b900-833a6e313aee/Pasted text.txt')
OUT = ROOT / 'data/data/paper_framework/inkscape/review'
WORK = OUT / '_working'
ASSETS = OUT / 'assets'
SVG = 'http://www.w3.org/2000/svg'
INK = 'http://www.inkscape.org/namespaces/inkscape'
XLINK = 'http://www.w3.org/1999/xlink'
SODI = 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd'
BLUE = '#1F77B4'
INK_COLOR = '#24282C'
MUTED = '#555B62'
PALE = '#EDF4FA'
GRAY = '#EEEDE9'
WIDTH = 112
HEIGHT = 72
PAPER_WIDTH_FRACTION = 1.0
ONLINE_ROW_SHIFT = 3.5
DATA_FILL = '#FFF4DF'
MODEL_FILL = '#F0F2FA'
MPC_FILL = '#EDF4FB'
HARDWARE_FILL = '#F7EDE4'
GREEN = '#4F805B'
GREEN_FILL = '#E8F3E7'
PURPLE = '#7D6495'
PURPLE_FILL = '#EFE7F6'
PLOT_FONTS = json.loads((ROOT / 'paper/figures/style.json').read_text())['fonts']
# Improve print legibility without changing any panels, images, or arrows.
MATH_ENLARGEMENT = {
    'connected-kcf-prediction': 1.30,
    'physical-correction-equation': 1.25,
    'relifting-equation': 1.25,
    'mpc-formulation-equation': 1.28,
    'vector-lift_symbol': 1.25,
    'vector-operator': 1.25,
    'online-command-operator': 1.22,
    'vector-state': 1.15,
    'vector-command': 1.15,
    'vector-raw_state': 1.32,
    'vector-rollout_start': 1.15,
    'vector-rollout_end': 1.15,
    'initial-lifted-state-symbol': 1.15,
    **{name: 1.20 for name in (
        'offline-policy-symbol', 'collection-command-symbol',
        'offline-action-symbol', 'offline-torque-symbol',
        'collection-observation-symbol', 'vector-dataset_symbol',
        'vector-sequence', 'online-policy-symbol', 'selected-command-symbol',
        'hardware-action-symbol', 'hardware-torque-symbol',
        'measured-state-symbol', 'policy-observation-symbol')},
}

MATH = {
    'dataset': r'\mathcal D=\{(x_k,u_k,x_{k+1})\}',
    'lift': r'z(x)=[\bar{x}^{\top},\,h_\xi(\bar{x})^{\top}]^{\top}',
    'state': r'x_k',
    'command': r'u_k',
    'policy': r'\pi_\theta',
    'action': r'a_k',
    'torque': r'\tau',
    'lifted_state': r'z(\hat{x}_k)',
    'raw_lifted': r'\tilde z_{k+1}',
    'raw_state': r'\tilde x_{k+1}',
    'next_state': r'\hat x_{k+1}',
    'operator': r'\mathcal A_\phi(u_k)',
    'correction': r'\hat{x}_{k+1}=\Phi(\hat{x}_k,\tilde{x}_{k+1})',
    'relift': r'\hat{z}_{k+1}=z(\hat{x}_{k+1})',
    'raw_recurrence': r'\tilde z_{k+1}=\mathcal A_\phi(u_k)z(\hat{x}_k)',
    'objective': r'J_{\mathrm{ref}}+J_{\mathrm{cmd}}+J_{\mathrm{obs}}',
    'costs': r'\begin{gathered}J_{\mathrm{ref}}\\[-2pt]+\,J_{\mathrm{cmd}}\\[-2pt]+\,J_{\mathrm{obs}}\end{gathered}',
    'sequence': r'\mathbf u_k',
    'selected': r'u_k',
    'initial': r'x_k^{\mathrm 0}',
    'measured_state': r'x_k',
    'observation': r'o_k',
    'xbar': r'\bar{x}',
    'features': r'h_\xi',
    'loss': r'\mathcal L_{\mathrm{pred}}+\mathcal L_{\mathrm K}+\mathcal L_{\mathrm{geom}}',
    'training': r'\xi,\phi',
    'operator_bank': r'\mathcal A_\phi(u_k),\;\ldots,\;\mathcal A_\phi(u_{k+h_p-1})',
    'rollout_start': r'\hat z_k',
    'rollout_next': r'\hat z_{k+1}',
    'rollout_end': r'\hat z_{k+h_p}',
    'dots': r'\cdots',
    'score': r'J_{\mathrm{ref}}+J_{\mathrm{cmd}}+J_{\mathrm{obs}}',
    'lift_symbol': r'z(x_k)',
    'phi_symbol': r'\Phi',
    'dataset_symbol': r'\mathcal D',
    'compact_recurrence': r'\tilde z_{k+1}=\mathcal A_\phi(u_k)\hat z_k',
    'compact_objective': r'\min_{\mathbf u_k}J',
    'mpc_formulation': r'\begin{aligned}\min_{\mathbf u_k}\quad&J_{\mathrm{ref}}+J_{\mathrm{cmd}}+J_{\mathrm{obs}}\\[-1pt]\text{subject to}\quad&u_i\in\mathcal U,\\[-1pt]&|u_i-u_{i-1}|\leq\Delta t\,\dot u_{\max}.\end{aligned}',
    'score_symbol': r'J',
    'horizon_operator': r'\mathcal A_\phi(u_i)',
}


def run(args, **kwargs):
    env = dict(os.environ, OMP_NUM_THREADS='1',
               INKSCAPE_PROFILE_DIR=str(WORK / 'export_profile'))
    return subprocess.run(args, env=env, check=True, **kwargs)


def prepare(equations_only=False):
    from lxml import etree
    ASSETS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    equations = WORK / 'latex'
    equations.mkdir(exist_ok=True)
    # The manuscript uses times + amsmath, with default Computer Modern math.
    # Do not silently replace the math alphabet with mathptmx/newtxmath.
    tex = ('\\documentclass{article}\n\\usepackage{times,amsmath,amsfonts}\n'
           '\\usepackage[active,tightpage]{preview}\n'
           '\\setlength{\\PreviewBorder}{0pt}\n\\pagestyle{empty}\n'
           '\\begin{document}\n')
    for value in MATH.values():
        tex += ('\\begin{preview}\\fontsize{9}{10}\\selectfont$\\displaystyle '
                + value + '$\\end{preview}\n')
    tex += '\\end{document}\n'
    (equations / 'equations.tex').write_text(tex)
    with (equations / 'build.log').open('w') as log:
        run(['latex', '-interaction=nonstopmode', '-halt-on-error', 'equations.tex'],
            cwd=equations, stdout=log, stderr=subprocess.STDOUT)
        run(['dvisvgm', '--no-fonts', '--exact-bbox', '--bbox=min', '--page=1-',
             '--output=equation-%p.svg', 'equations.dvi'],
            cwd=equations, stdout=log, stderr=subprocess.STDOUT)
    for page, name in enumerate(MATH, 1):
        candidates = [equations / f'equation-{page:02d}.svg',
                      equations / f'equation-{page}.svg']
        source = next(p for p in candidates if p.exists())
        shutil.copyfile(source, ASSETS / (name + '.svg'))
    shutil.copyfile(equations / 'equations.tex', ASSETS / 'equations.tex')
    (ASSETS / 'equations.json').write_text(json.dumps(MATH, indent=2) + '\n')
    if equations_only:
        print(json.dumps({'output': str(ASSETS), 'equations': len(MATH)}))
        return

    tree = etree.parse(str(SOURCE))
    root = tree.getroot()
    vb = [float(v) for v in root.get('viewBox').split()]
    px_per_unit = 180 / 25.4 * 96 / vb[2]
    ids = ['g278', 'g299', 'g299-6', 'g135']
    bounds = subprocess.check_output(['inkscape', str(SOURCE),
        '--query-id=' + ','.join(ids), '--query-x', '--query-y',
        '--query-width', '--query-height'], text=True).strip().splitlines()
    values = [[float(v) / px_per_unit for v in line.split(',')] for line in bounds]
    geometry = {}
    for j, name in enumerate(ids):
        e = root.xpath(f'//*[@id="{name}"]')[0]
        box = [values[k][j] for k in range(4)]
        asset = etree.Element('{' + SVG + '}svg', nsmap={None: SVG, 'xlink': XLINK})
        asset.set('viewBox', ' '.join(map(str, box)))
        wrapper = etree.SubElement(asset, '{' + SVG + '}g')
        ancestors = [p for p in e.iterancestors() if p.tag == '{' + SVG + '}g']
        for parent in ancestors[::-1]:
            if parent.get('transform'):
                wrapper = etree.SubElement(wrapper, '{' + SVG + '}g',
                    transform=parent.get('transform'))
        child = copy.deepcopy(e)
        for element in child.iter():
            if element.tag == '{' + SVG + '}rect':
                element.set('rx', str(float(element.get('width')) * .15))
                element.set('ry', str(float(element.get('height')) * .18))
                if 'display:none' not in element.get('style', ''):
                    fill = {'g278': '#CDE6E3', 'g299': '#DCD0ED',
                            'g299-6': '#F2CB80', 'g135': '#F2CB80'}[name]
                    style = re.sub(r'fill:#[0-9A-Fa-f]{6}', 'fill:' + fill,
                                   element.get('style', ''))
                    element.set('style', re.sub(r'stroke-width:[\d.]+',
                                               'stroke-width:3.2', style))
        wrapper.append(child)
        etree.ElementTree(asset).write(str(ASSETS / (name + '.svg')),
            encoding='utf-8', xml_declaration=True)
        geometry[name] = box
    for name in ['hardware.png', 'simulation.png']:
        shutil.copyfile(SOURCE.parent / 'assets' / name, ASSETS / name)
    motion_source = ROOT / 'data/data/paper_r4/draft/running_kcf.png'
    shutil.copyfile(motion_source, ASSETS / 'hardware_motion.png')
    if not (OUT / 'framework.svg').exists():
        shutil.copyfile(SOURCE, OUT / 'framework.svg')
    provenance = {
        'original': str(ORIGINAL),
        'original_sha256': hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
        'previous_master': str(SOURCE),
        'preserved_original_network_groups': geometry,
        'math_font': 'Computer Modern, matching times+amsmath manuscript',
        'label_font': 'Nimbus Roman (Times-compatible), editable SVG text',
        'raster_assets': 'Existing human-free running motion composite, cropped with native SVG clipping',
        'motion_source': str(motion_source),
        'motion_source_sha256': hashlib.sha256(motion_source.read_bytes()).hexdigest(),
        'motion_clip_pixels': [1490, 90, 2420, 1080],
        'target_mm': [WIDTH, HEIGHT],
        'status': 'Review draft; user approval pending',
    }
    (WORK / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    payload = {'operation': 'execute_inkex', 'payload':
        "from pathlib import Path\n"
        f"namespace={{'__file__':{str(Path(__file__))!r},'__name__':'inkscape_composition'}}\n"
        f"exec(compile(Path({str(Path(__file__))!r}).read_text(), '<compose-framework>', 'exec'), namespace)\n"
        "result=namespace['compose'](svg,etree)"}
    (WORK / 'compose.json').write_text(json.dumps(payload))
    print(json.dumps({'output': str(OUT), 'equations': len(MATH),
                      'preserved_network_groups': ids}))


def compose(svg, etree):
    """Run inside Inkscape: replace composition with editable native SVG groups."""
    for element in list(svg):
        svg.remove(element)
    for name in list(svg.attrib):
        if name not in ['id', 'version', '{http://www.w3.org/XML/1998/namespace}space']:
            del svg.attrib[name]
    svg.set('width', f'{WIDTH}mm')
    svg.set('height', f'{HEIGHT}mm')
    svg.set('viewBox', f'0 0 {WIDTH} {HEIGHT}')
    svg.set('{' + SODI + '}docname', 'framework.svg')
    defs = etree.SubElement(svg, '{' + SVG + '}defs')
    for color, name in [(INK_COLOR, 'ink'), (BLUE, 'blue'), ('#778593', 'muted')]:
        marker = etree.SubElement(defs, '{' + SVG + '}marker',
            id='arrow-' + name, orient='auto', markerUnits='userSpaceOnUse',
            markerWidth='1.3', markerHeight='1.3', refX='1.25', refY='0',
            viewBox='0 -0.65 1.3 1.3')
        etree.SubElement(marker, '{' + SVG + '}path',
            d='M0,-0.57 L1.25,0 L0,0.57 Z', fill=color)

    def group(id, label, parent=None, layer=False):
        element = etree.SubElement(parent if parent is not None else svg,
            '{' + SVG + '}g', id=id)
        element.set('{' + INK + '}label', label)
        if layer:
            element.set('{' + INK + '}groupmode', 'layer')
        return element

    background = group('paper-background', 'Background', layer=True)
    offline = group('offline', 'Offline data and model learning', layer=True)
    online = group('online', 'Online MPC and hardware execution', layer=True)
    online.set('transform', f'translate(0,{-ONLINE_ROW_SHIFT})')
    signals = group('signals', 'Transfer and feedback signals', layer=True)
    online_signals = group('online-signals', 'Reference, command and state feedback', signals)
    online_signals.set('transform', f'translate(0,{-ONLINE_ROW_SHIFT})')

    def rect(id, x, y, width, height, parent, fill='white', stroke=INK_COLOR,
             sw=.32, radius=1.4):
        element = etree.SubElement(parent, '{' + SVG + '}rect', id=id,
            x=str(x), y=str(y), width=str(width), height=str(height),
            fill=fill, stroke=stroke, **{'stroke-width': str(sw),
                                        'stroke-linejoin': 'round',
                                        'rx': str(radius), 'ry': str(radius)})
        return element

    def path(id, d, parent, color=INK_COLOR, width=.32, arrow=True, dashed=False):
        element = etree.SubElement(parent, '{' + SVG + '}path', id=id,
            d=d, fill='none', stroke=color, **{'stroke-width': str(width),
                'stroke-linejoin': 'round', 'stroke-linecap': 'round'})
        if arrow:
            name = 'blue' if color == BLUE else 'muted' if color == '#778593' else 'ink'
            element.set('marker-end', 'url(#arrow-' + name + ')')
        if dashed:
            element.set('stroke-dasharray', '1.05,0.65')
        return element

    def text(id, content, x, y, parent, size=2.9, bold=False,
             color=INK_COLOR, anchor='middle', white=False):
        wrapper = group(id + '-group', content, parent)
        if white:
            width = len(content) * size * .46 + 1.3
            rect(id + '-backdrop', x - width / 2, y - size * .83,
                 width, size * 1.12, wrapper,
                 fill=white if isinstance(white, str) else 'white',
                 stroke='none', radius=.2)
        element = etree.SubElement(wrapper, '{' + SVG + '}text', id=id,
            x=str(x), y=str(y), **{'text-anchor': anchor, 'fill': color})
        element.set('style', f"font-family:'{PLOT_FONTS['raster_family']}';font-size:{size}px;"
            f"font-weight:{'bold' if bold else 'normal'};stroke:none")
        lines = content.split('\n')
        for i, line in enumerate(lines):
            child = etree.SubElement(element, '{' + SVG + '}tspan',
                x=str(x), y=str(y + i * size * 1.12))
            child.text = line
        return wrapper

    def vector(name, x, y, width, height, parent, id=None, scale_limit=None):
        source = etree.parse(str(ASSETS / (name + '.svg'))).getroot()
        vb = [float(v) for v in source.get('viewBox').split()]
        scale = min(width / vb[2], height / vb[3])
        if scale_limit is not None:
            scale = min(scale, scale_limit)
        wrapper = group(id or 'vector-' + name, name, parent)
        wrapper.set('transform',
            f'translate({x + (width - vb[2] * scale) / 2},{y + (height - vb[3] * scale) / 2}) '
            f'scale({scale}) translate({-vb[0]},{-vb[1]})')
        wrapper.set('data-source-asset', 'assets/' + name + '.svg')
        if name in MATH:
            wrapper.set('data-latex', MATH[name])
            wrapper.set('{' + INK + '}label', 'LaTeX: ' + MATH[name])
        prefix = (id or 'vector-' + name) + '-'
        names = {e.get('id'): prefix + e.get('id') for e in source.iter() if e.get('id')}
        for child in source:
            child = copy.deepcopy(child)
            for element in child.iter():
                for key, value in list(element.attrib.items()):
                    if key == 'id':
                        element.set(key, names[value])
                    else:
                        value = re.sub(r'url\(#([^\)]+)\)',
                            lambda m: 'url(#' + names.get(m[1], m[1]) + ')', value)
                        if value.startswith('#') and value[1:] in names:
                            value = '#' + names[value[1:]]
                        element.set(key, value)
            wrapper.append(child)
        return wrapper

    def math(name, cx, cy, parent, maxwidth=100, size=1., id=None):
        # DVI SVG coordinates use TeX pt; this scale maps the 9 pt source to mm.
        size *= MATH_ENLARGEMENT.get(id or 'vector-' + name, 1.)
        scale = 25.4 / 72 * size
        source = etree.parse(str(ASSETS / (name + '.svg'))).getroot()
        vb = [float(v) for v in source.get('viewBox').split()]
        width = min(maxwidth, vb[2] * scale)
        height = vb[3] * scale
        return vector(name, cx - width / 2, cy - height / 2, width, height,
                      parent, id=id, scale_limit=scale)

    def image(name, x, y, width, height, parent, crop=None, corner_radius=1.5):
        source = ASSETS / name
        ix, iy, iw, ih = x, y, width, height
        if crop is not None:
            from PIL import Image
            with Image.open(source) as source_image:
                pixel_width, pixel_height = source_image.size
            x0, y0, x1, y1 = crop
            scale = max(width/(x1-x0), height/(y1-y0))
            ix = x + (width-(x1-x0)*scale)/2 - x0*scale
            iy = y + (height-(y1-y0)*scale)/2 - y0*scale
            iw, ih = pixel_width*scale, pixel_height*scale
        element = etree.SubElement(parent, '{' + SVG + '}image',
            id='photo-' + source.stem, x=str(ix), y=str(iy),
            width=str(iw), height=str(ih), preserveAspectRatio='xMidYMid slice')
        element.set('{' + XLINK + '}href',
            'data:image/png;base64,' + base64.b64encode(source.read_bytes()).decode())
        clip = etree.SubElement(defs, '{' + SVG + '}clipPath', id='clip-' + source.stem)
        etree.SubElement(clip, '{' + SVG + '}rect', x=str(x), y=str(y),
                         width=str(width), height=str(height),
                         rx=str(corner_radius), ry=str(corner_radius))
        element.set('clip-path', 'url(#clip-' + source.stem + ')')
        return element

    rect('canvas', 0, 0, WIDTH, HEIGHT, background, stroke='none', radius=0)
    a = group('data-collection', 'Data Collection', offline)
    b = group('kcf-learning', 'Offline KCF Learning', offline)
    c = group('icem-planning', 'Sampling-Based MPC', online)
    execution = group('hardware-execution', 'Robotic System', online)

    panels = [
        ('a-frame', .5, .5, 38, 28.5, a, DATA_FILL),
        ('b-frame', 41, .5, 70.5, 28.5, b, MODEL_FILL),
        ('c-frame', 9.5, 34, 54.5, 41, c, MPC_FILL),
        ('hardware-frame', 70, 34, 41.5, 41, execution, HARDWARE_FILL)]
    for id, x, y, width, height, parent, fill in panels:
        rect(id, x, y, width, height, parent, fill=fill, sw=.4, radius=2)
        path(id + '-header', f'M{x + .2},{y + 5} H{x + width - .2}',
             parent, width=.23, arrow=False)
    text('a-title', 'Data Collection', 19.5, 4.15, a, 3.2, True)
    text('b-title', 'Offline KCF Learning', 76.25, 4.15, b, 3.2, True)
    text('c-title', 'Sampling-Based MPC', 36.75, 37.65, c, 3.2, True)
    text('hardware-title', 'Robotic System', 90.75, 37.65, execution, 3.2, True)

    # A. Commands and observations enter the same fixed policy used in D.
    # Both policy drawings import the identical original group at identical size.
    vector('g299-6', 7.5, 8.2, 12, 8, a, id='original-offline-policy')
    math('policy', 13.5, 7.0, a, maxwidth=4.5, size=.88,
         id='offline-policy-symbol')
    math('selected', 3.2, 11.0, a, maxwidth=4.8, size=.86,
         id='collection-command-symbol')
    path('collection-command-to-policy', 'M5.2,11 H8.186', a, width=.26)
    # The source PNG already has 90px rounded corners. Match its exact 600:490
    # aspect ratio, clip and border so transparency cannot leave corner gaps.
    image('simulation.png', 9.1, 18.0, 9.0, 7.35, a, corner_radius=1.35)
    rect('simulation-node', 9.1, 18.0, 9.0, 7.35, a,
         fill='none', stroke='#A57932', sw=.28, radius=1.35)
    text('simulation-label', 'MuJoCo', 13.6, 27.8, a, 3.0)
    rect('offline-pd-frame', 24.6, 9, 12.3, 6.4, a,
         fill='#F3E2BE', stroke='#A57932', sw=.3, radius=1.1)
    text('offline-pd-label', 'PD\nController', 30.75, 11.4, a, 2.65)
    path('offline-policy-action', 'M18.815,12.2 H24.6', a, width=.26)
    math('action', 21.2, 10.65, a, maxwidth=4.7, size=.84,
         id='offline-action-symbol')
    path('offline-pd-to-simulation', 'M30.75,15.4 V21.5 H18.1', a, width=.26)
    math('torque', 32.0, 18.4, a, maxwidth=4.5, size=.84,
         id='offline-torque-symbol')
    path('simulation-pd-feedback', 'M18.1,19.8 H26.5 V15.4', a,
         color='#778593', width=.23)
    path('simulation-feedback', 'M9.1,22.1 H2 V14.2 H8.186', a,
         color='#778593', width=.26)
    math('observation', 4.5, 17.4, a, maxwidth=4, size=.84,
         id='collection-observation-symbol')
    math('dataset_symbol', 35.5, 26.8, a, maxwidth=4.5, size=.9)
    # Training data enter the learning stage's header, not a predicted state.
    path('data-to-training', 'M37.5,26.8 H39.7 V3 H41', signals,
         color=BLUE, width=.27)

    # B. Two separable branches feed the displayed prediction equation.
    math('state', 44.5, 9.5, b, maxwidth=5.3, size=.86)
    path('state-to-lift', 'M46.7,9.5 H50.6', b, width=.25)
    rect('lift-node', 50.6, 7.1, 15.7, 4.8, b,
         fill='#CDE6E3', stroke='#4D8782', sw=.3, radius=1.0)
    math('lift_symbol', 58.45, 9.5, b, maxwidth=13.7, size=.92,
         id='vector-lift_symbol')
    path('lift-to-prediction', 'M66.3,9.5 H77.8', b,
         color=BLUE, width=.27)
    math('rollout_start', 70.2, 7.85, b, maxwidth=4.0, size=.84,
         id='initial-lifted-state-symbol')
    math('command', 44.5, 15.7, b, maxwidth=5.3, size=.86)
    path('command-to-operator', 'M46.7,15.7 H50.6', b, width=.25)
    rect('operator-node', 50.6, 13.3, 15.7, 4.8, b,
         fill=PURPLE_FILL, stroke=PURPLE, sw=.3, radius=1.0)
    math('operator', 58.45, 15.7, b, maxwidth=13.8, size=.86)
    path('operator-to-prediction', 'M66.3,15.7 H73 V13 H77.8', b,
         color=BLUE, width=.27)
    rect('prediction-equation-frame', 77.8, 8.0, 30.6, 6.4, b,
         fill='#F8F8FE', stroke=BLUE, sw=.32, radius=1.2)
    math('compact_recurrence', 93.1, 11.2, b, maxwidth=25.3, size=.9,
         id='connected-kcf-prediction')
    text('state-recovery-label', 'Recover state', 101.2, 17.5, b,
         2.4, anchor='end')
    correction = group('physics-informed-correction',
                       'Physics-informed correction followed by re-lifting', b)
    correction_frame = rect('correction-frame', 43, 19.0, 66.2, 9.2, correction,
         fill=GREEN_FILL, stroke=GREEN, sw=.32, radius=1.3)
    correction_frame.set('stroke-dasharray', '1.6,.9')
    correction_frame.set('stroke-linecap', 'butt')
    text('correction-title', 'Physics-Informed Correction', 76.1, 21.1,
         correction, 2.4, True, color=GREEN)
    rect('physical-correction-frame', 77.8, 22.0, 30.6, 5.3, correction,
         fill='#F9FCF8', stroke=GREEN, sw=.26, radius=.85)
    rect('relifting-frame', 43.8, 22.0, 24.2, 5.3, correction,
         fill='#F9FCF8', stroke=GREEN, sw=.26, radius=.85)
    path('physical-readout-to-correction', 'M102,14.4 V22.0', correction,
         width=.27)
    math('correction', 93.1, 24.65, correction, maxwidth=28.8, size=.85,
         id='physical-correction-equation')
    path('corrected-state-to-relift', 'M77.8,24.65 H68', correction,
         color=BLUE, width=.25)
    math('relift', 55.9, 24.65, correction, maxwidth=23.6, size=.85,
         id='relifting-equation')
    # Re-lifted output rejoins after the initial lift, avoiding a double lift.
    path('correction-recurrent-loop',
         'M43.8,24.65 H42 V6.2 H74.1 V9.5 H77.8', b,
         color=BLUE, width=.24)
    etree.SubElement(b, '{' + SVG + '}circle', id='corrected-lifted-junction',
        cx='74.1', cy='9.5', r='.25', fill=BLUE)

    # Reference is a separate framework input, as requested.
    rect('reference-frame', .5, 34, 4, 41, online_signals,
         fill='#F7F3E9', stroke=INK_COLOR, sw=.4, radius=1.1)
    reference_label = text('reference-input', 'Reference Trajectory', 2.5, 55.4,
                           online_signals, 3.2, True)
    reference_label.set('transform', 'rotate(-90,2.5,54.5)')
    path('reference-to-formulation', 'M4.5,54.5 H9.5', online_signals, width=.28)
    # Direct model transfer uses the free lane right of the optimization.
    # It must not resemble a second panel boundary or cross the reference wire.
    path('learned-model-transfer', f'M63,29 V{57.6-ONLINE_ROW_SHIFT} H51.25',
         signals, color=BLUE, width=.26, dashed=True)

    # C. The formulation defines the task; the loop beneath evaluates it.
    math('mpc_formulation', 36.75, 47.5, c, maxwidth=51.5, size=.86,
         id='mpc-formulation-equation')
    rect('icem-sampling-frame', 10.5, 58.5, 11, 7.5, c,
         fill='#FFF0D6', stroke='#A57932', sw=.3, radius=1.1)
    text('sampling-label', 'Sample', 16, 61.45, c, 3.0)
    path('samples-to-predictor', 'M21.5,62.25 H25.75', c, width=.27)
    math('sequence', 16, 64.2, c, maxwidth=4.5, size=.84)
    rect('online-predictor-frame', 25.75, 56.15, 25.5, 12.2, c,
         fill='#E0EDF8', stroke=BLUE, sw=.32, radius=1.3)
    text('online-predictor-title', 'KCF rollouts', 38.5, 58.7,
         c, 2.35, True, color=BLUE)
    for j in range(2):
        rect('online-operator-bank-' + str(j), 27.75+j*.5, 59.4-j*.4,
             21, 3.9, c, fill=PURPLE_FILL, stroke=PURPLE,
             sw=.18, radius=.55)
    math('horizon_operator', 38.5, 61.05, c, maxwidth=19.5, size=.84,
         id='online-command-operator')
    math('rollout_start', 29.3, 66.35, c, maxwidth=4.8, size=.84)
    math('dots', 37.15, 66.35, c, maxwidth=3, size=.84)
    math('rollout_end', 45.7, 66.35, c, maxwidth=9, size=.84)
    path('corrected-rollout-first-link', 'M31.1,66.35 H35.45', c,
         color=BLUE, width=.24)
    path('corrected-rollout-last-link', 'M39.15,66.35 H41.65', c,
         color=BLUE, width=.24)
    path('bank-to-step', 'M30.75,63.3 V66.35', c, color=BLUE, width=.22)
    path('predictions-to-cost', 'M51.25,62.25 H55.5', c, width=.27)
    rect('cost-frame', 55.5, 58.5, 7.5, 7.5, c,
         fill=PURPLE_FILL, stroke=PURPLE, sw=.3, radius=1.1)
    text('score-label', 'Score', 59.25, 63.1, c, 2.95)
    path('elite-update-loop', 'M59.25,66 V70.9 H16 V66', c, width=.27)
    text('elite-update-label', 'Elites', 36.75, 73.3, c, 3.0)

    # D. Exactly the same original policy artwork now drives a real motion panel.
    vector('g299-6', 74.5, 66, 12, 8, execution, id='original-online-policy')
    math('policy', 80.5, 64.5, execution, maxwidth=7, size=.88,
         id='online-policy-symbol')
    path('selected-command', 'M60.75,66 V72.5 H73 V70 H75.186',
         online_signals, color=BLUE, width=.33)
    math('selected', 66.5, 71.1, online_signals, maxwidth=4.8, size=.86,
         id='selected-command-symbol')
    image('hardware_motion.png', 80.75, 40.5, 20, 21.3, execution,
          crop=(1490, 90, 2420, 1080))
    rect('hardware-photo-border', 80.75, 40.5, 20, 21.3, execution,
         fill='none', sw=.28, radius=1.3)
    rect('online-pd-frame', 92.85, 66.75, 12.3, 6.5, execution,
         fill='#EED6BE', stroke='#A57932', sw=.3, radius=1.1)
    text('online-pd-label', 'PD\nController', 99, 69.15, execution, 2.65)
    path('policy-to-pd', 'M85.815,70 H92.85', online_signals, width=.27)
    math('action', 89.53, 68.6, online_signals, maxwidth=4.2, size=.84,
         id='hardware-action-symbol')
    path('pd-to-hardware', 'M99,66.75 V61.8', online_signals, width=.27)
    math('torque', 100.25, 64.2, online_signals, maxwidth=4.2, size=.84,
         id='hardware-torque-symbol')
    path('hardware-pd-feedback', 'M100.75,55 H110 V70 H105.15',
         online_signals, color='#778593', width=.23)
    path('hardware-state-feedback', 'M80.75,43 H68 V46.4 H64',
         online_signals, width=.27)
    math('measured_state', 66, 45.0, online_signals, maxwidth=4, size=.84,
         id='measured-state-symbol')
    etree.SubElement(online_signals, '{' + SVG + '}circle', id='feedback-branch-junction',
        cx='68', cy='46.4', r='.24', fill=INK_COLOR)
    path('observation-branch', 'M68,46.4 V67.8 H75.186',
         online_signals, color='#778593', width=.23)
    math('observation', 73.1, 66.1, online_signals, maxwidth=4, size=.84,
         id='policy-observation-symbol')

    build_animation_frames(svg, etree)
    return {'dimensions_mm': [WIDTH, HEIGHT],
            'notation': 'xi/phi learned KCF; theta fixed locomotion policy',
            'groups': ['data-collection', 'kcf-learning', 'icem-planning', 'hardware-execution'],
            'policy_network_artwork_identical': True,
            'editable_labels': len(svg.xpath('//*[local-name()="text"]')),
            'status': 'Compact one-column review draft'}


def build_animation_frames(svg, etree):
    """Run in Inkscape/Inkex; animate copies without modifying the master."""
    frame_dir = WORK / 'animation_svgs'
    frame_dir.mkdir(exist_ok=True)
    for old in frame_dir.glob('frame_*.svg'):
        old.unlink()
    panels = {'data-collection', 'kcf-learning', 'icem-planning', 'hardware-execution'}
    signals = {
        'data-to-training', 'learned-model-transfer', 'reference-frame',
        'reference-input-group', 'reference-to-formulation', 'selected-command',
        'selected-command-symbol', 'policy-to-pd', 'hardware-action-symbol',
        'pd-to-hardware', 'hardware-torque-symbol', 'hardware-pd-feedback',
        'hardware-state-feedback', 'measured-state-symbol', 'feedback-branch-junction',
        'observation-branch', 'policy-observation-symbol',
    }
    # name, newly revealed panels, arrow paths, highlighted nodes, other signals.
    stages = [
        ('Collect closed-loop data', ['data-collection'],
         ['collection-command-to-policy', 'offline-policy-action',
          'offline-pd-to-simulation', 'simulation-feedback'],
         ['a-frame'], []),
        ('Transfer dataset D to offline learning', ['kcf-learning'],
         ['data-to-training'], ['b-frame'], []),
        ('Lift the state and construct the input-dependent matrix', [],
         ['state-to-lift', 'command-to-operator'], ['lift-node', 'operator-node'], []),
        ('Compute the raw KCF prediction', [],
         ['lift-to-prediction', 'operator-to-prediction'], ['prediction-equation-frame'], []),
        ('Recover physical state and apply physics-informed correction', [],
         ['physical-readout-to-correction'], ['physical-correction-frame'], []),
        ('Re-lift the corrected state', [],
         ['corrected-state-to-relift'], ['relifting-frame'], []),
        ('Repeat prediction using the corrected lifted state', [],
         ['correction-recurrent-loop'], ['prediction-equation-frame'], []),
        ('Supply the reference trajectory', [],
         [], ['reference-frame'],
         ['reference-frame', 'reference-input-group']),
        ('Feed the learned predictor and reference into MPC', ['icem-planning'],
         ['learned-model-transfer', 'reference-to-formulation'], ['online-predictor-frame'], []),
        ('Sample command sequences', [],
         ['samples-to-predictor'], ['icem-sampling-frame'], []),
        ('Evaluate multi-step KCF rollouts', [],
         ['bank-to-step', 'corrected-rollout-first-link', 'corrected-rollout-last-link'],
         ['online-predictor-frame'], []),
        ('Score candidate trajectories', [],
         ['predictions-to-cost'], ['cost-frame'], []),
        ('Update sampling using elites', [],
         ['elite-update-loop'], ['icem-sampling-frame'], []),
        ('Apply the selected locomotion command', ['hardware-execution'],
         ['selected-command'], ['original-online-policy'], ['selected-command-symbol']),
        ('Pass policy actions to PD control', [],
         ['policy-to-pd'], ['online-pd-frame'], ['hardware-action-symbol']),
        ('Apply joint torques to the robot', [],
         ['pd-to-hardware'], ['hardware-photo-border'], ['hardware-torque-symbol']),
        ('Update state feedback and re-plan', [],
         ['hardware-state-feedback', 'observation-branch', 'hardware-pd-feedback'],
         ['c-frame'], ['measured-state-symbol', 'feedback-branch-junction',
                       'policy-observation-symbol']),
        ('Complete framework', [], [], [], list(signals)),
    ]

    def polyline(path_data):
        tokens = re.findall(r'[MHVLmhvl]|[-+]?(?:\d*\.\d+|\d+)', path_data)
        points, i, command, x, y = [], 0, None, 0., 0.
        while i < len(tokens):
            if tokens[i] in 'MHVLmhvl':
                command = tokens[i]
                i += 1
            if command in ('M', 'L'):
                x, y = float(tokens[i]), float(tokens[i+1]); i += 2
            elif command == 'H':
                x = float(tokens[i]); i += 1
            elif command == 'V':
                y = float(tokens[i]); i += 1
            else:
                raise ValueError('Animation expects absolute orthogonal paths: '+path_data)
            points.append((x, y))
        lengths = [scalar_math.hypot(b[0]-a[0], b[1]-a[1])
                   for a, b in zip(points, points[1:])]
        return points, lengths, sum(lengths)

    def trace(frame, object_id, progress):
        if progress <= 0:
            return
        base = frame.xpath('//*[@id="'+object_id+'"]')[0]
        points, lengths, length = polyline(base.get('d'))
        overlay = copy.deepcopy(base)
        overlay.set('id', 'animation-trace-'+object_id)
        overlay.set('opacity', '1')
        overlay.set('stroke', BLUE)
        overlay.set('stroke-width', '.54')
        overlay.set('stroke-dasharray', f'{length},{length}')
        overlay.set('stroke-dashoffset', str(length*(1-progress)))
        overlay.attrib.pop('marker-end', None)
        if progress >= .999:
            overlay.set('marker-end', 'url(#arrow-blue)')
        base.getparent().append(overlay)
        if progress < .999:
            distance = length*progress
            for a, b, segment in zip(points, points[1:], lengths):
                if distance <= segment:
                    ratio = distance/segment if segment else 0.
                    etree.SubElement(base.getparent(), '{'+SVG+'}circle',
                        id='animation-head-'+object_id,
                        cx=str(a[0]+ratio*(b[0]-a[0])),
                        cy=str(a[1]+ratio*(b[1]-a[1])), r='.48',
                        fill=BLUE, stroke='white', **{'stroke-width': '.12'})
                    break
                distance -= segment

    base_svg = copy.deepcopy(svg)
    # Reuse original local raster assets rather than duplicating their base64
    # payload in every temporary SVG. The paper master stays self-contained.
    for image in base_svg.findall('.//{'+SVG+'}image'):
        asset = ASSETS / (image.get('id').removeprefix('photo-')+'.png')
        assert asset.exists(), asset
        image.set('{'+XLINK+'}href', asset.as_uri())
    available = {e.get('id') for e in base_svg.iter()}
    revealed, done_signals, timeline, frame_index = set(), set(), [], 0
    for stage_index, (name, new_panels, paths, nodes, extra_signals) in enumerate(stages):
        assert set(paths+nodes+extra_signals).issubset(available), name
        new_panels = set(new_panels)-revealed
        is_final = stage_index == len(stages)-1
        progress_values = [1.] if is_final else [0., .2, .4, .6, .8, 1.]
        for progress in progress_values:
            frame = copy.deepcopy(base_svg)
            for element in frame.iter():
                object_id = element.get('id')
                if object_id in panels:
                    opacity = 1. if object_id in revealed or is_final else .12
                    if object_id in new_panels:
                        opacity = .25+.75*progress
                    element.set('opacity', str(opacity))
                elif object_id in signals:
                    element.set('opacity', '1' if object_id in done_signals or is_final else '.12')
                if object_id in extra_signals:
                    element.set('opacity', '1')
                if object_id in paths:
                    element.set('opacity', '.22' if progress < 1. else '1')
                if object_id in nodes and element.tag == '{'+SVG+'}rect':
                    element.set('stroke-width', '.52')
            serial = stage_index in {0, 10}
            total = sum(polyline(frame.xpath('//*[@id="'+n+'"]')[0].get('d'))[2]
                        for n in paths) if serial else 0.
            travelled = progress*total
            for path_id in paths:
                if serial:
                    length = polyline(frame.xpath('//*[@id="'+path_id+'"]')[0].get('d'))[2]
                    path_progress = min(1., max(0., travelled/length))
                    travelled -= length
                else:
                    path_progress = progress
                trace(frame, path_id, path_progress)
            filename = f'frame_{frame_index:04d}.svg'
            etree.ElementTree(frame).write(str(frame_dir/filename),
                                          encoding='utf-8', xml_declaration=True)
            duration = 2. if is_final else .5 if progress == 1. else .125
            timeline.append({'index': frame_index, 'stage': stage_index,
                             'description': name, 'progress': progress,
                             'duration_s': duration, 'svg': filename})
            frame_index += 1
        revealed.update(new_panels)
        done_signals.update(set(paths)&signals)
        done_signals.update(extra_signals)
    result = {'interpretation': 'Illustrative framework flow, not measured timing',
              'source': str(OUT/'framework.svg'), 'fps': 8,
              'narrative_sequence': ['Data collection', 'Dataset transfer',
                  'KCF learning and correction', 'Reference trajectory',
                  'MPC rollout and scoring', 'Policy, PD control, and robot execution',
                  'Feedback and re-planning'],
              'duration_s': sum(item['duration_s'] for item in timeline),
              'stage_count': len(stages), 'frames': timeline}
    (frame_dir/'timeline.json').write_text(json.dumps(result, indent=2)+'\n')
    return {'stages': len(stages), 'frames': len(timeline),
            'duration_s': result['duration_s'], 'master_modified': False}


def render_animation():
    """Render native Inkscape snapshots, preserving every labelled connection."""
    snapshots = WORK/'animation_svgs'
    timeline = json.loads((snapshots/'timeline.json').read_text())
    frames_dir = OUT/'frames'
    frames_dir.mkdir(exist_ok=True)
    for old in frames_dir.glob('frame_*.png'):
        old.unlink()
    with (WORK/'animation_export.log').open('w') as log:
        for item in timeline['frames']:
            run(['inkscape', str(snapshots/item['svg']), '--export-area-page',
                 '--export-width=1800', '--export-background=white',
                 '--export-background-opacity=1', '--export-filename='+str(
                     frames_dir/f"frame_{item['index']:04d}.png")],
                stdout=log, stderr=subprocess.STDOUT)
        concat = WORK/'animation_concat.txt'
        entries = []
        for item in timeline['frames']:
            entries += ["file '"+str(frames_dir/f"frame_{item['index']:04d}.png")+"'",
                        f"duration {item['duration_s']}"]
        entries.append(entries[-2])
        concat.write_text('\n'.join(entries)+'\n')
        run(['ffmpeg', '-y', '-loglevel', 'error', '-threads', '1',
             '-filter_threads', '1', '-filter_complex_threads', '1',
             '-f', 'concat', '-safe', '0', '-i', str(concat),
             '-filter_complex', 'fps=8,scale=1400:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
             '-loop', '0', str(OUT/'framework.gif')],
            stdout=log, stderr=subprocess.STDOUT)
    (frames_dir/'timing.json').write_text(json.dumps(timeline, indent=2)+'\n')
    print(json.dumps({'gif': str(OUT/'framework.gif'),
                      'frames': len(timeline['frames']),
                      'stages': timeline['stage_count'],
                      'duration_s': timeline['duration_s']}), flush=True)


def export():
    MASTER = OUT / 'framework.svg'
    with (WORK / 'export.log').open('w') as log:
        run(['inkscape', str(MASTER), '--export-area-page', '--export-width=2700',
             '--export-background=white', '--export-background-opacity=1',
             '--export-filename=' + str(OUT / 'framework.png')],
            stdout=log, stderr=subprocess.STDOUT)
        run(['inkscape', str(MASTER), '--export-area-page', '--export-type=pdf',
             '--export-filename=' + str(OUT / 'framework.pdf')],
            stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps({'svg': str(MASTER), 'png': str(OUT / 'framework.png'),
                      'pdf': str(OUT / 'framework.pdf')}))


def package():
    """Preflight the real exports and prepare a paper preview/editing assets."""
    from lxml import etree
    master = OUT / 'framework.svg'
    root = etree.parse(str(master)).getroot()
    ids = [e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids) == len(set(ids)), 'Duplicate native SVG object IDs'
    missing = []
    for element in root.iter():
        for key, value in element.attrib.items():
            refs = re.findall(r'url\(#([^\)]+)\)', value)
            if key in ['href', '{' + XLINK + '}href'] and value.startswith('#'):
                refs.append(value[1:])
            missing.extend(r for r in refs if r not in ids)
    assert not missing, missing
    images = root.findall('.//{' + SVG + '}image')
    assert len(images) == 2
    assert all(e.get('{' + XLINK + '}href', '').startswith('data:image/png;base64,')
               for e in images)
    assert root.get('width') == f'{WIDTH}mm' and root.get('height') == f'{HEIGHT}mm'
    provenance = json.loads((WORK / 'provenance.json').read_text())
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() == provenance['original_sha256']
    fonts = subprocess.check_output(['pdffonts', str(OUT / 'framework.pdf')], text=True)
    assert 'NimbusRoman' in fonts and 'Type 3' not in fonts
    for line in fonts.splitlines()[2:]:
        if line.strip():
            assert re.search(r'\byes\s+yes\b', line), line
    pdfinfo = subprocess.check_output(['pdfinfo', str(OUT / 'framework.pdf')], text=True)
    assert 'Author:' not in pdfinfo
    (WORK / 'pdf_fonts.txt').write_text(fonts)
    (WORK / 'pdf_info.txt').write_text(pdfinfo)

    # Use Inkscape's actual text bounds, rather than estimating width by letters.
    actual = subprocess.check_output(['inkscape', str(master), '--query-all'], text=True)
    bounds = {}
    for line in actual.splitlines():
        parts = line.split(',')
        if len(parts) == 5:
            bounds[parts[0]] = [float(v) * 25.4 / 96 for v in parts[1:]]
    text_ids = [e.get('id') for e in root.findall('.//{' + SVG + '}text')]
    off_page = {}
    for name in text_ids:
        if name not in bounds:
            continue
        x, y, w, h = bounds[name]
        if x < -.05 or y < -.05 or x + w > WIDTH + .05 or y + h > HEIGHT + .05:
            off_page[name] = bounds[name]
    assert not off_page, off_page
    # Match the reference input to the headings, including weight and size.
    reference = root.xpath('//*[@id="reference-input"]')[0]
    heading = root.xpath('//*[@id="a-title"]')[0]
    assert reference.get('style') == heading.get('style')
    assert [e.text for e in root.xpath('//*[@id="offline-pd-label" or @id="online-pd-label"]/*')] == [
        'PD', 'Controller', 'PD', 'Controller']
    assert root.xpath('//*[@id="c-title"]/*')[0].text == 'Sampling-Based MPC'
    assert all(e.get('data-latex') == r'\tau' for e in root.xpath(
        '//*[@id="offline-torque-symbol" or @id="hardware-torque-symbol"]'))
    formulation = root.xpath('//*[@id="mpc-formulation-equation"]')[0]
    assert formulation.get('data-latex') == MATH['mpc_formulation']
    assert r'\hat x_k=' not in formulation.get('data-latex')
    reference_frame = root.xpath('//*[@id="reference-frame"]')[0]
    data_frame = root.xpath('//*[@id="a-frame"]')[0]
    assert reference_frame.get('x') == data_frame.get('x')
    hardware_frame = bounds['hardware-frame']
    observation = bounds['policy-observation-symbol']
    assert observation[0] >= hardware_frame[0] + 1.0
    assert observation[0] + observation[2] <= hardware_frame[0] + hardware_frame[2] - 1.0
    # Actual label and equation bounds must fit the intended panel/node.
    checks = {
        'a-title': (1.5, 1.2, 37.5, 5.2),
        'b-title': (42, 1.2, 110.5, 5.2),
        'c-title': (10.5, 34.8, 63, 38.8),
        'hardware-title': (70.8, 34.8, 110.7, 38.8),
        'sampling-label': (10.7, 58.7, 21.3, 62.2),
        'score-label': (55.6, 60.9, 62.9, 64),
        'simulation-label': (7.5, 25.4, 19.7, 28.5),
        'online-predictor-title': (26.25, 56.25, 50.75, 59.3),
        'elite-update-label': (28.5, 70.9, 45, 74.5),
        'reference-input': (.7, 34.5, 4.3, 74.5),
        'vector-lift_symbol': (51.0, 7.4, 65.9, 11.6),
        'vector-state': (42.7, 7.9, 46.3, 11.1),
        'vector-command': (42.7, 14.2, 46.3, 17.2),
        'vector-operator': (51.0, 13.6, 65.9, 17.8),
        'initial-lifted-state-symbol': (67.9, 6.6, 72.5, 9.3),
        'state-recovery-label': (86.3, 15.4, 101.4, 18.1),
        'connected-kcf-prediction': (78.2, 8.4, 108.0, 14.0),
        'correction-title': (44.0, 19.25, 108.9, 21.7),
        'physical-correction-equation': (78.2, 22.4, 108.0, 26.9),
        'relifting-equation': (44.2, 22.4, 67.6, 26.9),
        'mpc-formulation-equation': (10.5, 39.4, 63, 55.3),
        'vector-rollout_start': (27.5, 64.6, 31.1, 68.2),
        'vector-rollout_end': (41.8, 64.3, 49.8, 68.2),
        'vector-sequence': (14.0, 62.7, 18.0, 65.7),
        'online-policy-symbol': (78.0, 62.8, 83.0, 66.2),
        'offline-policy-symbol': (11.0, 5.3, 16.0, 8.7),
        'offline-pd-label': (25.2, 9.1, 36.3, 15.1),
        'online-pd-label': (93.45, 66.85, 104.55, 73.15),
        'offline-action-symbol': (19.3, 9.0, 23.1, 12.3),
        'offline-torque-symbol': (30.8, 16.8, 33.2, 20.0),
        'hardware-action-symbol': (87.5, 66.9, 91.6, 70.3),
        'hardware-torque-symbol': (99.1, 62.5, 101.5, 65.8),
        'measured-state-symbol': (64.0, 43.4, 68.0, 46.6),
        'policy-observation-symbol': (71.2, 64.5, 75.0, 67.6),
    }
    overflow = {}
    for name, (x0, y0, x1, y1) in checks.items():
        if root.xpath(f'//*[@id="{name}"]/ancestor::*[@id="online" or @id="online-signals"]'):
            y0 -= ONLINE_ROW_SHIFT
            y1 -= ONLINE_ROW_SHIFT
        x, y, w, h = bounds[name]
        if x < x0 - .12 or y < y0 - .12 or x + w > x1 + .12 or y + h > y1 + .12:
            overflow[name] = {'bounds': bounds[name], 'frame': [x0, y0, x1, y1]}
    assert not overflow, overflow
    lift_node = root.xpath('//*[@id="lift-node"]')[0]
    operator_node = root.xpath('//*[@id="operator-node"]')[0]
    assert all(lift_node.get(key) == operator_node.get(key)
               for key in ('x', 'width', 'height'))
    assert abs(bounds['vector-state'][0] - bounds['vector-command'][0]) < .05
    correction_group_frame = root.xpath('//*[@id="correction-frame"]')[0]
    correction_node = root.xpath('//*[@id="physical-correction-frame"]')[0]
    relift_node = root.xpath('//*[@id="relifting-frame"]')[0]
    prediction_node = root.xpath('//*[@id="prediction-equation-frame"]')[0]
    left_correction_padding = float(relift_node.get('x')) - float(correction_group_frame.get('x'))
    right_correction_padding = (float(correction_group_frame.get('x')) +
        float(correction_group_frame.get('width')) - float(correction_node.get('x')) -
        float(correction_node.get('width')))
    assert abs(left_correction_padding-right_correction_padding) < 1e-8
    assert all(prediction_node.get(key) == correction_node.get(key) for key in ('x', 'width'))
    # Compute nominal main-glyph font sizes after actual asset scaling. Natural
    # LaTeX subscripts are smaller, but no equation is reduced below 7.5pt.
    equation_fonts = {}
    for e in root.xpath('//*[@data-latex]'):
        transform = e.get('transform', '')
        matrix = re.search(r'matrix\(([-\d.]+)', transform)
        scale = float(matrix[1]) if matrix else float(re.search(r'scale\(([-\d.]+)', transform)[1])
        equation_fonts[e.get('id')] = 9 * scale / (25.4/72)
    assert min(equation_fonts.values()) >= 7.45, equation_fonts
    # The two policy icons use identical source geometry and physical scale.
    policies = [root.xpath('//*[@id="'+name+'"]')[0] for name in
                ['original-offline-policy', 'original-online-policy']]
    assert policies[0].get('data-source-asset') == policies[1].get('data-source-asset')
    scales = []
    for e in policies:
        match = re.search(r'matrix\(([-\d.]+)', e.get('transform'))
        scales.append(float(match[1]) if match else float(re.search(r'scale\(([-\d.]+)', e.get('transform'))[1]))
    assert abs(scales[0]-scales[1]) < 1e-6
    assert hashlib.sha256(Path(provenance['motion_source']).read_bytes()).hexdigest() == provenance['motion_source_sha256']
    (WORK / 'object_bounds.json').write_text(json.dumps(bounds, indent=2) + '\n')

    caption = r'''Overview of the proposed framework, integrating offline
physics-informed KCF learning with sampling-based MPC for real-time
humanoid motion planning. Training rollouts start from recorded states
($\hat{x}_k=x_k$, $\hat{z}_k=z(x_k)$ initially) and use the corresponding command
sequences from $\mathcal{D}$.'''
    (OUT / 'caption.tex').write_text(caption + '\n')
    (OUT / 'include_framework.tex').write_text(r'''% Wider framework at full column width; previous printed height retained.
\begin{figure}[!t]
    \centering
    \includegraphics[width=\linewidth]{figures/framework.pdf}
    \par\nointerlineskip
    \setlength{\abovecaptionskip}{3pt}
    \caption{
''' + caption + r'''
    }
    \label{fig:kcf-framework}
\end{figure}
''')
    preview_dir = WORK / 'paper_preview'
    preview_dir.mkdir(exist_ok=True)
    if not (preview_dir / 'IEEEtran.cls').exists():
        shutil.copyfile(ROOT / 'data/data/paper_mc_tracking_full_v2/stage1/balanced_54/final/IEEEtran.cls',
                        preview_dir / 'IEEEtran.cls')
    preview = r'''\documentclass[conference]{IEEEtran}
\usepackage{times,amsmath,amsfonts,graphicx,capt-of}
\pagestyle{empty}
\begin{document}
\typeout{FRAMEWORK_COLUMN_WIDTH_PT=\the\columnwidth}
\typeout{FRAMEWORK_TEXTHEIGHT_PT=\the\textheight}
\begin{figure}[!t]
\centering
\includegraphics[width=\linewidth]{../../framework.pdf}
\par\nointerlineskip
\setlength{\abovecaptionskip}{3pt}
\caption{''' + caption + r'''}
\end{figure}
\section{Proposed Formulation}
\subsection{Physics-Informed KCF Learning}
The framework learns the response of a humanoid controlled by a fixed
pretrained locomotion policy. A state-inclusive lift and command-dependent
operator provide the prediction
\begin{equation}
\tilde z_{k+1}=\mathcal A_\phi(u_k)z(\hat x_k).
\end{equation}
The physics-informed correction enforces geometric and kinematic consistency,
and the corrected physical state is re-lifted at every prediction step.
\subsection{Real-Time Model Predictive Control}
The transition matrices are constructed in parallel across candidate command
sequences and prediction steps. Corrected propagation within each candidate
is sequential, while candidates are evaluated in parallel.
The iCEM optimizer scores the predicted trajectories, refines the sampling
distribution, and applies the first selected command through the frozen
locomotion policy. State feedback updates the subsequent planning request.
\newpage
\section{Experimental Evaluation}
\subsection{Experimental Setup}
This column illustrates the surrounding paper layout. The framework uses the
full column width and retains its previous printed artwork height.
\end{document}
'''
    (preview_dir / 'preview.tex').write_text(preview)
    with (preview_dir / 'build.log').open('w') as log:
        for _ in range(2):
            run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', 'preview.tex'],
                cwd=preview_dir, stdout=log, stderr=subprocess.STDOUT)
        run(['pdftoppm', '-f', '1', '-singlefile', '-r', '150', '-png',
             str(preview_dir / 'preview.pdf'), str(OUT / 'paper_preview')],
            stdout=log, stderr=subprocess.STDOUT)
    logtext = (preview_dir / 'preview.log').read_text()
    assert not re.search(r'Overfull \\[hv]box', logtext), 'Paper preview overflow'
    shutil.copyfile(preview_dir / 'preview.pdf', OUT / 'paper_preview.pdf')

    render_animation()
    manuscript = MANUSCRIPT
    paper_text = manuscript.read_text()
    flow_review = [
        ('collection-command-to-policy', 'Problem Framework; Data Collection and Model Training',
         ['eq:closed_loop_dynamics'], 'Commands and current policy observations drive the fixed locomotion policy.'),
        ('data-to-training', 'Learning Objective', ['eq:learning_objective'],
         'State-command trajectories supervise the lift and operator; the policy is not trained.'),
        ('lift-node', 'KCF Parameterization', ['eq:state_inclusive_lift'],
         'The initial lift takes the recorded starting state x_k, with hat x_k=x_k at initialization; subsequent corrected states return through the separate re-lifting loop.'),
        ('initial-lifted-state-symbol', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'The initial lift output is hat z_k=z(x_k). Later inputs to the same multiplication come from the corrected-state re-lifting loop.'),
        ('operator-node', 'KCF Parameterization', ['eq:kcf_raw_prediction'],
         'The input-dependent matrix uses the command only, independently of predicted states.'),
        ('connected-kcf-prediction', 'KCF Parameterization', ['eq:kcf_raw_prediction'],
         'The displayed raw transition is fed by the lifted state and command-dependent matrix.'),
        ('physical-readout-to-correction', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'Recover physical coordinates by selecting state entries and inverse normalization before Phi.'),
        ('state-recovery-label', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'Recover state names the readout from raw lifted coordinates; the raw state then enters Phi on the right.'),
        ('physical-correction-equation', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'Phi explicitly depends on the previous corrected state and raw predicted physical state.'),
        ('relifting-equation', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'Corrected physical output is re-lifted before the next matrix step.'),
        ('correction-recurrent-loop', 'Physics-Informed KCF Prediction', ['eq:corrected_kcf_rollout'],
         'Re-lifted output returns after the initial lift, avoiding a duplicate lift.'),
        ('online-predictor-frame', 'Fast Multi-Step Prediction with KCF', ['eq:parallel_operators'],
         'Matrices and candidates are parallel; state propagation uses sequential correction and re-lifting.'),
        ('mpc-formulation-equation', 'Real-Time Model Predictive Control', ['eq:kcf_mpc'],
         'The revised objective is optimized over commands, subject to command bounds and configured rate limits. State initialization is specified in the manuscript.'),
        ('reference-to-formulation', 'Real-Time Model Predictive Control', ['eq:kcf_mpc'],
         'The reference determines tracking cost; it is not an input to the learned dynamics network.'),
        ('elite-update-loop', 'Real-Time Model Predictive Control', ['eq:kcf_mpc'],
         'Sample, predict, score and update the elite distribution approximate the displayed minimization.'),
        ('selected-command', 'Real-Time Model Predictive Control', ['eq:kcf_mpc'],
         'The first command of a selected plan reaches the same frozen policy.'),
        ('offline-policy-action', 'Problem Framework; Data Collection and Model Training',
         ['eq:closed_loop_dynamics'], 'The fixed policy action is converted to joint-position targets for the simulation PD controller.'),
        ('offline-pd-to-simulation', 'Problem Framework; Data Collection and Model Training',
         ['eq:closed_loop_dynamics'], 'The simulation PD controller generates joint torques; its effect is included in training transitions.'),
        ('simulation-pd-feedback', 'Problem Framework',
         ['eq:closed_loop_dynamics'], 'Measured simulated joint states provide PD feedback.'),
        ('policy-to-pd', 'Problem Framework; Implementation and Evaluation Metrics',
         ['eq:closed_loop_dynamics'], 'The policy action is converted to joint-position targets for hardware PD control.'),
        ('pd-to-hardware', 'Problem Framework; Implementation and Evaluation Metrics',
         ['eq:closed_loop_dynamics'], 'The hardware PD controller applies joint torques to the humanoid.'),
        ('hardware-pd-feedback', 'Problem Framework',
         ['eq:closed_loop_dynamics'], 'Measured hardware joint states close the PD feedback loop.'),
        ('hardware-state-feedback', 'Real-Time Model Predictive Control', ['eq:kcf_mpc'],
         'Measured state initializes prediction through committed commands to the scheduled application time.'),
        ('observation-branch', 'Problem Framework', ['eq:closed_loop_dynamics'],
         'Current observations, not the application-time prediction, enter the low-level policy.'),
    ]
    audit_entries = []
    for object_id, section, equations, meaning in flow_review:
        assert object_id in ids, object_id
        assert all('\\label{'+name+'}' in paper_text for name in equations), equations
        audit_entries.append(dict(object_id=object_id, paper_section=section,
                                  equations=equations, meaning=meaning))
    (OUT / 'flow_review.json').write_text(json.dumps({
        'scope': 'Figure-to-manuscript traceability and reviewer clarity audit',
        'manuscript': str(manuscript),
        'entries': audit_entries,
        'semantics': {'hard_constraints': 'command bounds and configured componentwise command-rate bounds',
                      'soft_costs': 'tracking, command magnitude/change, and configured obstacle proximity',
                      'policy': 'fixed; identical native artwork and scale in Data Collection and Robotic System',
                      'formulation': 'problem statement above its numerical evaluation loop, not a pre-solved stage'},
        'excluded_details': 'architecture widths, training counts, JAX/GPU, scheduling prose, expanded projection solve',
        'review_status': 'Awaiting user review of the composed figure'}, indent=2) + '\n')
    report = {
        'status': 'Review draft awaiting user feedback; not an approved final figure',
        'dimensions_mm': [WIDTH, HEIGHT],
        'composition': 'Compact one-column learning above planning and hardware',
        'native_editor': 'Inkscape 1.4.4 via isolated inkscape_mcp execute_inkex',
        'original_unchanged': True,
        'unique_object_ids': True, 'all_fragment_references_resolve': True,
        'self_contained_raster_images': len(images),
        'rasterized_equations': False,
        'editable_text_labels': len(text_ids),
        'policy_artwork_identical': True,
        'pd_controllers_explicit': ['Data Collection', 'Robotic System'],
        'pd_labels': 'Two lines, PD / Controller, smaller shared serif type',
        'torque_notation': MATH['torque'],
        'mpc_title': 'Sampling-Based MPC',
        'hardware_observation_label_clear_of_border': True,
        'reference_left_aligned_with_collection': True,
        'hardware_panel_width_mm': 41.5,
        'reference_font_matches_headings': True,
        'manuscript': str(MANUSCRIPT),
        'notation': 'k/k+1 in learning and correction; i within the MPC horizon; fixed theta, learned xi/phi; unindexed tau',
        'reference_height_matches_mpc': reference_frame.get('height') == root.xpath('//*[@id="c-frame"]')[0].get('height'),
        'subfigure_learning_recurrence': 'Raw prediction -> inverse-normalized state -> physics-informed correction -> re-lift -> next matrix step; repeated across the horizon',
        'learning_input_labels_aligned': True,
        'lift_and_operator_nodes_same_size': True,
        'correction_direction': 'Down from prediction into Phi on the right, then left to re-lifting; the return wire bypasses the initial lift',
        'correction_boundary': 'Dashed green group enclosing separately boxed correction and re-lifting equations',
        'correction_group_side_padding_mm': [left_correction_padding, right_correction_padding],
        'prediction_and_correction_nodes_aligned': True,
        'flow_elements_traced_to_paper': len(audit_entries),
        'minimum_equation_font_pt': min(equation_fonts.values()),
        'equation_font_sizes_pt': equation_fonts,
        'column_width_mm': float(re.search(r'FRAMEWORK_COLUMN_WIDTH_PT=([\d.]+)', logtext)[1])*25.4/72.27,
        'artwork_height_at_column_width_mm': HEIGHT/WIDTH*float(re.search(r'FRAMEWORK_COLUMN_WIDTH_PT=([\d.]+)', logtext)[1])*25.4/72.27,
        'paper_width_fraction': PAPER_WIDTH_FRACTION,
        'printed_artwork_width_mm': PAPER_WIDTH_FRACTION*float(re.search(r'FRAMEWORK_COLUMN_WIDTH_PT=([\d.]+)', logtext)[1])*25.4/72.27,
        'printed_artwork_height_mm': PAPER_WIDTH_FRACTION*HEIGHT/WIDTH*float(re.search(r'FRAMEWORK_COLUMN_WIDTH_PT=([\d.]+)', logtext)[1])*25.4/72.27,
        'minimum_printed_equation_font_pt': min(equation_fonts.values())*PAPER_WIDTH_FRACTION/WIDTH*float(re.search(r'FRAMEWORK_COLUMN_WIDTH_PT=([\d.]+)', logtext)[1])*25.4/72.27,
        'math_enlargement_factors': MATH_ENLARGEMENT,
        'real_text_bounds_fit': True,
        'embedded_pdf_fonts': True, 'paper_preview_overflow': False,
        'math_review': 'Reviewed parallel command-only matrices and sequential corrected/re-lifted state chain',
        'visual_review': 'Rounded muted stages; actual text bounds and signal-label separation checked',
        'source_original_sha256': provenance['original_sha256'],
        'exports': {name: {'bytes': (OUT / name).stat().st_size,
                    'sha256': hashlib.sha256((OUT / name).read_bytes()).hexdigest()}
                    for name in ['framework.svg', 'framework.pdf', 'framework.png',
                                 'framework.gif', 'paper_preview.pdf']},
    }
    primary_equations = ['connected-kcf-prediction', 'physical-correction-equation',
                         'relifting-equation', 'mpc-formulation-equation']
    paper_scale = report['printed_artwork_width_mm'] / WIDTH
    report['primary_equation_printed_font_pt'] = {
        name: equation_fonts[name] * paper_scale for name in primary_equations}
    assert min(report['primary_equation_printed_font_pt'].values()) >= 7.5
    before_pd = WORK / 'before_pd_controller' / 'verification.json'
    if before_pd.exists():
        previous = json.loads(before_pd.read_text())
        report['previous_printed_artwork_height_mm'] = previous['printed_artwork_height_mm']
        report['printed_height_change_mm'] = (
            report['printed_artwork_height_mm'] - previous['printed_artwork_height_mm'])
        assert abs(report['printed_height_change_mm']) < .01
    (OUT / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'README.txt').write_text('''INKSCAPE FRAMEWORK — REVIEW VERSION

framework.svg     Editable, self-contained Inkscape master.
framework.pdf     Vector export for the paper, with embedded Times-compatible fonts.
framework.png     2700-pixel-wide preview.
framework.gif     Arrow-tracing framework animation, not measured timing.
paper_preview.pdf Official IEEEtran layout check at full column width, with the previous printed height.
paper_preview.png Render of that layout check.
include_framework.tex / caption.tex  Ready-to-copy LaTeX.
flow_review.json  Each framework connection mapped to manuscript sections/equations.
frames/           1800-pixel PNG keyframes and timing.json for video editing.
assets/           LaTeX source, vector equations, original network geometry and images.

STATUS: Review draft awaiting the user's feedback. Do not describe it as approved.

The learning-above-planning composition and rounded color scheme are retained.
The original policy network is repeated identically in collection and execution;
learned functions feed the prediction equation and explicit correction/re-lift. The supplied Downloads/hero(1).svg and
the previous hero_refined.svg are unchanged. Master dimensions are 112×72mm.
The LaTeX include and paper preview use the full column width, approximately
88.6×56.9mm. Printed height and existing box/policy-icon sizes match the
previous 84×72mm artwork included at 0.75\\linewidth. The wider canvas provides
room for explicit PD Controller blocks in collection and hardware execution.
Reference Trajectory now matches the MPC panel height and uses the same
enlarged Nimbus Roman bold font and size as the panel headings. Sub-labels,
PD labels and signal symbols are enlarged too. The MPC endpoint and its h_p
subscript have breathing room on the right. The MuJoCo image is slightly
smaller, with a clear vertical gap below the unchanged policy artwork.
Canvas dimensions and the four main panel extents are preserved.

The learning panel now uses k/k+1 throughout, matching the supplied manuscript.
The initial state inlet is x_k and the lift is labeled z(x_k), matching the
recorded state supplied by the training data. The outgoing wire is labeled
hat z_k, and the caption specifies hat x_k=x_k and hat z_k=z(x_k) initially.
Predicted and corrected quantities retain
their hats, and subsequent corrected states use the separate re-lifting loop.
The lift matches the command-dependent A_phi node in size;
the two inlets share a column, and all horizontal input arrows are longer.
The inputs and network nodes are raised to make more room for the correction.
The raw-prediction node is 6.4mm high, with its equation font unchanged. Its
width and horizontal alignment match the correction node below. The dashed
group has equal 0.8mm side padding around the two enclosed boxes.
Recover state labels the transition from raw lifted output to physical
coordinates. Prediction flows down into Phi on the right, then left into
re-lifting. Separate rounded boxes enclose the two equations, and a dashed
green boundary groups these two operations. The return
wire bypasses the initial lift and closes the recurrent loop. The lower MPC
bank retains A_phi(u_i), where i ranges within the planning horizon.
The KCF rollouts and Physics-Informed Correction headings use smaller type
to leave more room inside their respective boxes.

Layers: Background; Offline data and model learning; Online MPC and hardware
execution; Transfer and feedback signals. Each panel, arrow, label, image and
network is a native editable Inkscape object or group. Plain text uses Nimbus
Roman (Times-compatible). Equations are true LaTeX vector groups matching the
current manuscript's times+amsmath fonts; source is assets/equations.tex/json.

Color: KCF blue #1F77B4, charcoal #24282C, warm cream data collection,
lavender learning/matrices/cost, teal lifting, green correction, pale blue MPC,
and warm neutral hardware. Boundaries are rounded, thick and consistent.
All images are original human-free assets, with no synthesized pixels.
The original MuJoCo image appears in Data Collection with its label beneath it.
Both fixed-policy execution paths pass through an explicit PD Controller.
Policy outputs a_k are scaled and added to nominal joint positions to obtain
joint targets; the PD blocks include this target mapping, and their outputs
tau are torques. Grey feedback wires include joint-state feedback to PD.
Both PD labels use two smaller lines. Sampling-Based MPC uses the revised
three-line formulation with command and rate bounds. Reference Trajectory is
left-aligned with Data Collection, and the Robotic System panel is 41.5mm wide.
The o_k label is fully inside its panel, with clear space from the border.
The running image is the existing real six-pose motion composite, clipped to
its last two poses and approximate ground reference. Source pixels and source
files are unchanged. The MPC matrix bank and sequential chain illustrate
computation, not measured
predictions. Candidate rollouts are evaluated in parallel on the GPU.

Flow review: every diagram element is mapped to a manuscript section and
equation. The MPC formulation defines the problem above its numerical solution
loop; it is not an upstream stage that has already solved the optimization.
The reference enters the objective, and the learned model enters KCF rollouts.
Input/rate bounds are hard constraints; obstacle proximity is a soft cost.

Method: matrix construction and candidate evaluation are parallel; corrected
propagation within each candidate is sequential. The model feedback loop returns the
corrected lifted output to the next multiplication, avoiding a duplicate lift. Policy actions are mapped
to joint-position targets in each PD Controller block; actuator details remain in the manuscript. The
policy remains frozen. No direct policy-to-torque interface is claimed.

Native drawing recipe: paper/figures/framework/compose_paper_framework.py.
Edits were applied through a separate persistent Inkscape session with
paper/figures/framework/inkscape_bridge.py, using this review directory via
INKSCAPE_FRAMEWORK_OUTPUT and INKSCAPE_FRAMEWORK_FILENAME=framework.svg.
The user's other open Inkscape documents are not targeted by this session.
Internal previous drafts and PDF/font checks are under _working/.
The GIF follows data collection, dataset transfer, offline prediction and
correction/re-lifting, the reference, then MPC with both model and reference
inputs, sample/rollout/score and
elite updates, policy actions, PD torques, and state feedback in that order.
Moving blue arrow traces guide the sequence while future panels remain faint.
The GIF ends on the complete framework and loops; it does not show measured
execution speeds or a simulation of the robot.

Visual references inspected (structure only, no graphic assets copied):
- Layered Safety, Fig. 1:
  https://arxiv.org/pdf/2603.00338
- Safe Navigation of Bipedal Robots via Koopman Operator-Based MPC, Fig. 3:
  https://arxiv.org/pdf/2409.14736v2
- Geometry-Aware Predictive Safety Filters on Humanoids, Fig. 1:
  https://arxiv.org/pdf/2508.11129
- Gait-Net-augmented Implicit Kino-dynamic MPC, RSS 2025, Fig. 2:
  https://www.roboticsproceedings.org/rss21/p069.pdf
- Denoising World Model Learning, RSS 2024, Fig. 3:
  https://roboticsproceedings.org/rss20/p058.pdf
- HUGWBC, RSS 2025, Fig. 2:
  https://www.roboticsproceedings.org/rss21/p067.pdf
''')
    import zipfile
    with zipfile.ZipFile(OUT / 'framework_review_bundle.zip', 'w',
                         compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.rglob('*')):
            if path.is_file() and '_working' not in path.parts and path.suffix != '.zip':
                archive.write(path, path.relative_to(OUT))
    print(json.dumps({'output': str(OUT), 'status': report['status'],
        'verification': 'Original preserved; references/IDs/fonts/text bounds/paper layout checked',
        'exports': list(report['exports'])}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'export', 'package'])
    parser.add_argument('--equations-only', action='store_true',
                        help='Refresh LaTeX assets while retaining cached original artwork.')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(equations_only=args.equations_only)
    else:
        {'export': export, 'package': package}[args.action]()
