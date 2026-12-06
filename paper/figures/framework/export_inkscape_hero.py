#!/usr/bin/env python3
"""Export and verify the original-layout Inkscape master, without changing it."""
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
import zipfile

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'data/data/paper_framework/inkscape'
WORK=OUT/'_working'
MASTER=OUT/'hero_refined.svg'
SVG='{http://www.w3.org/2000/svg}'
INK='{http://www.inkscape.org/namespaces/inkscape}'
XLINK='{http://www.w3.org/1999/xlink}'
ENV=dict(os.environ,OMP_NUM_THREADS='1',INKSCAPE_PROFILE_DIR=str(WORK/'export_profile'))


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(args,log):
    subprocess.run(args,env=ENV,stdout=log,stderr=subprocess.STDOUT,check=True)


def main():
    original=Path('/home/subuntu/Downloads/hero(1).svg')
    before=sha(original)
    tree=ET.parse(MASTER);root=tree.getroot()
    idmap={e.get('id'):e for e in root.iter() if e.get('id')}
    old=ET.parse(original).getroot()
    oldmap={e.get('id'):e for e in old.iter() if e.get('id')}
    # Meaningful checks: preserve the user's actual network geometry, ensure
    # all references resolve, and retain editable text and native vector maths.
    geometry=('d','transform','x','y','width','height','cx','cy','r','rx','ry')
    retained=[]
    for id in ['g278','g299','g299-6','g135']:
        for e in oldmap[id].iter():
            name=e.get('id')
            if not name:continue
            assert name in idmap, name
            for key in geometry:assert e.get(key)==idmap[name].get(key),(name,key)
        retained.append(id)
    ids=[e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids)==len(set(ids)),'Duplicate object identifiers'
    missing=[]
    for e in root.iter():
        for key,value in e.attrib.items():
            refs=re.findall(r'url\(#([^\)]+)\)',value)
            if key in [XLINK+'href','href'] and value.startswith('#'):refs.append(value[1:])
            missing.extend(ref for ref in refs if ref not in idmap)
    assert not missing,missing
    images=[e for e in root.iter() if e.tag==SVG+'image']
    assert len(images)==2
    assert all(e.get(XLINK+'href','').startswith('data:image/png;base64,') for e in images)
    assert not any('REFERENCE'==e.get(INK+'label') or 'v1'==e.get(INK+'label') for e in root.iter())
    assert 'image62' not in idmap,'Old rasterized MPC equation remains'
    assert len([e for e in root.iter() if e.tag==SVG+'text'])>=15
    for id in ['collection-panel','learning-panel','planning-panel','hardware-panel','task-inputs']:
        assert id in idmap
    with (WORK/'final_export.log').open('w') as log:
        run(['inkscape',str(MASTER),'--export-area-page','--export-width=2600',
             '--export-background=white','--export-background-opacity=1',
             f'--export-filename={OUT/"hero_refined.png"}'],log)
    fonts=subprocess.check_output(['pdffonts',str(OUT/'hero_refined.pdf')],text=True)
    assert 'NimbusRoman' in fonts and 'Type 3' not in fonts
    for line in fonts.splitlines()[2:]:
        if line.strip():assert re.search(r'\byes\s+yes\b',line),line
    pdfinfo=subprocess.check_output(['pdfinfo',str(OUT/'hero_refined.pdf')],text=True)
    assert 'Author:' not in pdfinfo
    (WORK/'pdf_fonts.txt').write_text(fonts)
    (WORK/'pdf_info.txt').write_text(pdfinfo)
    shutil.copyfile(WORK/'equations/equations.tex',OUT/'assets/equations.tex')

    # Stage builds are illustration-only editing assets, not timed experiments.
    stages=[
        ('Complete framework',None),
        ('Collect closed-loop transitions',{'collection-panel'}),
        ('Learn the physics-informed KCF predictor',{'collection-panel','learning-panel'}),
        ('Optimize command sequences',{'collection-panel','learning-panel','planning-panel','task-inputs'}),
        ('Execute with the same frozen policy',{'collection-panel','learning-panel','planning-panel','task-inputs','hardware-panel'}),
        ('Complete closed loop',None),
    ]
    frames=OUT/'frames';frames.mkdir(exist_ok=True)
    major={'collection-panel','learning-panel','planning-panel','task-inputs','hardware-panel'}
    transient=WORK/'animation_frame.svg'
    with (WORK/'animation_export.log').open('w') as log:
        for i,(name,visible) in enumerate(stages):
            frame=copy.deepcopy(root)
            if visible is not None:
                for e in frame.iter():
                    if e.get('id') in major-visible:e.set('opacity','.16')
                    if e.get('id') in {'measured-state-return','measured-state-to-mpc','measured-state-title'}:
                        e.set('opacity','.16')
            ET.ElementTree(frame).write(transient,encoding='utf-8',xml_declaration=True)
            run(['inkscape',str(transient),'--export-area-page','--export-width=1600',
                 '--export-background=white','--export-background-opacity=1',
                 f'--export-filename={frames/f"frame_{i:04d}.png"}'],log)
        run(['ffmpeg','-y','-loglevel','error','-threads','1','-filter_threads','1',
            '-filter_complex_threads','1','-framerate','1','-i',str(frames/'frame_%04d.png'),
            '-filter_complex','scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
            '-loop','0',str(OUT/'hero_refined.gif')],log)
    transient.unlink()
    (frames/'timing.json').write_text(json.dumps({'fps':1,'description':
        'Illustrative framework build, not experimental, training, or execution timing.',
        'frames':[{'index':i,'description':s[0]} for i,s in enumerate(stages)]},indent=2)+'\n')
    caption=r'''Physics-informed KCF planning framework.
(A) A frozen locomotion policy generates state--command transitions in simulation.
(B) A learned lift and command-conditioned operator predict the policy's response;
$\Phi$ incorporates geometric and position--velocity consistency, followed by re-lifting.
(C) iCEM optimizes command sequences for tracking and obstacle avoidance and applies
the first command through the same frozen policy and PD controller.
Measured augmented state closes the loop.
$\bar{x}$ denotes normalized state, and $\mathcal C$ includes inverse normalization.'''
    (OUT/'caption.tex').write_text(caption+'\n')
    (OUT/'include_framework.tex').write_text(r'''% graphicx is required; the PDF contains embedded Times-compatible fonts.
\begin{figure*}[!t]
    \centering
    \includegraphics[width=\textwidth]{figures/framework/hero_refined.pdf}
    \setlength{\abovecaptionskip}{2pt}
    \caption{
'''+caption+r'''
    }
    \label{fig:kcf-framework}
\end{figure*}
''')
    (OUT/'README.txt').write_text('''REFINED ORIGINAL INKSCAPE FRAMEWORK

hero_refined.svg  Editable Inkscape master, derived from Downloads/hero(1).svg.
hero_refined.pdf  Use this vector export in LaTeX.
hero_refined.png  White-background preview, 2600 pixels wide.
hero_refined.gif  Six-stage illustrative build for presentation editing.
frames/          Corresponding 1600-pixel PNG sequence, 1 fps.
include_framework.tex and caption.tex  Optional paper inclusion and caption.

The original A/B-above-C/hardware arrangement, the four original neural-network
drawings, the lifted-state bars, and the original simulator illustration are retained.
The supplied original SVG was not modified. Hidden historical layers and off-page
draft notes are absent from this refined copy.

Edit in Inkscape: expand CURRENT — refined in the Objects panel. Components are
grouped as collection-panel, learning-panel, planning-panel, hardware-panel and
task-inputs. Plain labels remain editable text in Nimbus Roman (Times-compatible).
Equations are native vector groups; their editable LaTeX is in assets/equations.tex
and assets/equations.json. No equation in this figure is a raster screenshot.

The selected command is a body velocity command. The policy generates joint targets;
PD generates torques. State feedback is supplied separately to policy and predictor.
The matrix-product-only rollout was replaced by the deployed corrected-state recurrence.
Phi means unit heading/gravity geometry and trapezoidal position–velocity consistency;
it is not a contact or collision feasibility guarantee. C includes physical-state
readout and inverse normalization. Fixed normalization is included inside H.

The hardware photo is an unretouched, human-free crop from the reviewed star recording.
The original simulator image is cropped to its visible bounds using Inkscape; no
hidden desktop pixels are embedded. The simulator picture is illustrative, not a
new measurement. Network diagrams and matrix cells are schematic, not weight values.

EDITING BRIDGE
Upstream: https://github.com/aravindev/inkscape_mcp (package 2.0.0).
An isolated Python 3.12 environment is under paper/figures/framework/.inkscape-mcp-venv.
The helper paper/figures/framework/inkscape_bridge.py calls the upstream MCP tools
through FastMCP against a private persistent Inkscape session. This separate session
does not operate on the user's other open documents. Its native operations include
selection, alignment, styles, XML/inkex edits, undo/redo, previews, and file export.
The incompatible optional Python GUI binding was omitted from the server environment;
live extensions execute inside the installed Inkscape using its own Python runtime.
Profile and extension files are isolated under _working/profile. No Codex settings,
controller settings, simulator code, trained weights, or simulation environments changed.

Artwork passes are in paper/figures/framework/{refine_hero,polish_hero,finish_hero}.py.
They are applied sequentially to a fresh original copy with the live execute_inkex tool.
Further edits should target the CURRENT — refined layer of this working SVG, without
reapplying the construction passes or opening duplicate documents.

The SVG is the master for continued refinement; the earlier TikZ framework is separate.
Use export_inkscape_hero.py after saving any further edits and regenerating the PDF.
''')
    assert sha(original)==before
    previous=json.loads((ROOT/'data/data/paper_framework/draft/metadata/provenance.json').read_text())
    assert before==previous['original_draft_sha256'][str(original)]
    report={'original_source':str(original),'original_sha256':before,'original_unchanged':True,
        'source_layout_preserved':True,'original_network_geometry_verified':retained,
        'self_contained_images':len(images),'editable_text_labels':sum(e.tag==SVG+'text' for e in root.iter()),
        'unique_ids':True,'all_fragment_references_resolve':True,
        'font':'Nimbus Roman; embedded Times-compatible fonts in PDF',
        'native_dimensions_mm':[180,164.42379174592386],
        'native_group_edits':'inkscape_mcp 2.0.0 live execute_inkex + native alignment and save',
        'rasterized_equations':False,'animation_interpretation':'Illustrative build only, 1 fps',
        'source_code_evidence':['deploy_robot/kcf_mpc/models/projected.py',
            'deploy_robot/kcf_mpc/models/kinematics.py','sim/single/simulation.py'],
        'exports':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in
            [MASTER,OUT/'hero_refined.pdf',OUT/'hero_refined.png',OUT/'hero_refined.gif']}}
    (OUT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    with zipfile.ZipFile(OUT/'hero_refined_bundle.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and '_working' not in p.parts and p.suffix!='.zip':z.write(p,p.relative_to(OUT))
    print(json.dumps({'output':str(OUT),'verified_original_layout':True,
        'original_unchanged':True,'exports':list(report['exports'])},indent=2))


if __name__=='__main__':main()
