"""Refine the user's CURRENT layer in place through Inkscape's inkex extension.

This is executed by inkscape_live.execute_inkex, against the open copy. Stable
original neural-network and lifted-state groups are retained and restyled.
"""
from pathlib import Path
import base64
import copy
import re

ROOT = Path('/home/subuntu/Documents/robot_sim')
OUT = ROOT / 'data/data/paper_framework/inkscape'
SVG = 'http://www.w3.org/2000/svg'
INK = 'http://www.inkscape.org/namespaces/inkscape'
XLINK = 'http://www.w3.org/1999/xlink'
INK_COLOR = '#262626'
BLUE = '#1F77B4'
MUTED = '#646464'


def refine(svg, etree):
    layer = next(e for e in svg.iter() if e.get('{'+INK+'}label')=='CURRENT')
    layer.set('{'+INK+'}label', 'CURRENT — refined')
    index = {e.get('id'):e for e in svg.iter() if e.get('id')}
    original_kept = ['g278','g299','g299-6','g135','g30','g57','g49-4','image1-5']

    def get(id): return index[id]
    def remove(id):
        e=index.get(id)
        if e is not None and e.getparent() is not None: e.getparent().remove(e)
    def style(e, **values):
        d=dict(p.split(':',1) for p in e.get('style','').split(';') if ':' in p)
        d.update({k.replace('_','-'):str(v) for k,v in values.items()})
        e.set('style',';'.join(k+':'+v for k,v in d.items()))
    def element(tag, id, parent=None, **values):
        e=etree.SubElement(parent if parent is not None else layer,'{'+SVG+'}'+tag)
        e.set('id',id)
        index[id]=e
        for k,v in values.items():e.set(k.replace('_','-'),str(v))
        return e
    def text(id, content, x,y,size=16,bold=False,anchor='middle',fill=INK_COLOR,parent=None):
        e=element('text',id,parent,x=x,y=y)
        e.set('style',f"font-family:'Nimbus Roman';font-size:{size}px;font-weight:{'bold' if bold else 'normal'};text-anchor:{anchor};fill:{fill};stroke:none")
        for n,line in enumerate(content.split('\n')):
            t=etree.SubElement(e,'{'+SVG+'}tspan',x=str(x),y=str(y+n*size*1.12));t.text=line
        return e
    def line(id, d, color=INK_COLOR, width=1.45, arrow=True, parent=None):
        return element('path',id,parent,d=d,fill='none',stroke=color,stroke_width=width,
            stroke_linejoin='round',stroke_linecap='round',
            **({'marker-end':'url(#paper-arrow)'} if arrow else {}))
    def rect(id,x,y,w,h,fill='white',stroke='#AEB7BF',sw=1.25,r=8,parent=None):
        return element('rect',id,parent,x=x,y=y,width=w,height=h,rx=r,ry=r,fill=fill,stroke=stroke,stroke_width=sw)
    def math(name,x,y,w,h,id=None,parent=None):
        src=etree.parse(str(OUT/'assets'/f'{name}.svg')).getroot()
        box=[float(v) for v in src.get('viewBox').split()]
        scale=min(w/box[2],h/box[3])
        e=element('g',id or 'math-'+name,parent)
        e.set('{'+INK+'}label', 'Equation: '+name)
        e.set('data-equation-source',str(OUT/'assets/equations.json'))
        e.set('transform',f'translate({x+(w-scale*box[2])/2},{y+(h-scale*box[3])/2}) scale({scale}) translate({-box[0]},{-box[1]})')
        prefix=(id or 'math-'+name)+'-'
        names={n.get('id'):prefix+n.get('id') for n in src.iter() if n.get('id')}
        for child in src:
            if not isinstance(child.tag,str):continue
            child=copy.deepcopy(child)
            for n in child.iter():
                for key,val in list(n.attrib.items()):
                    if key=='id':n.set(key,names[val])
                    else:
                        for old,new in names.items():
                            val=val.replace('url(#'+old+')','url(#'+new+')')
                            if val=='#'+old:val='#'+new
                        n.set(key,val)
            e.append(child)
        return e

    # Remove only hidden historical layers and off-page draft material from the
    # working copy. The supplied original remains intact in Downloads.
    for e in list(svg):
        if e.get('{'+INK+'}groupmode')=='layer' and e is not layer:svg.remove(e)
        elif e.tag.endswith('}metadata'):svg.remove(e)
    for id in ['g226-3','g29-4','g242','path242-3','text4','g19-11','image1-261','image1-0',
               'text25','rect33','text25-6','text25-6-6','text73']:
        remove(id)
    for e in layer.iter():
        if not isinstance(e.tag,str):continue
        st=e.get('style','')
        if 'stroke-width:0' in st and e.tag.endswith('}g'):continue
        st=st.replace('#000000',INK_COLOR).replace('#ff0069',BLUE)
        st=st.replace('#00009d',BLUE).replace('#a7a7dd','#98BEDB')
        st=st.replace('#5aa7dd','#4D98C9').replace('#a7a7a7','#D9DEE3')
        st=st.replace('#a7d6dd','#E1EEF8').replace('#d0afd6','#DDEAF5')
        st=st.replace('#ecaf50','#EFECE5')
        e.set('style',st)
        if e.tag.endswith('}text') or e.tag.endswith('}tspan'):
            style(e,font_family="'Nimbus Roman'",stroke='none',fill=INK_COLOR)
    # Restrain border weights and corner radii while keeping the original boxes.
    for id in ['rect16-1-1','rect122']:
        e=get(id);style(e,fill='#F2F6FA',stroke='#718396',stroke_width=1.6,stroke_dasharray='none')
        e.set('rx','12');e.set('ry','12')
    for id in ['rect16-1','rect115']:
        e=get(id);style(e,fill='white',stroke='#AAB5C0',stroke_width=1.15,stroke_dasharray='5,4')
        e.set('rx','9');e.set('ry','9')
    for id in ['rect29-0','rect62','rect141']:
        e=get(id);style(e,fill='white',stroke=BLUE,stroke_width=1.4,stroke_dasharray='none')
        e.set('rx','8');e.set('ry','8')
    e=get('rect151');style(e,fill='white',stroke='#AAB5C0',stroke_width=1.3)
    e.set('rx','9');e.set('ry','9')
    for id in ['g278','g299','g299-6','g135']:
        for e in get(id).iter():
            if e.tag.endswith('}path'):style(e,stroke_width=1.15)
            elif e.tag.endswith('}circle'):style(e,stroke_width=1.35)
            elif e.tag.endswith('}rect') and 'display:none' not in e.get('style',''):
                style(e,fill=('#EFECE5' if id in ['g299-6','g135'] else '#E1EEF8'),stroke_width=1.8)
    # Replace the arrows' heavy original markers with a single consistent symbol.
    defs=next(e for e in svg if e.tag.endswith('}defs'))
    marker=etree.SubElement(defs,'{'+SVG+'}marker',id='paper-arrow',orient='auto',
        markerUnits='userSpaceOnUse',markerWidth='6',markerHeight='6',refX='5.4',refY='0',viewBox='0 -3 6 6')
    etree.SubElement(marker,'{'+SVG+'}path',d='M 0,-2.6 L 5.5,0 L 0,2.6 Z',fill=INK_COLOR)
    for e in layer.iter():
        if 'marker-end' in e.get('style',''):
            style(e,stroke_width=1.45,marker_end='url(#paper-arrow)')

    # Times-style editable labels, centered within their original panels.
    replacements=[
        ('text154','Physics-informed Koopman Control Family',408,29,20,True),
        ('text5-3','A. Data collection',179,63,18,True),
        ('text116','B. Offline training',544,63,18,True),
        ('text63-5-0','Frozen locomotion\npolicy',180,101,16.5,False),
        ('text63-5','Embedding\nnetworks',415,99,16.5,False),
        ('text108-1-7','Simulation',180,341,16,False),
        ('text53-3','C. Sampling-based MPC',281,432,18,True),
        ('text121','Hardware execution',650,400,18,True),
        ('text124','iCEM\noptimizer',183,630,17,True),
    ]
    for id,content,x,y,size,bold in replacements:
        remove(id);text(id,content,x,y,size,bold)
    remove('text115');remove('g48-0')
    text('dataset-label','Transitions',315,210,14,False)
    get('dataset-label').set('transform','rotate(-90,315,210)')
    remove('text153');text('text153','Reference & obstacles',51,523,15.5,False)
    get('text153').set('transform','rotate(-90,51,523)')
    text('offline-label','OFFLINE',67,29,11.5,True,anchor='start',fill=MUTED)

    # Freeze-policy notation and actual policy -> joint target -> PD -> torque
    # interfaces. The original neural-network drawings are retained.
    for id in ['g4-3','g4-3-9','g18-9','path110','path136','g18-9-3']:
        remove(id)
    math('policy',230,115,18,19,id='offline-policy-symbol')
    math('policy',429,587,18,19,id='online-policy-symbol')
    line('offline-joint-target','M 180,201 L 180,216')
    rect('offline-pd',168,217,24,14,fill='#F7F8FA',stroke='#8E9AA7',sw=1.1,r=3)
    text('offline-pd-label','PD',180,227,11.5)
    line('offline-torque','M 180,231 L 180,241')
    math('qdes',195,204,30,13,id='offline-qdes')
    math('torque',198,232,20,13,id='offline-tau')

    # Retain the original lifted-state and operator graphics. Compact the matrix
    # slightly to make room for the actual physics-informed rollout step.
    for id in ['g49-4','path250','path251','path252','path253','path254','path255']:
        e=get(id);old=e.get('transform','')
        e.set('transform','translate(100,35) scale(.84) '+old)
    for id in ['text52-4','g8-4-5','g48-2','g8-9-9']:
        remove(id)
    math('lift',497,79,238,19,id='state-inclusive-lift')
    math('raw_next',670,112,60,21,id='raw-next-label')
    math('operator',580,286,76,17,id='command-dependent-operator')
    # Operator vertical arrow must reach the resized matrix without crossing it.
    e=get('path53-08');e.set('d','M 625.9,212.5 L 625.9,165.5')
    # Original duplicate raw-state arrow is unnecessary.
    remove('path89-9')
    rect('physics-rollout-box',501,306,231,38,fill='#F2F7FB',stroke='#86ABC7',sw=1.05,r=5)
    text('physics-rollout-title','Physics-informed rollout',616.5,317,12.5,True,fill=BLUE)
    math('physics',506,321,111,15,id='physical-correction-equation')
    math('relift',622,321,106,15,id='relifting-equation')
    line('raw-to-correction','M 703,234 L 703,303',width=1.2)
    text('physics-priors','Geometry and position–velocity consistency',616.5,355,11.7,False,fill=MUTED)

    # Exact deployed recurrence replaces the old rasterized matrix-product MPC.
    remove('image62');remove('g35-9')
    math('transfer',312,379,125,18,id='learned-model-transfer')
    e=get('rect62');e.set('width','344');e.set('height','132')
    e.set('x','105');e.set('y','443')
    text('mpc-rollout-title','Predict and score candidate command sequences',277,459,14.5,True)
    math('objective',114,469,326,24,id='mpc-objective')
    math('rollout_raw',124,502,306,18,id='mpc-raw-recurrence')
    math('rollout_physics',124,526,306,18,id='mpc-physics-recurrence')
    math('initial',124,550,306,16,id='mpc-initial-condition')
    remove('path129');remove('g134')
    line('costs-to-optimizer','M 183,576 L 183,602')
    text('costs-label','Costs',208,594,12.5,False,fill=MUTED)
    # Selected commands leave the optimizer. Measured state arrives independently
    # from the robot and is shared with both the predictor and frozen policy.
    for id in ['path125','path137','g129','g141']:
        remove(id)
    line('selected-command','M 258,662 L 343,662')
    math('command',280,644,29,16,id='selected-command-label')
    line('policy-joint-target','M 446,638 L 479,638')
    math('qdes',448,619,30,14,id='online-qdes')
    rect('online-pd',480,629,25,18,fill='white',stroke='#8E9AA7',sw=1.1,r=3)
    text('online-pd-label','PD',492.5,642,12)
    line('online-torque','M 505,638 L 534,638')
    math('torque',507,620,24,14,id='online-torque-label')

    # Replace the identifying laboratory photograph with an unretouched,
    # human-free crop from the already reviewed hardware footage.
    remove('g43')
    clip=etree.SubElement(defs,'{'+SVG+'}clipPath',id='hardware-rounded-clip',clipPathUnits='userSpaceOnUse')
    etree.SubElement(clip,'{'+SVG+'}rect',x='534',y='417',width='229',height='253',rx='12',ry='12')
    image=element('image','hardware-crop',x=534,y=417,width=229,height=253,preserveAspectRatio='xMidYMid slice')
    image.set('{'+XLINK+'}href','data:image/png;base64,'+base64.b64encode((OUT/'assets/hardware.png').read_bytes()).decode())
    image.set('clip-path','url(#hardware-rounded-clip)')
    rect('hardware-frame',534,417,229,253,fill='none',stroke='#718396',sw=1.6,r=12)
    line('measured-state-feedback','M 649,670 L 649,704 L 294,704 L 294,575')
    rect('measured-state-label-bg',382,693,185,20,fill='white',stroke='none',sw=0,r=2)
    text('measured-state-label','Measured augmented state',466,707,13.5)
    math('state',552,693,17,16,id='feedback-state-symbol')
    line('state-to-policy','M 294,636 L 343,636')
    math('state',305,617,24,15,id='policy-state-symbol')
    # One shared blue-grey neural palette, with a neutral frozen-policy body.
    for id in ['g299-6','g135']:
        get(id).set('{'+INK+'}label','Frozen locomotion policy (unchanged weights)')
    get('g278').set('{'+INK+'}label','State lift H_theta — original vector network')
    get('g299').set('{'+INK+'}label','Command-conditioned operator network — original vector network')
    svg.set('width','180mm')
    svg.set('height',str(180*736.28625/806.03618)+'mm')
    svg.set('viewBox','0 0 806.03618 736.28625')
    svg.set('{'+INK+'}version','1.4.4')
    title=next((e for e in svg if e.tag.endswith('}title')),None)
    if title is None:title=etree.SubElement(svg,'{'+SVG+'}title')
    title.text='Physics-informed Koopman Control Family humanoid planning framework'
    return {'retained_original_object_ids':original_kept,
        'layout':'Original A/B above C/hardware layout retained',
        'working_layer':layer.get('id'), 'physical_width_mm':180,
        'correction':'Geometric and trapezoidal position–velocity consistency, followed by re-lifting'}
