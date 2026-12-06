"""Second visual pass, applied as a separate native Inkscape undo entry."""
from pathlib import Path


def polish(svg, etree):
    ns='http://www.w3.org/2000/svg'
    ink='http://www.inkscape.org/namespaces/inkscape'
    layer=next(e for e in svg.iter() if e.get('{'+ink+'}label')=='CURRENT — refined')
    index={e.get('id'):e for e in svg.iter() if e.get('id')}
    def remove(id):
        e=index.get(id)
        if e is not None and e.getparent() is not None:e.getparent().remove(e)
    def path(id,d,arrow=True):
        e=etree.SubElement(layer,'{'+ns+'}path',id=id,d=d,fill='none',stroke='#262626')
        e.set('stroke-width','1.45');e.set('stroke-linecap','round');e.set('stroke-linejoin','round')
        if arrow:e.set('marker-end','url(#paper-arrow)')
        return e
    def text(id,value,x,y,size=13.5):
        e=etree.SubElement(layer,'{'+ns+'}text',id=id,x=str(x),y=str(y))
        e.set('style',f"font-family:'Nimbus Roman';font-size:{size}px;fill:#646464;stroke:none;text-anchor:middle")
        e.text=value
        return e
    def place_math(id,name,x,y,w,h):
        asset=Path('/home/subuntu/Documents/robot_sim/data/data/paper_framework/inkscape/assets')/(name+'.svg')
        r=etree.parse(str(asset)).getroot();box=[float(v) for v in r.get('viewBox').split()]
        s=min(w/box[2],h/box[3])
        index[id].set('transform',f'translate({x+(w-s*box[2])/2},{y+(h-s*box[3])/2}) scale({s}) translate({-box[0]},{-box[1]})')
    e=index['dataset-label'];e.set('x','315');e.set('y','176');e.set('transform','rotate(-90,315,176)')
    for t in e:t.set('x','315');t.set('y','176')
    index['path26-4'].set('d','M 454.53298,259.75187 H 589.6')
    e=index['physics-rollout-box'];e.set('y','303');e.set('height','47')
    index['rect29-0'].set('height','281')
    e=index['physics-rollout-title'];e.set('y','315')
    for t in e:t.set('y','315')
    place_math('physical-correction-equation','physics',510,320,214,14)
    place_math('relifting-equation','relift',510,335,214,13)
    remove('physics-priors')
    # The physical state is normalized inside the state-inclusive lift.
    for name,x in [('input',546.0),('output',698.64)]:
        p=path('normalized-state-overbar-'+name,f'M {x},150.1 H {x+9.77}',False)
        p.set('stroke-width','.8')
    # Route measured-state feedback through the open space above the policy.
    # It reaches both MPC and policy without crossing the selected command.
    for id in ['measured-state-feedback','measured-state-label-bg','measured-state-label',
               'feedback-state-symbol','state-to-policy','policy-state-symbol']:
        remove(id)
    path('measured-state-return','M 534,470 H 461 V 585 H 382 V 599')
    path('measured-state-to-mpc','M 461,508 H 449')
    text('measured-state-title','State feedback',495,457,12.5)
    # Retain the already typeset x_k symbol and place it over the policy branch.
    source=index['math-state'] if 'math-state' in index else None
    # Reuse a saved math SVG as native paths, keeping the equation editable as a group.
    asset=Path('/home/subuntu/Documents/robot_sim/data/data/paper_framework/inkscape/assets/state.svg')
    r=etree.parse(str(asset)).getroot();box=[float(v) for v in r.get('viewBox').split()]
    import copy
    g=etree.SubElement(layer,'{'+ns+'}g',id='policy-measured-state')
    s=15/box[3]
    g.set('transform',f'translate(412,568) scale({s}) translate({-box[0]},{-box[1]})')
    ids={e.get('id'):'policy-measured-'+e.get('id') for e in r.iter() if e.get('id')}
    for c in r:
        if not isinstance(c.tag,str):continue
        c=copy.deepcopy(c)
        for e in c.iter():
            for k,v in list(e.attrib.items()):
                if k=='id':e.set(k,ids[v])
                else:
                    for old,new in ids.items():
                        v=v.replace('url(#'+old+')','url(#'+new+')')
                        if v=='#'+old:v='#'+new
                    e.set(k,v)
        g.append(c)
    place_math('selected-command-label','command',302,643,31,16)
    text('online-label','ONLINE',129,430,11.5)
    return {'changes':['Stacked correction/re-lifting equations','Separated state feedback and command signals',
        'Extended command-network arrow to its operator','Normalized state labels and label spacing']}
