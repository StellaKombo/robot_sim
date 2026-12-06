"""Organize the original-layout figure into editable, labeled Inkscape groups."""
def finish(svg, etree):
    ns='http://www.w3.org/2000/svg';ink='http://www.inkscape.org/namespaces/inkscape'
    layer=next(e for e in svg.iter() if e.get('{'+ink+'}label')=='CURRENT — refined')
    index={e.get('id'):e for e in svg.iter() if e.get('id')}
    e=index['measured-state-title'];e.text=None;e.set('y','447')
    for line,y in [('State',447),('feedback',461)]:
        t=etree.SubElement(e,'{'+ns+'}tspan',x='501',y=str(y));t.text=line
    e.set('x','501')
    e=index['policy-measured-state'];e.getparent().remove(e)
    p=etree.SubElement(layer,'{'+ns+'}path',id='candidate-sample-loop',
        d='M 234,604 V 590 H 253 V 576',fill='none',stroke='#262626')
    p.set('stroke-width','1.45');p.set('stroke-linejoin','round');p.set('marker-end','url(#paper-arrow)')
    t=etree.SubElement(layer,'{'+ns+'}text',id='candidate-sample-label',x='294',y='600')
    t.set('style',"font-family:'Nimbus Roman';font-size:12.5px;text-anchor:middle;fill:#646464;stroke:none")
    t.text='Samples U'
    groups={
        'collection-panel':('A. Data collection',{
            'rect16-1','text108-1-7','text5-3','path23-4','path24-2','g5-48','g5-8-0',
            'image1-5','g299-6','text63-5-0','path114','g6-5','offline-policy-symbol',
            'offline-joint-target','offline-pd','offline-pd-label','offline-torque','offline-qdes','offline-tau'}),
        'learning-panel':('B. Offline training and physics-informed predictor',{
            'rect115','rect29-0','path25-7','path26-4','g49-4','path52-6','path53-08',
            'g88-9','g3-79','path55-1','text63-5','path250','path251','path252','path253',
            'path254','path255','g278','g299','g3-58-8','g18-8-1-8','g30','g57',
            'text116','path141','path142','g146','g151','state-inclusive-lift','raw-next-label',
            'command-dependent-operator','physics-rollout-box','physics-rollout-title',
            'physical-correction-equation','relifting-equation','raw-to-correction',
            'normalized-state-overbar-input','normalized-state-overbar-output'}),
        'planning-panel':('C. Sampling-based MPC and unchanged locomotion policy',{
            'rect122','rect141','text53-3','text124','g135','rect62','online-policy-symbol',
            'mpc-rollout-title','mpc-objective','mpc-raw-recurrence','mpc-physics-recurrence',
            'mpc-initial-condition','costs-to-optimizer','costs-label','selected-command',
            'selected-command-label','policy-joint-target','online-qdes','online-pd',
            'online-pd-label','online-torque','online-torque-label','online-label',
            'candidate-sample-loop','candidate-sample-label'}),
        'hardware-panel':('Hardware execution — original measured image crop',{
            'text121','hardware-crop','hardware-frame'}),
        'task-inputs':('Reference and obstacle inputs',{'rect151','text153','path154'}),
    }
    created=[]
    for id,(label,members) in groups.items():
        group=etree.SubElement(layer,'{'+ns+'}g',id=id)
        group.set('{'+ink+'}label',label)
        for child in list(layer):
            if child.get('id') in members:group.append(child)
        created.append({'id':id,'label':label,'objects':len(group)})
    # Feedback is drawn above all panels; no crossing with the command channel.
    for id in ['measured-state-return','measured-state-to-mpc','measured-state-title']:
        layer.append(index[id])
    return {'native_editable_groups':created}
