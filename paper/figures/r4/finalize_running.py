"""Rebuild the R4 comparison on one physical timeline and fixed camera crops.

The source recordings and numerical measurements are read-only. Camera motion
is estimated from room features, never from the robot. Native Inkscape SVGs
retain the ground annotations as vectors. Run with system Python.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'data/data/paper_r4'
DRAFT = BASE / 'draft'
OUT = BASE / 'final'
WORK = BASE / '_working/synchronization'
SOURCE = Path('/home/subuntu/Documents/CONFERENCE_PAPERS/RSS2027')
NS = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
TIMES = np.arange(97) / 6.0
POSE_TIMES = [0.0, 1.5, 2.5, 3.5, 4.5, 16.0]
PLAYBACK_FPS = 12
ORANGE = '#F28E2B'
cv2.setNumThreads(1)


def read_json(name):
    with zipfile.ZipFile(DRAFT/'r4_panels.zip') as archive:
        return json.loads(archive.read('metadata/'+name+'.json'))


def project(points, calibration):
    q = np.array(calibration['camera_parameters'])
    # The original fit parameterized focal length at 960px image width;
    # saved landmarks and the working frames are 720px wide.
    f = np.exp(q[6]) * (720 / 960)
    intrinsic = np.array([[f, 0, 360], [0, f, 202.5], [0, 0, 1]])
    return cv2.projectPoints(np.asarray(points, np.float64), q[:3], q[3:6],
                             intrinsic, np.zeros(5))[0].reshape(-1, 2)


def robot_box(key, task_s, calibration, start):
    with np.load(BASE/'_working'/f'geometry_{key}.npz') as geometry:
        t = geometry['state_time']
        p = geometry['points']
    points = np.array([[np.interp(start+task_s, t, p[:, j, k])
                        for k in range(3)] for j in range(2)])
    uv = project(points, calibration)
    head, feet = uv[np.argmin(uv[:, 1])], uv[np.argmax(uv[:, 1])]
    h = max(50.0, feet[1]-head[1])
    x0 = max(0, int(min(head[0], feet[0])-.42*h))
    x1 = min(720, int(max(head[0], feet[0])+.47*h))
    y0 = max(0, int(head[1]-.10*h))
    y1 = min(405, int(feet[1]+.15*h))
    return [x0, y0, x1, y1]


def configure_common_view(report):
    """Register the two *relative* references with one fixed similarity each.

    This is presentation alignment, not a claim of identical world anchors or
    camera extrinsics. Rotations and uniform scale preserve robot proportions.
    """
    anchors={}
    for key,run in report['runs'].items():
        anchors[key]=project([run['reference_start_xy_m']+[0],
                              run['reference_goal_xy_m']+[0]],run['calibration'])
    target=anchors['kcf']
    crop=[112,135,720,405]
    for key,run in report['runs'].items():
        v=target[1]-target[0];u=anchors[key][1]-anchors[key][0]
        a=complex(*v)/complex(*u)
        rotation=np.array([[a.real,-a.imag],[a.imag,a.real]])
        translation=target[0]-rotation@anchors[key][0]
        transform=np.column_stack([rotation,translation])
        run['view_registration_2d']=transform.tolist()
        run['crop_review_xyxy']=crop
        run['normalized_reference_pixels']=(anchors[key]@rotation.T+translation).tolist()
        valid=cv2.warpAffine(np.full((405,720),255,np.uint8),transform,(720,405))
        x0,y0,x1,y1=crop
        assert valid[y0:y1,x0:x1].min()==255, 'Common crop exceeds recorded image coverage'
    report['view_alignment']='Same start-marker position, reference direction and reference scale; one constant similarity transform and identical crop. Original camera perspective differences are not erased.'


def view_image(image,run,crop,size,mask=False):
    transform=np.asarray(run['view_registration_2d'])
    array=np.asarray(image)
    registered=cv2.warpAffine(array,transform,(720,405),flags=cv2.INTER_LINEAR)
    return Image.fromarray(registered).crop(crop).resize(size,Image.BILINEAR if mask else Image.LANCZOS)


def stabilize(frame, reference, box, reference_box):
    orb = cv2.ORB_create(nfeatures=2500, fastThreshold=10)
    def features(im, excluded):
        mask = np.full((405, 720), 255, np.uint8)
        x0, y0, x1, y1 = excluded
        mask[y0:y1, x0:x1] = 0
        mask[:, :40] = 0  # omit the support handler and moving tether entry
        return orb.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), mask)
    k0, d0 = features(frame, box)
    k1, d1 = features(reference, reference_box)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d0, d1, k=2)
    good = [a for pair in pairs if len(pair)==2 for a,b in [pair]
            if a.distance < .72*b.distance]
    assert len(good) >= 25, ('Too few room-feature matches', len(good))
    p0 = np.float32([k0[m.queryIdx].pt for m in good])
    p1 = np.float32([k1[m.trainIdx].pt for m in good])
    affine, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                               ransacReprojThreshold=1.0)
    assert affine is not None and int(inliers.sum()) >= 20
    # A translation and rotation preserve distances and robot proportions.
    angle = np.arctan2(affine[1,0], affine[0,0])
    c,s = np.cos(angle),np.sin(angle)
    affine[:2,:2] = [[c,-s],[s,c]]
    residual = p1 - (p0 @ affine[:2,:2].T)
    affine[:,2] = np.median(residual[inliers[:,0].astype(bool)], axis=0)
    corners = np.float32([[0,0],[720,0],[720,405],[0,405]])
    shift = np.linalg.norm(corners@affine[:2,:2].T+affine[:,2]-corners,axis=1)
    assert shift.max() < 3.0, ('Unexpected camera change', shift.tolist())
    result = cv2.warpAffine(frame, affine, (720,405), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT_101)
    return result, {'matches':len(good),'inliers':int(inliers.sum()),
                    'rigid_transform':affine.tolist(),
                    'max_corner_shift_px_720':float(shift.max())}


def prepare():
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    composites, error = read_json('composites'), read_json('position_error')
    calibration = json.loads((BASE/'_working/calibration.json').read_text())
    report = {'task_time_s':TIMES.tolist(), 'pose_times_s':POSE_TIMES,
              'time_origin':'Recorded reference departure; no pose-based time warping.',
              'timing_accuracy':'Existing video/state offsets are approximate camera-fit estimates; frame selection is within one source frame.',
              'playback_fps':PLAYBACK_FPS,'speedup':2.0,'runs':{}}
    for key, filename, crop in [('kcf','kcf_running.MOV',[35,117,685,405]),
                               ('si','SI_running.MOV',[35,65,685,353])]:
        digest=hashlib.sha256()
        with (SOURCE/'videos'/filename).open('rb') as video:
            for chunk in iter(lambda:video.read(8*1024*1024),b''):
                digest.update(chunk)
        assert digest.hexdigest()==composites['runs'][key]['source_sha256'], 'Source recording changed'
        c = calibration['runs'][key]
        start = error['runs'][key]['task_start_state_s']
        origin = start+c['video_minus_state_s']
        reference_pts = 60.0083 if key=='kcf' else 84.0083
        reference_path = BASE/'_working/source_frames'/f'{key}_{60 if key=="kcf" else 84}_native.png'
        reference = np.array(Image.open(reference_path).convert('RGB').resize((720,405),Image.LANCZOS))
        reference_box = robot_box(key, reference_pts-origin, c, start)
        cap = cv2.VideoCapture(str(SOURCE/'videos'/filename))
        assert cap.isOpened(), filename
        cap.set(cv2.CAP_PROP_POS_MSEC, origin*1000)
        frames, records = [], []
        ok, bgr = cap.read()
        for index, task_s in enumerate(TIMES):
            target = origin+task_s
            while ok and cap.get(cv2.CAP_PROP_POS_MSEC)/1000 < target-1e-5:
                ok = cap.grab()
                bgr = None
            assert ok, (key,index)
            if bgr is None:
                ok,bgr = cap.retrieve()
                assert ok
            pts = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            assert -.002 <= pts-target < .04, (key,index,pts,target)
            frame = cv2.cvtColor(cv2.resize(bgr,(720,405),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            box = robot_box(key,task_s,c,start)
            frame, fit = stabilize(frame,reference,box,reference_box)
            frames.append(frame)
            records.append({'task_s':float(task_s),'source_pts_s':float(pts),
                            'source_frame_index':int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1,
                            'requested_source_pts_s':float(target),
                            'selection_error_s':float(pts-target),
                            'robot_box':box,'camera':fit})
            if index%24==0:
                print(f'{key}: extracted/stabilized {index+1}/{len(TIMES)}',flush=True)
        cap.release()
        np.savez_compressed(WORK/f'{key}_synchronized.npz',frames=np.asarray(frames))
        report['runs'][key]={'source_video':str(SOURCE/'videos'/filename),
            'source_sha256':composites['runs'][key]['source_sha256'],
            'video_time_origin_s':origin,'task_start_state_s':start,
            'crop_review_xyxy':crop,'records':records,
            'reference_start_xy_m':error['runs'][key]['reference_start_xy_m'],
            'reference_goal_xy_m':error['runs'][key]['reference_goal_xy_m'],
            'calibration':c}
    (WORK/'synchronization.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Prepared both recordings on the same 97-frame timeline.',flush=True)


def foreground(frame,background,box):
    x0,y0,x1,y1=box
    delta=np.max(np.abs(frame.astype(float)-background.astype(float)),axis=2)
    mask=np.zeros(frame.shape[:2],np.uint8)
    mask[y0:y1,x0:x1]=cv2.GC_PR_BGD
    roi=(delta[y0:y1,x0:x1]>20)
    mask[y0:y1,x0:x1][roi]=cv2.GC_PR_FGD
    # High-contrast observed differences seed foreground; never synthesize pixels.
    core=cv2.erode((delta>45).astype(np.uint8),np.ones((3,3),np.uint8))
    core[:y0]=0;core[y1:]=0;core[:,:x0]=0;core[:,x1:]=0
    mask[core>0]=cv2.GC_FGD
    if np.any(core):
        cv2.grabCut(frame,mask,None,np.zeros((1,65)),np.zeros((1,65)),5,cv2.GC_INIT_WITH_MASK)
    binary=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(binary,contours,-1,1,thickness=cv2.FILLED)
    return cv2.GaussianBlur(binary.astype(np.float32),(3,3),.45).clip(0,1)


def ground_visibility(frame,background,box,previous):
    """Occlude the annotation with observed robot pixels, including ghosts."""
    x0,y0,x1,y1=box
    delta=np.max(np.abs(frame.astype(float)-background.astype(float)),axis=2)
    current=np.zeros(frame.shape[:2],np.uint8)
    current[y0:y1,x0:x1]=(delta[y0:y1,x0:x1]>12)
    current=cv2.morphologyEx(current,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    contours,_=cv2.findContours(current,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(current,contours,-1,1,thickness=cv2.FILLED)
    visibility=1-current.astype(np.float32)
    for alpha,(_,_,mask) in previous:
        visibility*=1-alpha*mask
    return Image.fromarray(np.uint8(np.clip(visibility,0,1)*255))


def png_bytes(image):
    b=io.BytesIO();image.save(b,format='PNG');return b.getvalue()


def svg_ground(run,crop,width=1000):
    """Projected annotations are all vertices at physical floor height z=0."""
    x0,y0,x1,y1=crop
    scale=width/(x1-x0);height=round((y1-y0)*scale)
    def pixels(xy):
        xyz=np.column_stack([xy,np.zeros(len(xy))])
        uv=project(xyz,run['calibration'])
        transform=np.array(run['view_registration_2d'])
        uv=uv@transform[:,:2].T+transform[:,2]
        return (uv-[x0,y0])*scale
    def path(xy,close=False):
        uv=pixels(np.asarray(xy))
        return 'M'+' L'.join(f'{x:.4f},{y:.4f}' for x,y in uv)+(' Z' if close else '')
    start=np.array(run['reference_start_xy_m']);goal=np.array(run['reference_goal_xy_m'])
    elements=[]
    for s in np.arange(0,1,.055):
        pts=[start+(goal-start)*s,start+(goal-start)*min(1,s+.030)]
        elements.append(f'<path d="{path(pts)}" fill="none" stroke="{ORANGE}" stroke-width="1.6"/>')
    angles=np.linspace(0,2*np.pi,65)
    circle=start+.085*np.column_stack([np.cos(angles),np.sin(angles)])
    elements.append(f'<path d="{path(circle,True)}" fill="none" stroke="{ORANGE}" stroke-width="1.5"/>')
    angles=np.pi/2+np.arange(10)*np.pi/5
    radius=np.where(np.arange(10)%2==0,.205,.085)
    star=goal+radius[:,None]*np.column_stack([np.cos(angles),np.sin(angles)])
    elements.append(f'<path d="{path(star,True)}" fill="{ORANGE}" stroke="{ORANGE}" stroke-width=".6"/>')
    return width,height,'\n'.join(elements)


def svg_document(photo,ground,label,width,height,mask=None):
    image64=base64.b64encode(png_bytes(photo)).decode()
    defs=''
    masking=''
    if mask is not None:
        mask64=base64.b64encode(png_bytes(mask)).decode()
        defs=f'<defs><mask id="floor-mask"><image width="{width}" height="{height}" href="data:image/png;base64,{mask64}"/></mask></defs>'
        masking=' mask="url(#floor-mask)"'
    return f'''<svg xmlns="{NS}" xmlns:xlink="{XLINK}" width="159.36" height="70.59648" viewBox="0 0 {width} {height}">
{defs}<image width="{width}" height="{height}" href="data:image/png;base64,{image64}"/>
<g{masking}>{ground}</g>
<text x="{width*.025}" y="{height*.94}" text-anchor="start" fill="white" font-family="Nimbus Roman" font-size="{width*.045}">{label}</text>
</svg>'''


def save_gif(images,path,durations,palette):
    frames=[im.convert('RGB').quantize(palette=palette,dither=Image.NONE) for im in images]
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=durations,
                   loop=0,disposal=1,optimize=False)


def motion_palette(all_motion):
    swatches=Image.new('RGB',(1000,2*6*100))
    for row,key in enumerate(('kcf','si')):
        for j,index in enumerate([0,12,24,36,60,96]):
            swatches.paste(all_motion[key][index].resize((1000,100)),(0,(row*6+j)*100))
    sampled=swatches.quantize(colors=253,method=Image.MEDIANCUT)
    palette=Image.new('P',(1,1))
    # Reserve exact annotation colors and white for labels/the shared clock.
    palette.putpalette([255,255,255,0,0,0,242,142,43]+sampled.getpalette()[:759])
    return palette


def comparison_frames(all_motion):
    frames=[]
    font=ImageFont.truetype('/usr/share/fonts/opentype/urw-base35/NimbusRoman-Regular.otf',22)
    for i,t in enumerate(TIMES):
        h=round(all_motion['kcf'][i].height*.8)
        height=int(np.ceil((h+32)/2))*2
        pair=Image.new('RGB',(1600,height),'white')
        for col,key in enumerate(('kcf','si')):
            pair.paste(all_motion[key][i].resize((800,h),Image.LANCZOS),(col*800,0))
        ImageDraw.Draw(pair).text((800,h+16),f't = {t:.2f} s    |    2× playback',
                                  fill='black',font=font,anchor='mm')
        frames.append(pair)
    return frames


def encode():
    report=json.loads((OUT/'metadata/synchronization.json').read_text())
    with zipfile.ZipFile(OUT/'r4_png_sequences.zip') as archive:
        motion={key:[Image.open(io.BytesIO(archive.read(
                    f'frames/running_{key}/frame_{i:04d}.png'))).convert('RGB')
                    for i in range(97)] for key in ('kcf','si')}
    palette=motion_palette(motion)
    for key,frames in motion.items():
        save_gif(frames,OUT/f'running_{key}.gif',report['gif_frame_duration_ms'],palette)
    save_gif(comparison_frames(motion),OUT/'running_comparison.gif',report['gif_frame_duration_ms'],palette)
    verify()


def native_photo(run,record,crop,size):
    """Retrieve the identical source frame at native recording resolution."""
    cap=cv2.VideoCapture(run['source_video'])
    if 'source_frame_index' in record:
        cap.set(cv2.CAP_PROP_POS_FRAMES,record['source_frame_index'])
    else:
        cap.set(cv2.CAP_PROP_POS_MSEC,1000*record['source_pts_s'])
    ok,bgr=cap.read();assert ok
    pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    assert abs(pts-record['source_pts_s'])<.02,(pts,record['source_pts_s'])
    cap.release()
    ratio=bgr.shape[1]/720
    camera=np.vstack([record['camera']['rigid_transform'],[0,0,1]])
    view=np.vstack([run['view_registration_2d'],[0,0,1]])
    transform=(view@camera)[:2]
    transform[:,2]*=ratio
    bgr=cv2.warpAffine(bgr,transform,(bgr.shape[1],bgr.shape[0]),
                       flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    box=tuple(int(round(v*ratio)) for v in crop)
    photo=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).crop(box)
    return np.array(photo.resize(size,Image.LANCZOS)).astype(np.float32)


def render():
    report=json.loads((WORK/'synchronization.json').read_text())
    configure_common_view(report)
    all_motion={}
    for key,label in [('kcf','(a)'),('si','(b)')]:
        run=report['runs'][key];crop=run['crop_review_xyxy']
        with np.load(WORK/f'{key}_synchronized.npz') as data:
            frames=data['frames']
        sample_indices=[0,12,24,36,48,60,72,84,96]
        samples=frames[sample_indices].astype(np.float32)
        for row,index in enumerate(sample_indices):
            x0,y0,x1,y1=run['records'][index]['robot_box']
            samples[row,y0:y1,x0:x1]=np.nan
        with np.errstate(invalid='ignore'):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                background=np.nanmedian(samples,axis=0)
        background=np.nan_to_num(background,nan=0).astype(np.uint8)
        poses=[]
        for t in POSE_TIMES:
            idx=int(round(t*6));frame=frames[idx]
            mask=foreground(frame,background,run['records'][idx]['robot_box'])
            poses.append((t,frame,mask))
        # Save an audit with the selected silhouettes before composing.
        audit=Image.new('RGB',(3*720,2*430),'white')
        d=ImageDraw.Draw(audit)
        for i,(t,frame,mask) in enumerate(poses):
            view=(frame.astype(float)*(.25+.75*mask[...,None])).astype(np.uint8)
            audit.paste(Image.fromarray(view),((i%3)*720,(i//3)*430+25))
            d.text(((i%3)*720+8,(i//3)*430+5),f'{key}, t={t:g}s',fill='black')
        audit.save(WORK/f'{key}_silhouette_audit.png')
        width,height,ground=svg_ground(run,crop)
        # Render the floor and labels in Inkscape once; every frame reuses them.
        transparent=Image.new('RGBA',(width,height),(0,0,0,0))
        layers={}
        for layer,paths,caption in [('floor',ground,''),('labels','',label)]:
            overlay_svg=WORK/f'{key}_{layer}.svg'
            overlay_svg.write_text(svg_document(transparent,paths,caption,width,height))
            subprocess.run(['inkscape',str(overlay_svg),'--export-width='+str(width),
                            '--export-filename='+str(WORK/f'{key}_{layer}.png')],check=True,
                            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            layers[layer]=Image.open(WORK/f'{key}_{layer}.png').convert('RGBA').resize((width,height))
        motion=[]
        for index,(t,frame) in enumerate(zip(TIMES,frames)):
            rgb=frame.astype(np.float32)
            previous=[p for p in poses[:-1] if p[0]<t-.05]
            weighted=list(zip(np.linspace(.30,.65,len(previous)),previous))
            for alpha,(_,historic,mask) in weighted:
                a=mask[...,None]*alpha
                rgb=rgb*(1-a)+historic*a
            # Preserve current observed robot pixels without clearing a large
            # rectangular region that would erase nearby historical poses.
            current=1-np.asarray(ground_visibility(frame,background,
                run['records'][index]['robot_box'],[]),dtype=np.float32)/255
            current=cv2.dilate(current,np.ones((3,3),np.uint8))[...,None]
            rgb=rgb*(1-current)+frame*current
            rgb=np.rint(255*(np.clip(rgb,0,255)/255)**.8).astype(np.uint8)
            photo=view_image(Image.fromarray(rgb),run,crop,(width,height))
            visibility=ground_visibility(frame,background,run['records'][index]['robot_box'],weighted)
            visibility=view_image(visibility,run,crop,(width,height),mask=True)
            floor=layers['floor'].copy()
            floor.putalpha(Image.fromarray(np.uint8(np.asarray(floor.getchannel('A'),float)*np.asarray(visibility,float)/255)))
            combined=Image.alpha_composite(photo.convert('RGBA'),floor)
            combined=Image.alpha_composite(combined,layers['labels'])
            motion.append(combined.convert('RGB'))
        all_motion[key]=motion
        # Preserve the editable photo and floor layers rather than flattening SVG.
        native_size=(2600,round(height*2600/width))
        native_current=native_photo(run,run['records'][-1],crop,native_size)
        frame=native_current.copy()
        for alpha,(t,historic,mask) in zip(np.linspace(.30,.78,5),poses[:-1]):
            source=native_photo(run,run['records'][int(round(t*6))],crop,native_size)
            a=np.asarray(view_image(Image.fromarray(mask),run,crop,native_size,mask=True))[...,None]*alpha
            frame=frame*(1-a)+source*a
        current=1-np.asarray(ground_visibility(frames[-1],background,
            run['records'][-1]['robot_box'],[]),dtype=np.float32)/255
        current=cv2.dilate(current,np.ones((3,3),np.uint8))
        current=np.asarray(view_image(Image.fromarray(current),run,crop,native_size,mask=True))[...,None]
        frame=frame*(1-current)+native_current*current
        frame=np.rint(255*(np.clip(frame,0,255)/255)**.8).astype(np.uint8)
        photo=Image.fromarray(frame)
        weighted=list(zip(np.linspace(.30,.78,5),poses[:-1]))
        visibility=ground_visibility(frames[-1],background,run['records'][-1]['robot_box'],weighted)
        visibility=view_image(visibility,run,crop,(width,height),mask=True)
        (OUT/f'running_{key}.svg').write_text(svg_document(photo,ground,label,width,height,visibility))
        for extension in ('png','pdf'):
            cmd=['inkscape',str(OUT/f'running_{key}.svg'),'--export-filename='+str(OUT/f'running_{key}.{extension}')]
            if extension=='png':cmd+=['--export-width=2600']
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        print(f'{key}: rendered 97 synchronized motion frames and paper panel.',flush=True)
    durations=(np.diff(np.rint(np.arange(98)/PLAYBACK_FPS*100))*10).astype(int).tolist()
    # A common palette avoids independent per-frame color/palette flicker.
    palette=motion_palette(all_motion)
    for key,motion in all_motion.items():
        save_gif(motion,OUT/f'running_{key}.gif',durations,palette)
    # Combined playback guarantees a common clock in viewers that start GIFs independently.
    comparison=comparison_frames(all_motion)
    save_gif(comparison,OUT/'running_comparison.gif',durations,palette)
    video=OUT/'running_comparison.mp4'
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{comparison[0].width}x{comparison[0].height}','-r',str(PLAYBACK_FPS),'-i','-','-an','-c:v','libx264','-crf','18',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
    for im in comparison:proc.stdin.write(im.tobytes())
    proc.stdin.close();assert proc.wait()==0
    # Keep the quantitative plot and CSVs byte-for-byte; synchronize its animation only.
    for name in ('position_error.pdf','position_error.png','include_position_error.tex'):
        shutil.copyfile(DRAFT/name,OUT/name)
    with zipfile.ZipFile(DRAFT/'r4_png_sequences.zip') as archive:
        error_frames=[Image.open(io.BytesIO(archive.read(f'frames/position_error/frame_{i:04d}.png'))).convert('RGB')
                      for i in range(97)]
    plot_palette=Image.open(DRAFT/'position_error.gif')
    save_gif(error_frames,OUT/'position_error.gif',durations,plot_palette)
    with zipfile.ZipFile(OUT/'r4_png_sequences.zip','w',compression=zipfile.ZIP_STORED) as archive:
        for name,frames in [*[(f'running_{k}',v) for k,v in all_motion.items()],
                            ('position_error',error_frames)]:
            for i,im in enumerate(frames):
                archive.writestr(f'frames/{name}/frame_{i:04d}.png',png_bytes(im))
            archive.writestr(f'frames/{name}/timing.json',json.dumps({
                'task_time_s':TIMES.tolist(),'duration_ms':durations,
                'playback_fps':PLAYBACK_FPS,'speedup':2,'loop':0},indent=2))
    for folder in ('metadata','numerical'):(OUT/folder).mkdir(exist_ok=True)
    with zipfile.ZipFile(DRAFT/'r4_panels.zip') as archive:
        for name in archive.namelist():
            if name.startswith(('metadata/','numerical/')):
                destination=OUT/name
                if name.startswith('metadata/') and not name.endswith('/position_error.json'):
                    destination=destination.with_name('source_'+destination.name)
                destination.write_bytes(archive.read(name))
    # Old audit records describe the source draft and must not masquerade as
    # verification of the newly synchronized/registered final exports.
    for name in ('composites.json','export_verification.json','print_revision.json'):
        (OUT/'metadata'/name).unlink(missing_ok=True)
    report['gif_frame_duration_ms']=durations
    report['loop']=0
    report['static_pose_times_s']=POSE_TIMES
    report['static_format']='Six recorded robot exposures at the same six task times for both controllers.'
    report['camera']='Room-feature rigid stabilization followed by a fixed view registration. Both relative references have identical image starts, goals, direction, scale and crop. No time-varying crop/zoom, nonuniform stretch or robot-centered tracking.'
    report['photo_gamma']=.8
    report['baseline_label']='Unicycle (historical filename running_si retained).'
    (OUT/'metadata/synchronization.json').write_text(json.dumps(report,indent=2)+'\n')
    (OUT/'include_r4.tex').write_text(r'''% Separate native-size panels, one row across both columns.
\begin{figure*}[!t]
    \centering
    \includegraphics[height=0.15\textwidth]{figures/running/running_kcf.pdf}\hfill
    \includegraphics[height=0.15\textwidth]{figures/running/running_si.pdf}\hfill
    \includegraphics[height=0.15\textwidth]{figures/running/position_error.pdf}
    \par
    \setlength{\abovecaptionskip}{2pt}
    \caption{Hardware running with (a) KCF and (b) unicycle iCEM--MPC,
    with position tracking errors on the right. Faded poses show the same
    six task times in both panels, with views aligned to their references.
    Dashed orange lines show the references;
    circles and stars mark their starts and goals. One trial per independently
    tuned controller. Ground projections and video alignment are approximate.}
    \label{fig:hardware-running}
\end{figure*}
''')
    (OUT/'README.txt').write_text('''R4 RUNNING — SYNCHRONIZED FINAL EXPORTS

Use running_comparison.mp4 or running_comparison.gif to review both panels
on one playback clock. Separate GIF viewers can launch at different times.
Individual running_kcf.gif, running_si.gif and position_error.gif have the
same 97 frames, identical frame durations, a 0–16s task window and 2x playback.
All GIFs loop. Source-frame sampling error is below 0.017s; original
video-to-state alignment remains approximate, as documented in metadata.

Paper panels: running_kcf.pdf, running_si.pdf, position_error.pdf.
Matching PNGs and editable motion SVGs are alongside them. Six historical
poses use the same task times: 0, 1.5, 2.5, 3.5, 4.5 and 16 seconds.
The current robot is retained in full; earlier recorded poses fade.
Annotations are rendered with Inkscape and Nimbus Roman. Photo-only gamma
0.8 is applied uniformly to both recordings. Native-resolution source frames
are used for the paper panels. Robot proportions are preserved; no individual
pose is repositioned independently.

Both views use identical fixed crops with start markers, reference directions
and reference scale aligned. A single translation, rotation and uniform scale
is applied per recording; robot proportions are preserved. This is presentation
alignment, not identical original camera viewpoints or identical world anchors.
Tiny residual camera motion is corrected using static room features.
Floor paths and goal markers retain
the previously validated approximate camera projection; all vertices are
at ground height z=0. No people appear in the displayed crops.

The baseline is UNICYCLE; the historical filename running_si is retained.
Time zero is reference departure, not the first visible robot movement.
True differences in controller response delay are preserved. Position-error
PDF/PNG and numerical CSVs are unchanged. Synchronization, source timestamps,
camera corrections and numerical checks are in metadata/.

r4_png_sequences.zip contains the synchronized PNG sequences and timings
for subsequent editing. Older draft exports remain in ../draft.

Reproduce from the repository root:
  python paper/figures/r4/finalize_running.py prepare
  python paper/figures/r4/finalize_running.py render
''')
    preview_height=340
    images=[Image.open(OUT/name).convert('RGB') for name in
            ('running_kcf.png','running_si.png','position_error.png')]
    widths=[round(im.width*preview_height/im.height) for im in images]
    preview=Image.new('RGB',(sum(widths)+40,preview_height),'white')
    x=0
    for im,width in zip(images,widths):
        preview.paste(im.resize((width,preview_height),Image.LANCZOS),(x,0))
        x+=width+20
    preview.save(OUT/'r4_layout_preview.png')
    verify()
    refresh_existing_paths()


def refresh_existing_paths():
    # Existing paper-asset paths stay current; original drafts remain in their
    # pre-existing ZIPs, which are also the read-only source metadata above.
    for key in ('kcf','si'):
        for extension in ('pdf','png','svg','gif'):
            name=f'running_{key}.{extension}'
            shutil.copyfile(OUT/name,DRAFT/name)
    shutil.copyfile(OUT/'position_error.gif',DRAFT/'position_error.gif')
    (DRAFT/'README.txt').write_text('''Updated R4 individual exports mirror ../final.

Both views now share reference-start/goal placement, path direction, scale,
crop and playback timing. Use ../final/running_comparison.gif or .mp4 for a
single synchronized playback clock. All GIFs span the same 0–16s task window.

Paper panels and PNG/SVG/GIF versions are in this directory and ../final.
The quantitative position-error PDF/PNG and CSVs are unchanged. The original
camera perspectives still differ slightly; view alignment uses fixed rotation,
translation and uniform scale, preserving robot proportions.

Full provenance, verification, updated PNG sequences, a paper-row preview
and reproduction instructions are in ../final/README.txt.

Existing r4_panels.zip and r4_png_sequences.zip retain the earlier source
drafts and their metadata. For the current sequences use
../final/r4_png_sequences.zip.
''')


def verify():
    report=json.loads((OUT/'metadata/synchronization.json').read_text())
    expected=report['gif_frame_duration_ms']
    for key in ('running_kcf','running_si','running_comparison','position_error'):
        image=Image.open(OUT/(key+'.gif'))
        durations=[]
        for i in range(image.n_frames):
            image.seek(i);durations.append(image.info['duration'])
        assert image.n_frames==97,(key,image.n_frames)
        assert durations==expected,(key,durations)
        assert image.info['loop']==0
    for name in ('position_error.pdf','position_error.png'):
        assert (OUT/name).read_bytes()==(DRAFT/name).read_bytes()
    assert all(max(abs(r['selection_error_s']) for r in v['records'])<.04
               for v in report['runs'].values())
    original=read_json('composites')
    for key,run in report['runs'].items():
        points=[run['reference_start_xy_m']+[0],run['reference_goal_xy_m']+[0]]
        expected_points=[original['runs'][key]['floor_markers']['start_circle_center_review_px'],
                         original['runs'][key]['floor_markers']['goal_star_center_review_px']]
        assert np.max(np.abs(project(points,run['calibration'])-expected_points))<1e-6
    runs=report['runs']
    assert runs['kcf']['crop_review_xyxy']==runs['si']['crop_review_xyxy']
    assert np.max(np.abs(np.array(runs['kcf']['normalized_reference_pixels'])-
                         np.array(runs['si']['normalized_reference_pixels'])))<1e-6
    summary={'gif_frames_per_file':97,'all_gif_timelines_identical':True,
        'looping':True,'playback_duration_ms':sum(expected),
        'task_window_s':[0,16],'speedup':2,'static_pose_times_s':POSE_TIMES,
        'source_frame_max_selection_error_s':{k:max(abs(r['selection_error_s']) for r in v['records'])
                                             for k,v in report['runs'].items()},
        'camera_max_correction_px_720':{k:max(r['camera']['max_corner_shift_px_720'] for r in v['records'])
                                       for k,v in report['runs'].items()},
        'numerical_plot_unchanged':True,'identical_crop':True,
        'reference_starts_and_goals_aligned':True,
        'reference_directions_and_scales_aligned':True}
    (OUT/'metadata/verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','render','encode','verify'])
    args=parser.parse_args()
    {'prepare':prepare,'render':render,'encode':encode,'verify':verify}[args.action]()
