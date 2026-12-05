"""Video-only rendering transfer investigation; never fit geometry to gaze/outcomes."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from scipy import ndimage,stats
from ip8.io.tables import load_json,write_json
from ip8.analysis.preparation import write_table
from ip8.features.aoi import polygon_at


def sky_mask(rgb):
    white=(rgb.min(axis=-1)>248)&((rgb.max(axis=-1).astype(int)-rgb.min(axis=-1))<6)
    seed=np.zeros_like(white);seed[0]=white[0]
    return ndimage.binary_propagation(seed,mask=white)


def compare(a,b):
    union=(a|b).sum()
    if not union or a.mean()<.01 or b.mean()<.01:return None,None
    iou=float((a&b).sum()/union)
    ae=a ^ ndimage.binary_erosion(a);be=b ^ ndimage.binary_erosion(b)
    distances=np.r_[ndimage.distance_transform_edt(~be)[ae],ndimage.distance_transform_edt(~ae)[be]]
    return iou,float(np.quantile(distances,.95))


def translation(a,b):
    """Source-to-target FFT translation, diagnosed on sky masks only."""
    cross=np.fft.ifft2(np.fft.fft2(b)*np.conj(np.fft.fft2(a))).real
    y,x=np.unravel_index(np.argmax(cross),cross.shape)
    if x>a.shape[1]//2:x-=a.shape[1]
    if y>a.shape[0]//2:y-=a.shape[0]
    return int(x),int(y)


def run_transfer(root,out,cfg,links,probes,definitions,track):
    folder=out/'Transfer';folder.mkdir();(folder/'video_cache').mkdir()
    tools=root/'configs/tools.local.json';track(tools)
    ffmpeg=str(Path(load_json(tools)['ffprobe']).with_name('ffmpeg.exe'))
    fps=cfg['video_analysis_fps'];videos={};masks={};mapping={}
    for stimulus in ['P1M','P1A','P1R','P2M','P2A','P2R']:
        name=links[links.stimulus==stimulus+'.avi'].FileName.iloc[0]
        p=root/'Ismini/data/ismini_original_data/Movies'/name;track(p)
        process=subprocess.run([ffmpeg,'-v','error','-i',str(p),'-vf',f'fps={fps},scale=320:180',
            '-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True)
        if process.returncode:raise ValueError('Video decoding failed')
        frames=np.frombuffer(process.stdout,np.uint8).reshape(-1,180,320,3).copy()
        videos[stimulus]=frames;masks[stimulus]=np.array([sky_mask(f) for f in frames])
        np.savez_compressed(folder/'video_cache'/(stimulus+'.npz'),rgb=frames,sky=masks[stimulus],fps=fps)
        mapping[stimulus]=name
    anchors=[];checks=[];summaries=[]
    def frame(stimulus,seconds):
        i=int(round(seconds*fps));return masks[stimulus][np.clip(i,0,len(masks[stimulus])-1)]
    candidates={}
    for route in ['P1','P2']:
        source=route+'M'
        for style in ['A','R']:
            target=route+style;pair=source+'_'+target
            usable=[]
            for time in cfg['transfer_train_seconds']:
                a=frame(source,time);scores=[]
                for shift in np.arange(-2,2.001,1/fps):
                    b=frame(target,time+shift);iou,dist=compare(a,b)
                    if iou is not None:scores.append((iou,float(shift),dist))
                if not scores:
                    anchors.append({'pair':pair,'source_s':time,'usable':False,'reason':'no reliable sky mask'});continue
                scores.sort(reverse=True);best=scores[0]
                alternative=max((s[0] for s in scores if abs(s[1]-best[1])>=1),default=best[0])
                distinct=best[0]>=.90 and best[0]-alternative>=.01 and abs(best[1])<2
                dx,dy=translation(a,frame(target,time+best[1]))
                anchors.append({'pair':pair,'source_s':time,'best_target_s':time+best[1],
                    'best_IoU':best[0],'boundary_p95_native_px':best[2]*6,
                    'separated_alternative_IoU':alternative,'ambiguity_margin':best[0]-alternative,
                    'usable':distinct,'dx_small_px':dx,'dy_small_px':dy})
                if distinct:usable.append((time,time+best[1],dx,dy))
            if len(usable)>=3:
                fit=stats.theilslopes([r[1] for r in usable],[r[0] for r in usable])
                slope=float(fit.slope);intercept=float(fit.intercept)
                constant=float(np.median([r[1]-r[0] for r in usable]))
                dx=float(np.median([r[2] for r in usable]));dy=float(np.median([r[3] for r in usable]))
                fitted=True
            else:slope=1.;intercept=0.;constant=0.;dx=dy=0.;fitted=False
            candidates[pair]={'slope':slope,'intercept':intercept,'dx_small_px':dx,'dy_small_px':dy,'fitted':fitted}
            for time in cfg['transfer_holdout_seconds']:
                a=frame(source,time)
                for model,tgt,x,y in [('identity',time,0,0),('constant_time',time+constant,0,0),
                    ('affine_time',intercept+slope*time,0,0),('affine_time_translation',intercept+slope*time,dx,dy)]:
                    b=frame(target,tgt)
                    shifted=ndimage.shift(a,(y,x),order=0,mode='constant',cval=0)
                    iou,dist=compare(shifted,b)
                    wrong=('P2' if route=='P1' else 'P1')+style
                    wrong_iou,_=compare(shifted,frame(wrong,tgt))
                    checks.append({'pair':pair,'model':model,'source_s':time,'mapped_target_s':tgt,
                        'sky_IoU':iou,'sky_boundary_p95_native_px':dist*6 if dist is not None else None,
                        'wrong_route_IoU':wrong_iou,'candidate_fitted':fitted,
                        'diagnostic_only':True})
            summaries.append({'pair':pair,'usable_train_anchors':len(usable),'time_slope':slope,
                'time_intercept_s':intercept,'constant_offset_s':constant,'dx_native_px':dx*6,'dy_native_px':dy*6,
                'temporal_transform_fitted':fitted,'status':'candidate_only_object_level_verification_required',
                'meaning':'skyline structure cannot independently certify all object boundaries or semantic equivalence'})
            print('Rendering transfer '+pair+' anchors '+str(len(usable)),flush=True)
    write_table(folder/'video_anchors',anchors)
    from ip8.analysis.event_gate_report import records
    write_table(folder/'heldout_correspondence',records(pd.DataFrame(checks)))
    write_table(folder/'candidate_transforms',summaries)
    write_json(folder/'method.json',{'video_files':mapping,'fps_diagnostic_only':fps,'analysis_size':[320,180],
        'fit_inputs':'movie frames only, no gaze/age/ability/recall data',
        'anchor_screen':{'sky_IoU_min':.90,'one_second_alternative_margin_min':.01,'search_s':[-2,2]},
        'candidates':candidates,'limitations':'Sky segmentation can be ambiguous or absent and ignores facade internal geometry. No global homography/nonrigid warp validated; failed simple mappings not forced.'})
    from ip8.visualization.phase4 import setup
    from matplotlib.patches import Polygon
    plt,save=setup(folder)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,summary in zip(axes.flat,summaries):
        pair=summary['pair']
        for model,color in [('identity','#3978a8'),('affine_time','#c16c36'),('affine_time_translation','#38916a')]:
            rows=[r for r in checks if r['pair']==pair and r['model']==model and r['sky_IoU'] is not None]
            ax.plot([r['source_s'] for r in rows],[r['sky_IoU'] for r in rows],'o-',label=model,color=color)
        ax.set(title=pair,xlabel='Held-out source movie time (s)',ylabel='Sky-mask IoU',ylim=(0,1));ax.legend(fontsize=7)
    fig.suptitle('Video-only transfer diagnostics: high sky overlap is not all-object validation');save(fig,'01_heldout_correspondence')
    for route in ['P1','P2']:
        fig,axes=plt.subplots(3,3,figsize=(13,8))
        for i,time in enumerate([20,50,80]):
            objects=definitions[route+'M'];polygons=[]
            for o in objects:
                poly,on=polygon_at(o,np.array([time*1e6]))
                if on[0]:
                    p=poly[0];area=abs(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1)))
                    polygons.append((area,o['name'],p))
            polygons=sorted(polygons,reverse=True)[:3]
            for j,style in enumerate(['M','A','R']):
                name=route+style;c={'slope':1.,'intercept':0.,'dx_small_px':0.,'dy_small_px':0.} if style=='M' else candidates[route+'M_'+name]
                target_time=c['intercept']+c['slope']*time
                idx=np.clip(int(round(target_time*fps)),0,len(videos[name])-1)
                ax=axes[i,j];ax.imshow(videos[name][idx])
                for area,label,p in polygons:
                    points=p/6+np.array([c['dx_small_px'],c['dy_small_px']])
                    ax.add_patch(Polygon(points,fill=False,edgecolor='#ff30ff',lw=1))
                    x,y=points.mean(axis=0);ax.text(np.clip(x,5,280),np.clip(y,8,170),label,color='yellow',fontsize=6)
                ax.set(title=f'{name}: source {time}s -> {target_time:.2f}s',xlim=(0,320),ylim=(180,0));ax.axis('off')
        fig.suptitle(route+': candidate annotation transfer, not admitted A/R measurements');save(fig,route+'_candidate_transfer')
    return summaries
