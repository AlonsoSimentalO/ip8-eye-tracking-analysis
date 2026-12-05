"""Read-only Matplotlib player for verified Ismini examples and approximate movie timing."""
from pathlib import Path
import json
import subprocess
import time
import numpy as np
import pandas as pd
from PIL import Image
from ip8.io.tables import load_json, write_json
from ip8.provenance.store import new_run, finish_run, fingerprint
from ip8.studies import Study
from ip8.features.episodes import learning_arrays
from ip8.features.spatial import fuse, support_weights, spatial_values

METRICS = ['Gaze trail', 'RMS (rolling)', 'Grid entropy (cumulative)', 'Temporal RMS change', 'Fixation duration']


def cumulative_occupancy(data, seconds):
    """Accumulate supported time up to the cursor, clipping the boundary sample."""
    t=data['t'];xy=data['xy']
    duration=np.maximum(0,np.minimum(data['weights']/1e6,seconds-t))
    selected=data['mask'] & (duration>0)
    h,_,_=np.histogram2d(xy[selected,1],xy[selected,0],bins=4,range=[[0,1],[0,1]],weights=duration[selected])
    p=h/h.sum() if h.sum()>0 else np.zeros_like(h)
    positive=p[p>0]
    entropy=float(-np.sum(positive*np.log2(positive))/4) if len(positive) else None
    return h,p,entropy


def prepare(root, output):
    out = new_run(root, 'ismini', 'gaze-player-prepare', output)
    try:
        source = root/'runs/2026-11-19_ismini_rq1_consolidation_v2'
        selected = pd.read_parquet(source/'selection/selected_episodes.parquet')
        links = pd.read_parquet(source/'imagery/selected_image_correspondence.parquet')
        temporal = root/'runs/2026-11-18_ismini_rq1_phase5_temporal_v2'
        fixation = root/'runs/2026-11-19_ismini_rq1_phase5_v3_models'
        bins = pd.read_parquet(temporal/'bin_views_all.parquet')
        events = pd.read_parquet(fixation/'generation/events_all.parquet')
        registries = {v: pd.read_parquet(source/v/'all_episode_metric_registry.parquet').set_index('media_interval_id') for v in ['Strict','Flexible']}
        inputs = {}
        def track(p): inputs[str(p.relative_to(root))] = fingerprint(p)
        for p in [source/'selection/selected_episodes.parquet', source/'imagery/selected_image_correspondence.parquet', temporal/'bin_views_all.parquet', fixation/'generation/events_all.parquet']:
            track(p)
        tools = load_json(root/'configs/tools.local.json')
        ffmpeg = str(Path(tools['ffprobe']).with_name('ffmpeg.exe'))
        movies = {}
        for name, group in links.groupby('FileName'):
            row = group.iloc[0]
            path = root/'Ismini/data/ismini_original_data/Movies'/name
            track(path)
            folder = out/'frames'/Path(name).stem
            folder.mkdir(parents=True)
            # A disk cache is deliberately a display derivative; gaze remains at native rate.
            crop = f"crop={int(row.viewport_width_px)}:{int(row.viewport_height_px)}:{int(row.crop_left_px)}:{int(row.crop_top_px)}"
            subprocess.run([ffmpeg, '-hide_banner','-loglevel','error','-i',str(path),'-vf',crop+',fps=10,scale=640:360',
                            '-q:v','3',str(folder/'%05d.jpg')],check=True,capture_output=True)
            count = len(list(folder.glob('*.jpg')))
            if count < 2: raise ValueError('Video cache is empty')
            movies[name] = {'folder': str(folder.relative_to(out)), 'frames': count, 'display_fps': 10,
                            'source_duration_s': float(row.source_duration_s)}
            print('Prepared movie display cache: '+str(group.stimulus.iloc[0]),flush=True)
        manifest = {'cases': [], 'movies': movies, 'alignment': 'Approximate metadata-based 1x playback; no independently verified frame sync.',
                    'display_cache': '640x360 JPEG at 10 fps; original videos/gaze unchanged; no gaze subsampling.'}
        (out/'data').mkdir()
        for episode, record, data in learning_arrays(Study(root,'ismini'), selected.to_dict('records'), track):
            key = episode['media_interval_id']; t = data['recording_time_us']
            weights,_ = support_weights(t,episode['start_us'],episode['stop_us'])
            link = links[links.media_interval_id==key].iloc[0]
            for version,maxval in [('Strict',0),('Flexible',1)]:
                xy,_,mask,_,_ = fuse(data,record.geometry,maxval)
                stored = registries[version].loc[key]
                actual = spatial_values(xy,mask,weights)
                for metric,value in actual.items():
                    if abs(value-stored[metric])>1e-9: raise ValueError('Frozen metric mismatch')
                b = bins[(bins.media_interval_id==key)&(bins.version==version)&(bins.bins==10)].sort_values('bin')
                ev = events[(events.media_interval_id==key)&(events.version==version)]
                centers = [np.average(xy[int(r.start):int(r.stop)],axis=0,weights=weights[int(r.start):int(r.stop)]) for r in ev.itertuples()]
                file = 'data/'+key+'_'+version+'.npz'
                np.savez_compressed(out/file, t=(t-episode['start_us'])/1e6, xy=xy,mask=mask,weights=weights,
                    bin_rms=b.rms.to_numpy(),bin_support=b.support_percent.to_numpy(),
                    event_start=(ev.start_time_us.to_numpy()-episode['start_us'])/1e6,
                    event_stop=(ev.last_sample_time_us.to_numpy()-episode['start_us'])/1e6,
                    event_duration=ev.duration_ms.to_numpy(),event_censored=ev.censored.to_numpy(),event_xy=np.asarray(centers))
                manifest['cases'].append({'person':episode['person_alias'],'age':episode['age_group'],
                    'condition':episode['condition'],'version':version,'file':file,'movie':link.FileName,
                    'episode':key,'recording':record.alias,'duration':(episode['stop_us']-episode['start_us'])/1e6,
                    'global_rms':float(stored.rms_spatial_dispersion),'entropy':float(stored.normalized_grid_entropy),
                    'temporal_change':float(stored.temporal_rms_change),'mean_fixation_ms':float(stored.mean_fixation_duration_ms)})
        if not all(fingerprint(root/n)==v for n,v in inputs.items()): raise ValueError('Input changed')
        write_json(out/'player.json',manifest);write_json(out/'source_manifest.json',inputs)
        preview(out)
        (out/'README.md').write_text('''# Ismini interactive gaze player

Matplotlib/Tk player for C0016 (Older) and C0064 (Younger), route P1,
Abstract/Mixed/Realistic, Strict/Flexible. Original data and statistical results
remain unchanged. No models or RQ2 analysis.

Launch from the project root:

```powershell
.venv/Scripts/python.exe -B -m ip8 gaze-player --from-run runs/2026-11-19_ismini_gaze_player_v1
```

Use participant, condition, policy and metric selectors; Play/Pause, time seek,
speed, window duration and alpha controls. The sidebar reports frozen whole-episode
values. Rolling RMS/entropy are descriptive recent-window measurements, not the
original episode metrics or new statistical outcomes. Empty windows remain undefined.
Temporal RMS uses the original ten bins and early/late change, with a time cursor.
Fixation view shows the active candidate event center/duration; gray indicates a
boundary-censored event. Centers are source-gaze display derivatives, not Tobii
exported fixation points. Gaze is never interpolated across missing observations.

Alignment is approximate: source identity and metadata crop are verified, but
per-frame display synchronization/calibration is not. Elapsed recording time maps
to movie time at assumed 1x playback. No endpoint rescaling is applied to force a
match. Frames beyond available movie duration hold the last frame and are labeled.
The player displays a 10-fps 640x360 JPEG cache for responsiveness; original AVI
files and all native gaze rows remain intact. Display-cache precision is not sensor
timing accuracy. Translucent recent-window overlays describe screen locations,
not object tracking or semantic attention; a moving window can span changing scenes.

Data/metadata are read-only during playback. Close the window to exit. `previews/`
contains headless smoke-test images for every metric. Preparation preserves source
fingerprints and checks frozen global values. `player.json` stores exact episode,
recording and movie linkage. See the consolidated RQ1 report for scientific limits.
''',encoding='utf-8')
        finish_run(out,{'cases':len(manifest['cases']),'movies':len(movies),'new_models':0,'source_integrity':True})
        return out
    except Exception as exc:
        finish_run(out,{'error':str(exc)},'failed');raise


def render(fig, run, case, data, seconds, metric, window, alpha):
    fig.clear(); ax=fig.add_subplot(121); side=fig.add_subplot(122)
    movie=load_json(run/'player.json')['movies'][case['movie']]
    index=min(movie['frames'],max(1,int(seconds*movie['display_fps'])+1))
    with Image.open(run/movie['folder']/f'{index:05d}.jpg') as im:
        ax.imshow(np.asarray(im),extent=[0,1,1,0],aspect='auto')
    t=data['t']; recent=(t>=max(0,seconds-window))&(t<=seconds)&data['mask']
    xy=data['xy']; weights=data['weights']
    cumulative = metric=='Grid entropy (cumulative)'
    if cumulative:
        h,p,entropy=cumulative_occupancy(data,seconds)
        full,_,_=cumulative_occupancy(data,case['duration'])
        image=ax.imshow(h,extent=[0,1,1,0],origin='upper',cmap='coolwarm',
                        alpha=np.where(h>0,alpha,0),aspect='auto',vmin=0,vmax=max(float(full.max()),1e-9))
        for row in range(4):
            for col in range(4):
                ax.text((col+.5)/4,(row+.5)/4,f'{h[row,col]:.1f}s\n{p[row,col]:.1%}',
                        ha='center',va='center',fontsize=8,color='white',
                        bbox={'facecolor':'black','alpha':.35,'edgecolor':'none'})
        fig.colorbar(image,ax=ax,fraction=.046,pad=.04,label='Accumulated gaze time (s); fixed episode scale')
    elif metric=='RMS (rolling)' and recent.any():
        from matplotlib.patches import Circle
        center=np.average(xy[recent],axis=0,weights=weights[recent]); value=spatial_values(xy,recent,weights)['rms_spatial_dispersion']
        ax.add_patch(Circle(center,value,facecolor='cyan',edgecolor='cyan',alpha=alpha))
        ax.scatter(*center,c='white',marker='+',s=90)
    elif metric=='Fixation duration':
        active=np.flatnonzero((data['event_start']<=seconds)&(data['event_stop']>=seconds))
        for i in active:
            p=data['event_xy'][i]; duration=data['event_duration'][i]
            ax.scatter(*p,s=duration*.5,c='gray' if data['event_censored'][i] else 'yellow',alpha=alpha,edgecolors='black')
            ax.text(.02,.98,f"Candidate {duration:.1f} ms"+(' (censored)' if data['event_censored'][i] else ''),transform=ax.transAxes,va='top',color='white',bbox={'facecolor':'black','alpha':.6})
    else:
        ax.scatter(xy[recent,0],xy[recent,1],s=8,c='cyan',alpha=alpha)
    latest=np.flatnonzero((t<=seconds)&(t>=seconds-.05)&data['mask'])
    if len(latest): ax.scatter(*xy[latest[-1]],c='red',edgecolors='white',s=55)
    ax.set(xlim=(0,1),ylim=(1,0),xlabel='Normalized screen x',ylabel='Normalized screen y',
           title=f"{case['age']} {case['person']} | {case['condition']} | {case['version']}\n{seconds:.2f} s | approximate alignment")
    ax.set_aspect(9/16)
    if metric=='Temporal RMS change':
        x=(np.arange(10)+.5)*case['duration']/10
        side.plot(x,data['bin_rms'],'-o');side.axvline(seconds,c='red')
        side.axvspan(0,.3*case['duration'],alpha=.1,color='blue');side.axvspan(.7*case['duration'],case['duration'],alpha=.1,color='orange')
        side.set(xlabel='Episode time (s)',ylabel='Local RMS',title=f"Frozen temporal change: {case['temporal_change']:+.4f}")
    else:
        side.axis('off')
        values=spatial_values(xy,recent,weights) if recent.any() else {}
        description=(f"Accumulation: episode start to {seconds:.2f} s\nSupported gaze time: {h.sum():.2f} s\n"
            f"Cumulative entropy: {entropy:.4f}\n" if entropy is not None else
            "No supported gaze time accumulated yet.\n") if cumulative else (
            f"Recent window: {window:.2f} s\nSupported rows: {recent.sum():,}\n"
            f"Rolling RMS: {values.get('rms_spatial_dispersion')}\nRolling entropy: {values.get('normalized_grid_entropy')}\n")
        side.text(.02,.95,f"{metric}\n\n"+description+"\n"+
            f"Frozen whole-episode values\nGlobal RMS: {case['global_rms']:.4f}\nEntropy: {case['entropy']:.4f}\n"
            f"Temporal change: {case['temporal_change']:+.4f}\nMean complete fixation: {case['mean_fixation_ms']:.1f} ms\n\n"+
            ("Blue = less cumulative time; red = more.\nUnvisited cells are transparent.\nWindow control does not affect this view.\nScale fixed to the episode's hottest cell.\n\n" if cumulative else "Rolling values are visualization derivatives.\n")+
            "They do not replace the frozen metrics.\n"
            "Missing gaze is not interpolated.\nFrame sync and calibration are unverified."+
            ('\nMovie ended: holding final cached frame.' if seconds>=movie['source_duration_s'] else ''),va='top',fontsize=10)
    fig.tight_layout()


def preview(run):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    manifest=load_json(run/'player.json'); case=manifest['cases'][0]
    with np.load(run/case['file']) as z: data={k:z[k] for k in z.files}
    target=run/'previews';target.mkdir(exist_ok=True)
    for i,metric in enumerate(METRICS):
        fig=Figure(figsize=(13,6));render(fig,run,case,data,case['duration']/2,metric,1.,.5)
        fig.savefig(target/f'{i:02d}.png',dpi=110)


def launch(run, smoke=False):
    import tkinter as tk
    from tkinter import ttk
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    manifest=load_json(run/'player.json'); cases=manifest['cases']
    app=tk.Tk();app.title('IP8 Ismini gaze player | approximate alignment');app.geometry('1450x850')
    controls=ttk.Frame(app);controls.pack(fill='x')
    selectors={}; state={'playing':False,'seconds':0.,'last':time.perf_counter(),'case':None}
    for label,values in [('person',sorted({c['person'] for c in cases})),('condition',['A','M','R']),('version',['Strict','Flexible']),('metric',METRICS)]:
        ttk.Label(controls,text=label.title()).pack(side='left',padx=4)
        var=tk.StringVar(value=values[0]);selectors[label]=var
        box=ttk.Combobox(controls,textvariable=var,values=values,state='readonly',width=24 if label=='metric' else 10);box.pack(side='left')
        box.bind('<<ComboboxSelected>>',lambda e: refresh())
    fig=Figure(figsize=(13,6));canvas=FigureCanvasTkAgg(fig,master=app);canvas.get_tk_widget().pack(fill='both',expand=True)
    bottom=ttk.Frame(app);bottom.pack(fill='x')
    def toggle(): state.update(playing=not state['playing'],last=time.perf_counter())
    ttk.Button(bottom,text='Play / Pause',command=toggle).pack(side='left')
    speed=tk.DoubleVar(value=1.);alpha=tk.DoubleVar(value=.5);window=tk.DoubleVar(value=1.)
    for name,var,low,high in [('Speed',speed,.25,2.),('Alpha',alpha,.05,1.),('Window (s)',window,.1,5.)]:
        ttk.Label(bottom,text=name).pack(side='left');tk.Scale(bottom,variable=var,from_=low,to=high,resolution=.05,orient='horizontal',length=170,command=lambda x:refresh()).pack(side='left')
    timeline=tk.Scale(app,from_=0,to=90,resolution=.1,orient='horizontal',label='Episode time (s)');timeline.pack(fill='x')
    def seek(value): state['seconds']=float(value);refresh()
    timeline.configure(command=seek)
    def refresh():
        case=next(c for c in cases if all(c[k]==selectors[k].get() for k in ['person','condition','version']))
        if state['case']!=case['file']:
            with np.load(run/case['file']) as z: state['data']={k:z[k] for k in z.files}
            state.update(case=case['file'],seconds=0.,playing=False)
            timeline.configure(to=case['duration']);timeline.set(0)
        render(fig,run,case,state['data'],state['seconds'],selectors['metric'].get(),window.get(),alpha.get());canvas.draw_idle()
    def tick():
        now=time.perf_counter()
        if state['playing']:
            state['seconds']=min(float(timeline.cget('to')),state['seconds']+(now-state['last'])*speed.get())
            timeline.set(state['seconds'])
            if state['seconds']>=float(timeline.cget('to')):state['playing']=False
        state['last']=now;app.after(100,tick)
    errors=[]
    app.report_callback_exception=lambda kind,value,tb: errors.append(str(value))
    def exercise():
        for metric in METRICS:
            selectors['metric'].set(metric);state['seconds']=20.;refresh();canvas.draw()
        for name in ['person','condition','version']:
            options={'person':sorted({c['person'] for c in cases}),'condition':['A','M','R'],'version':['Strict','Flexible']}[name]
            selectors[name].set(options[-1]);refresh();canvas.draw()
        app.destroy()
    refresh();tick()
    if smoke:app.after(200,exercise)
    app.mainloop()
    if errors:raise RuntimeError('GUI callbacks failed: '+str(errors))
    return {'GUI_smoke_passed':True,'metric_views_exercised':len(METRICS)} if smoke else None
