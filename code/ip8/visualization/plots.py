import os
from pathlib import Path


def availability(rows, output):
    output=Path(output);os.environ.setdefault('MPLCONFIGDIR',str(output.parent/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=sorted(rows,key=lambda r:(r['study'],r['any_code0_percent']));fig,ax=plt.subplots(figsize=(12,max(4,len(rows)*.13)))
    colors={'ismini':'#3978a8','tobias':'#c16c36','rebecca':'#58a379'}
    ax.barh(range(len(rows)),[r['any_code0_percent'] for r in rows],color=[colors[r['study']] for r in rows])
    ax.set_yticks(range(len(rows)),[r['study']+': '+r['recording_alias'] for r in rows],fontsize=6)
    ax.set(xlim=(0,100),xlabel='Any validity-0 finite gaze (% of native rows)',title='Descriptive shared quality view; all selected recordings retained')
    ax.invert_yaxis();fig.tight_layout()
    for suffix in ['.svg','.png','.pdf']:fig.savefig(output.with_suffix(suffix),bbox_inches='tight',dpi=150)
    plt.close(fig)


def timeline(rows, output):
    output=Path(output);os.environ.setdefault('MPLCONFIGDIR',str(output.parent/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'movie':'#3978a8','route_video':'#3978a8','visualization':'#3978a8','recognition':'#e49739','sequence':'#58a379','JRD':'#a37db7'}
    keys=list(dict.fromkeys(r['canonical_recording_key'] for r in rows));fig,ax=plt.subplots(figsize=(13,max(3,len(keys)*.25)))
    for i,key in enumerate(keys):
        for r in rows:
            if r['canonical_recording_key']==key:ax.barh(i,(r['stop_us']-r['start_us'])/60e6,left=r['start_us']/60e6,color=colors.get(r['activity_kind'],'#ccc'),height=.7)
    ax.set_yticks(range(len(keys)),[next(r['recording_alias'] for r in rows if r['canonical_recording_key']==k) for k in keys],fontsize=7)
    ax.set(xlabel='Native recording-relative time (min)',title='Verified interval envelopes; gray includes other/unknown capture; no inferred exposure')
    fig.tight_layout()
    for suffix in ['.svg','.png','.pdf']:fig.savefig(output.with_suffix(suffix),bbox_inches='tight',dpi=150)
    plt.close(fig)
