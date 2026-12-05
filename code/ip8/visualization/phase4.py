"""Exactly parallel descriptive figures, plus direct version comparisons."""
import os
import numpy as np


def setup(folder):
    os.environ.setdefault('MPLCONFIGDIR',str(folder.parent/'.matplotlib_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target=folder/'figures';target.mkdir(exist_ok=True)
    def save(fig,name):
        if name=='07_temporal_support':fig.subplots_adjust(left=.12,right=.87,bottom=.15,top=.83,wspace=.6)
        else:fig.tight_layout()
        for suffix in ['png','svg','pdf']:fig.savefig(target/(name+'.'+suffix),dpi=150,bbox_inches='tight')
        plt.close(fig)
    return plt,save


COLORS={'Younger':'#3978a8','Older':'#c16c36'}


def version_figures(folder,name,rows,data,cfg):
    plt,save=setup(folder);selected=[r for r in rows if r['eligible']];ps=data['person_styles'];people=[p for p in data['participants'] if p['has_eligible_episode']]
    groups=[(a,c) for c in ['A','M','R'] for a in ['Younger','Older']];labels=[c+'\n'+a for a,c in groups]
    fig,ax=plt.subplots(figsize=(10,4))
    vals=[]
    for a,c in groups:
        full=[r for r in rows if r['age_group']==a and r['condition']==c];part=[r for r in full if r['eligible']]
        vals.append(100*len(part)/len(full))
    ax.bar(range(6),vals,color=[COLORS[a] for a,c in groups]);ax.set_xticks(range(6),labels)
    for i,v in enumerate(vals):ax.text(i,v+1,f'{v:.1f}%',ha='center')
    ax.set(ylim=(0,110),ylabel='Eligible / captured episodes (%)',title=f'{name}: eligibility, not deletion from the registry');save(fig,'01_coverage')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,field,edges in zip(axes,['MRT40','VSM24'],[np.arange(-.5,44,4),np.arange(-24.5,28,4)]):
        for age in COLORS:
            values=[p[field] for p in people if p['age_group']==age]
            ax.hist(values,bins=edges,histtype='step',lw=2,color=COLORS[age],label=f'{age} n={len(values)}')
        ax.set(xlabel=field+' supplied points',ylabel='Unique eligible participants',title=name);ax.legend(fontsize=8)
    save(fig,'02_ability_distributions')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,field in zip(axes.flat,['Gender','SleepHours','EducationalLevel','NewLanguageLearning','MemoryTraining','LanguagesSpoken']):
        levels=sorted({p[field] for p in data['participants']})
        for j,age in enumerate(COLORS):
            part=[p for p in people if p['age_group']==age]
            heights=[sum(p[field]==v for p in part)/len(part)*100 if part else 0 for v in levels]
            ax.bar(np.arange(len(levels))+(j-.5)*.35,heights,.35,color=COLORS[age],label=age)
        ax.set_xticks(range(len(levels)),levels);ax.set(title=field,ylabel='Eligible people within age group (%)',ylim=(0,100))
    axes[0,0].legend(fontsize=8);fig.suptitle(name+': recorded demographic levels; sleep/education codes not relabelled as physical units');save(fig,'03_demographic_composition')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,field in zip(axes,cfg['features']):
        distributions=[[r[field] for r in selected if r['age_group']==a and r['condition']==c] for a,c in groups]
        ax.boxplot(distributions,tick_labels=labels,showfliers=False)
        for i,((age,style),v) in enumerate(zip(groups,distributions),1):ax.scatter(i+np.linspace(-.12,.12,len(v)),v,s=8,alpha=.5,color=COLORS[age])
        ax.set(title=field,ylabel='Candidate feature value',ylim=(0,np.sqrt(.5) if field=='rms_spatial_dispersion' else 1))
    fig.suptitle(name+': eligible episode distributions; repeated episodes are not independent people');save(fig,'04_feature_distributions')
    fig,axes=plt.subplots(4,3,figsize=(12,13))
    for i,(feature,score) in enumerate((f,s) for f in cfg['features'] for s in ['MRT40','VSM24']):
        for j,style in enumerate(['A','M','R']):
            ax=axes[i,j]
            for age in COLORS:
                part=[r for r in ps if r['eligible_routes'] and r['age_group']==age and r['condition']==style]
                ax.scatter([r[score] for r in part],[r[feature] for r in part],s=17,alpha=.65,color=COLORS[age],label=age)
            ax.set(xlabel=score,ylabel=feature,title=style,xlim=(0,40) if score=='MRT40' else (-24,24),ylim=(0,np.sqrt(.5) if feature=='rms_spatial_dispersion' else 1))
    axes[0,0].legend(fontsize=7);fig.suptitle(name+': descriptive feature/ability plots; one route-mean per person/style, no fitted effects');save(fig,'05_feature_ability_relationships')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,field in zip(axes,cfg['features']):
        for ok,color,label in [(False,'#aaa','Unsupported, retained'),(True,'#3978a8','Eligible')]:
            part=[r for r in rows if r['eligible']==ok];ax.scatter([r['overall_support_percent'] for r in part],[r[field] for r in part],s=10,color=color,label=label,alpha=.6)
        ax.set(xlim=(0,100),ylim=(0,np.sqrt(.5) if field=='rms_spatial_dispersion' else 1),xlabel='Fused on-display supported time (%)',ylabel=field)
    axes[0].legend(fontsize=8);fig.suptitle(name+': all 483 candidate values; eligibility flag is explicit');save(fig,'06_features_vs_support')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,scope in zip(axes,['All captured','Eligible only']):
        matrix=[]
        for age,style in groups:
            part=[r for r in rows if r['age_group']==age and r['condition']==style and (scope=='All captured' or r['eligible'])]
            keys={r['media_interval_id'] for r in part}
            # Same diagnostics and bin definitions for each version.
            b=data['bins'];matrix.append([np.median([r['support_percent'] for r in b if r['media_interval_id'] in keys and r['temporal_bin']==i]) if keys else np.nan for i in range(1,11)])
        im=ax.imshow(matrix,vmin=0,vmax=100,aspect='auto',cmap='viridis');ax.set_yticks(range(6),[a+' '+c for a,c in groups]);ax.set_xticks(range(10),range(1,11));ax.set(xlabel='Temporal bin',title=scope)
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Median bin supported time (%)',fraction=.025);fig.suptitle(name+': temporal-support medians');save(fig,'07_temporal_support')
    fig,ax=plt.subplots(figsize=(7,4))
    for age in COLORS:
        p=[r for r in people if r['age_group']==age];ax.hist([float(r['Expertise']) for r in p],bins=np.arange(0,32,2),histtype='step',color=COLORS[age],lw=2,label=age)
    ax.set(xlabel='Expertise, supplied index (weighting not independently reconstructed)',ylabel='Unique eligible participants',title=name);ax.legend();save(fig,'08_expertise_distribution')


def comparison_figures(folder,versions,comparison,cfg):
    plt,save=setup(folder)
    groups=[(a,c) for c in ['A','M','R'] for a in COLORS];labels=[c+'\n'+a for a,c in groups]
    fig,ax=plt.subplots(figsize=(12,5))
    for j,(processing,threshold) in enumerate([(p,t) for p in ['Strict','Flexible'] for t in ['Strict','Flexible']]):
        vals=[next(r['eligible_episodes'] for r in comparison['factorial'] if r['age_group']==a and r['condition']==c and r['validity_processing']==processing and r['threshold_policy']==threshold) for a,c in groups]
        ax.bar(np.arange(6)+(j-1.5)*.19,vals,.19,label=f'{processing} mask / {threshold} thresholds')
    ax.set_xticks(range(6),labels);ax.set(ylabel='Eligible episodes',title='Factorial separation of validity mask and coverage thresholds');ax.legend(fontsize=8);save(fig,'01_factorial_coverage')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,field in zip(axes,cfg['features']):
        for common,color,label in [(False,'#aaa','Other retained episodes'),(True,'#3978a8','Common eligible')]:
            part=[r for r in comparison['paired'] if r['feature']==field and r['common_eligible']==common]
            ax.scatter([r['strict_value'] for r in part],[r['code01_value'] for r in part],s=10,alpha=.5,color=color,label=label)
        limit=np.sqrt(.5) if field=='rms_spatial_dispersion' else 1;ax.plot([0,limit],[0,limit],ls='--',color='gray');ax.set(xlabel='Code 0',ylabel='Code 0+1',title=field,xlim=(0,limit),ylim=(0,limit))
    axes[0].legend(fontsize=7);save(fig,'02_paired_processing')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,score,bins in zip(axes,['MRT40','VSM24'],[np.arange(-.5,44,4),np.arange(-24.5,28,4)]):
        for state,color in [('both','#3978a8'),('flexible_only','#c16c36'),('neither','#aaa')]:
            values=[p[score] for p in comparison['membership'] if p['participant_membership']==state]
            ax.hist(values,bins=bins,histtype='step',lw=2,color=color,label=f'{state} n={len(values)}')
        ax.set(xlabel=score,ylabel='Unique participants',title='Composition, not repeated episode counts');ax.legend(fontsize=8)
    save(fig,'03_score_composition')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,field in zip(axes,cfg['features']):
        part=[next(r for r in comparison['decomposition'] if r['age_group']==a and r['condition']==c and r['feature']==field) for a,c in groups]
        ax.bar(np.arange(6)-.18,[r['processing_first_delta'] for r in part],.36,label='Mask change on Strict set')
        ax.bar(np.arange(6)+.18,[r['composition_after_processing_delta'] for r in part],.36,label='Set change at fixed code01')
        ax.set_xticks(range(6),labels);ax.set(ylabel='Difference in episode mean',title=field);ax.axhline(0,color='gray',lw=.7)
    axes[0].legend(fontsize=7);fig.suptitle('Arithmetic processing-first decomposition; not causal attribution');save(fig,'04_version_mean_decomposition')
