"""Matched temporal endpoint figures, retaining raw/valid and inferential distinctions."""
import numpy as np
from scipy import stats
from ip8.visualization.phase4 import setup,COLORS
from ip8.visualization.phase5 import forest


TERMS=['Older','Mixed','Realistic','MRT_z','VSM_z','Support_between_10pp','Support_within_10pp']


def figures(folder,version,result,bin_rows,cfg):
    tables,summary,fitted=result;plt,save=setup(folder);feature='temporal_rms_change'
    data=fitted[('M3_quality',feature)][5]
    fig,ax=plt.subplots(figsize=(10,4));coverage=[r for r in tables['model_coverage'] if r['model']=='M3_quality']
    ax.bar(range(6),[r['episodes'] for r in coverage],color=[COLORS[r['age_group']] for r in coverage])
    ax.set_xticks(range(6),[r['age_group']+'\n'+r['condition'] for r in coverage])
    for i,r in enumerate(coverage):ax.text(i,r['episodes']+.5,f"{r['episodes']} ep / {r['participants']} p",ha='center',fontsize=8)
    ax.set(ylabel='Eligible episodes',ylim=(0,85),title=f'{version}: temporal support; all 483 rows retained in registry');save(fig,'01_coverage')
    fig,ax=plt.subplots(figsize=(10,4))
    groups=[(a,c) for a in ['Younger','Older'] for c in ['A','M','R']]
    values=[[r[feature] for r in data if r['age_group']==a and r['condition']==c] for a,c in groups]
    ax.boxplot(values,tick_labels=[a+'\n'+c for a,c in groups],showfliers=False)
    for i,((age,c),vals) in enumerate(zip(groups,values),1):ax.scatter(np.linspace(i-.18,i+.18,len(vals)),sorted(vals),s=12,alpha=.6,color=COLORS[age])
    ax.axhline(0,color='gray',lw=.8);ax.set(ylabel='Late-minus-early mean local RMS',title=f'{version}: every eligible episode, descriptive repeated observations');save(fig,'02_endpoint_distribution')
    fig,ax=plt.subplots(figsize=(10,5));forest(ax,[r for r in tables['coefficients'] if r['model']=='M3_quality'],TERMS,f'{version}: primary temporal M3')
    save(fig,'03_primary_coefficients')
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,term in zip(axes,['Older','MRT_z','VSM_z']):
        rows=[r for r in tables['coefficients'] if r['term']==term and r['model'] in ['M1_design','M2_abilities','M3_quality']]
        for i,r in enumerate(rows):ax.errorbar(i,r['estimate'],yerr=[[r['estimate']-r['lower_95']],[r['upper_95']-r['estimate']]],fmt='o',capsize=3)
        ax.set_xticks(range(len(rows)),[r['model'].split('_')[0] for r in rows]);ax.axhline(0,color='gray',lw=.8);ax.set(title=term,ylabel='Native temporal-change units')
    fig.suptitle(f'{version}: design / ability / quality conditioning');save(fig,'04_model_sequence')
    fig,ax=plt.subplots(figsize=(10,4));terms=['Older_x_MRT','Older_x_VSM','Older_x_Mixed','Older_x_Realistic']
    forest(ax,[r for r in tables['coefficients'] if r['term'] in terms],terms,f'{version}: separate exploratory interaction specifications');save(fig,'05_interactions')
    fig,axes=plt.subplots(1,3,figsize=(13,4));res=[r for r in tables['residuals'] if r['model']=='M3_quality']
    for age in ['Younger','Older']:
        group=[r for r in res if r['age_group']==age]
        axes[0].scatter([r['conditional_fitted'] for r in group],[r['conditional_residual'] for r in group],s=12,color=COLORS[age],alpha=.6,label=age)
        axes[2].scatter([r['support_percent'] for r in group],[r['conditional_residual'] for r in group],s=12,color=COLORS[age],alpha=.6)
    theoretical,ordered=stats.probplot([r['standardized_residual'] for r in res],fit=False)
    axes[1].scatter(theoretical,ordered,s=10);axes[1].plot([-3,3],[-3,3],color='gray',lw=.8)
    axes[0].set(xlabel='Conditional fitted',ylabel='Conditional residual');axes[0].legend(fontsize=7)
    axes[1].set(xlabel='Normal theoretical quantile',ylabel='Standardized residual')
    axes[2].set(xlabel='Whole-episode support (%)',ylabel='Conditional residual')
    fig.suptitle(f'{version}: primary residual diagnostics, not prediction validation');save(fig,'06_residual_diagnostics')
    fig,ax=plt.subplots(figsize=(10,4))
    for i,term in enumerate(['Older','MRT_z','VSM_z','Realistic']):
        vals=sorted(r['change_in_full_SE'] for r in tables['primary_influence'] if r['term']==term and r['change_in_full_SE'] is not None)
        ax.scatter(np.linspace(i-.2,i+.2,len(vals)),vals,s=12)
    ax.set_xticks(range(4),['Older','MRT','VSM','Realistic']);ax.axhline(0,color='gray',lw=.8)
    ax.set(ylabel='Change / full model SE',title=f'{version}: every participant deletion, variance held fixed');save(fig,'07_influence')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for model,color,offset in [('M3_quality','#3978a8',-.2),('S_common_M3','#679b69',0),('S_window20_M3','#c16c36',.2)]:
        forest(axes[0],[r for r in tables['coefficients'] if r['model']==model],['Older','MRT_z','VSM_z'],'Declared valid-view sensitivities',color,offset,model)
    axes[0].set_ylim(2.6,-.6);axes[0].legend(fontsize=7)
    for model,color,offset in [('M3_quality','#3978a8',-.12),('S_raw_M3','#b05565',.12)]:
        forest(axes[1],[r for r in tables['coefficients'] if r['model']==model],['Older','MRT_z','VSM_z'],'Same cohort: raw measurement diagnostic',color,offset,model)
    axes[1].set_ylim(2.6,-.6);axes[1].legend(fontsize=7)
    fig.suptitle(version+': input/resolution sensitivity; no outcome-selected definition');save(fig,'08_sensitivities')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex=True,sharey=True)
    ids={r['media_interval_id'] for r in data}
    bins=[r for r in bin_rows if r['version']==version and r['bins']==10 and r['media_interval_id'] in ids]
    for ax,(age,style) in zip(axes.flat,groups):
        cases={r['media_interval_id'] for r in bins if r['age_group']==age and r['condition']==style}
        for id in sorted(cases):
            curve=sorted([r for r in bins if r['media_interval_id']==id],key=lambda r:r['bin'])
            ax.plot([(r['bin']-.5)/10 for r in curve],[r['rms'] if r['rms'] is not None else np.nan for r in curve],lw=.6,alpha=.35,color=COLORS[age])
        ax.set(title=age+' '+style,xlabel='Relative route time',ylabel='Local-bin RMS')
    fig.suptitle(f'{version}: all primary-eligible episode trajectories, no semantic alignment');save(fig,'09_trajectories')
    fig,axes=plt.subplots(1,2,figsize=(11,4));people={r['person_alias']:r for r in data}
    for ax,field in zip(axes,['MRT40','VSM24']):
        for age in ['Younger','Older']:
            vals=[float(r[field]) for r in people.values() if r['age_group']==age]
            ax.hist(vals,bins=10,alpha=.5,label=age,color=COLORS[age])
        ax.set(xlabel=field,ylabel='Unique eligible people');ax.legend()
    fig.suptitle(version+': ability composition, one observation/person');save(fig,'10_ability_composition')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    person_style=collections_person_style(data,feature)
    for i,ability in enumerate(['MRT40','VSM24']):
        for ax,style in zip(axes[i],['A','M','R']):
            for age in ['Younger','Older']:
                rows=[r for r in person_style if r['condition']==style and r['age_group']==age]
                ax.scatter([r[ability] for r in rows],[r[feature] for r in rows],s=16,color=COLORS[age],alpha=.7,label=age)
            ax.set(xlabel=ability,ylabel='Person/style temporal mean',title=style);ax.axhline(0,color='gray',lw=.6)
    axes[0,0].legend(fontsize=7);fig.suptitle(version+': descriptive person/style relationships, no fitted trend');save(fig,'11_ability_relationships')


def collections_person_style(rows,feature):
    groups={}
    for r in rows:groups.setdefault((r['person_alias'],r['condition']),[]).append(r)
    return [{**g[0],feature:float(np.mean([r[feature] for r in g]))} for g in groups.values()]


def compare_figures(folder,results,compared,cfg):
    plt,save=setup(folder)
    for model,name,title in [('M3_quality','01_primary_comparison','Primary ten-bin temporal endpoint'),
                             ('S_common_M3','02_common_set','Identical episode set, different analytical input views'),
                             ('S_window20_M3','03_twenty_bin_sensitivity','Twenty-bin sensitivity with declared support policy')]:
        fig,ax=plt.subplots(figsize=(11,5))
        for version,color,offset in [('Strict','#3978a8',-.12),('Flexible','#c16c36',.12)]:
            forest(ax,[r for r in results[version][0]['coefficients'] if r['model']==model],TERMS,title,color,offset,version)
        ax.set_ylim(len(TERMS)-.4,-.6);ax.legend();save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,version in zip(axes,cfg['versions']):
        for source,color,offset in [('primary','#3978a8',-.12),('cluster_OLS','#c16c36',.12)]:
            rows=[r for r in results[version][0]['coefficients'] if r['model']=='M3_quality'] if source=='primary' else results[version][0]['primary_cluster_OLS']
            forest(ax,rows,['Older','MRT_z','VSM_z'],version,color,offset,source)
        ax.set_ylim(2.6,-.6);ax.legend(fontsize=7)
    fig.suptitle('Primary-model estimator/covariance sensitivity');save(fig,'04_cluster_OLS_comparison')


def complete_figure_parity(source):
    """Render omitted baseline families from sealed tables, without model refits."""
    from pathlib import Path
    import pyarrow.parquet as pq
    source=Path(source)
    read=lambda version,name:pq.read_table(source/version/(name+'.parquet')).to_pylist()
    content={v:{name:read(v,name) for name in ['coefficients','residual_by_age_style','episode_registry']} for v in ['Strict','Flexible']}
    residual_max=max(r['residual_SD'] for d in content.values() for r in d['residual_by_age_style'] if r['model']=='M3_quality')
    subset_models=['M3_quality','S_common_M3','S_no_realistic_M3']
    coefficients=[r for d in content.values() for r in d['coefficients'] if r['model'] in subset_models and r['term'] in ['Older','MRT_z','VSM_z']]
    lower=min(r['lower_95'] for r in coefficients);upper=max(r['upper_95'] for r in coefficients);pad=(upper-lower)*.08
    produced=[]
    for version,data in content.items():
        plt,save=setup(source/version)
        rows=[r for r in data['residual_by_age_style'] if r['model']=='M3_quality']
        fig,ax=plt.subplots(figsize=(10,4))
        ax.bar(range(len(rows)),[r['residual_SD'] for r in rows],color=[COLORS[r['age_group']] for r in rows])
        ax.set_xticks(range(len(rows)),[r['age_group']+'\n'+r['condition'] for r in rows])
        ax.set(ylim=(0,residual_max*1.15),ylabel='Conditional residual SD (temporal-change units)',
               title=version+': primary M3 residual variance by age and rendering')
        save(fig,'12_residual_groups')
        selected={r['person_alias']:r for r in data['episode_registry'] if r['eligible']}
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,field in zip(axes,['MRT40','VSM24']):
            full=[float(r[field]) for r in data['episode_registry'] if r[field] is not None]
            for i,age in enumerate(['Younger','Older']):
                values=sorted(float(r[field]) for r in selected.values() if r['age_group']==age)
                ax.scatter(values,np.linspace(i-.2,i+.2,len(values)),s=16,color=COLORS[age])
            ax.set_yticks([0,1],['Younger','Older']);ax.set(xlabel=field+' supplied score',xlim=(min(full)-1,max(full)+1),title='One point per eligible participant')
        fig.suptitle(version+': ability overlap; same baseline display, no low/high split');save(fig,'13_ability_overlap')
        fig,ax=plt.subplots(figsize=(10,4))
        for model,color,offset in [('M3_quality','#3978a8',-.2),('S_common_M3','#679b69',0),('S_no_realistic_M3','#c16c36',.2)]:
            forest(ax,[r for r in data['coefficients'] if r['model']==model],['Older','MRT_z','VSM_z'],
                   version+': full, common-set and no-Realistic M3',color,offset,model)
        ax.set_ylim(2.6,-.6);ax.set_xlim(lower-pad,upper+pad);ax.legend(fontsize=8)
        save(fig,'14_subset_sensitivities')
        for name in ['12_residual_groups','13_ability_overlap','14_subset_sensitivities']:
            produced += [source/version/'figures'/(name+'.'+ext) for ext in ['png','svg','pdf']]
    plt,save=setup(source/'Comparison');fig,ax=plt.subplots(figsize=(12,4))
    terms=['Older_x_MRT','Older_x_VSM','Older_x_Mixed','Older_x_Realistic']
    for version,color,offset in [('Strict','#3978a8',-.12),('Flexible','#c16c36',.12)]:
        forest(ax,[r for r in content[version]['coefficients'] if r['term'] in terms],terms,
               'Separate exploratory interaction specifications: matched temporal views',color,offset,version)
    ax.set_ylim(3.6,-.6);ax.legend();save(fig,'05_interactions_comparison')
    produced += [source/'Comparison/figures'/('05_interactions_comparison.'+ext) for ext in ['png','svg','pdf']]
    return produced
