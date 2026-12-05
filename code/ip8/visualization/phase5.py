"""Matched, pointwise-uncertainty Phase 5 figures in original feature units."""
import numpy as np
from scipy import stats
from ip8.visualization.phase4 import setup, COLORS
from ip8.analysis.phase5_report import LABELS


def forest(ax, rows, terms, title, color='#3978a8', offset=0, label=None):
    by = {r['term']: r for r in rows}
    for i, term in enumerate(terms):
        if term not in by: continue
        r = by[term]
        ax.errorbar(r['estimate'], i+offset, xerr=[[r['estimate']-r['lower_95']], [r['upper_95']-r['estimate']]],
                    fmt='o', color=color, capsize=3, label=label if i == 0 else None)
    ax.axvline(0, color='gray', lw=.8)
    ax.set_yticks(range(len(terms)), [LABELS.get(t, t) for t in terms])
    ax.set(title=title, xlabel='Estimate and pointwise 95% interval (native feature units)')
    ax.invert_yaxis()


def figures(folder, version, tables, summary, fitted, cfg):
    plt, save = setup(folder)
    fig, ax = plt.subplots(figsize=(9,4))
    cover = [r for r in tables['model_coverage'] if r['model'] == 'M3_quality']
    ax.bar(range(6), [r['episodes'] for r in cover], color=[COLORS[r['age_group']] for r in cover])
    ax.set_xticks(range(6), [r['age_group']+'\n'+r['condition'] for r in cover])
    for i, r in enumerate(cover): ax.text(i, r['episodes']+.5, f"{r['episodes']} ep / {r['participants']} p", ha='center', fontsize=8)
    ax.set(ylabel='Eligible learning episodes', ylim=(0,85), title=f'{version}: model support, not independent sample count')
    save(fig, '01_model_coverage')
    terms = ['Older', 'Mixed', 'Realistic', 'MRT_z', 'VSM_z', 'Support_between_10pp', 'Support_within_10pp']
    fig, axes = plt.subplots(1,2,figsize=(15,5))
    for ax, feature in zip(axes, cfg['features']):
        rows = [r for r in tables['coefficients'] if r['model']=='M3_quality' and r['feature']==feature]
        forest(ax, rows, terms, LABELS[feature])
    fig.suptitle(f'{version}: primary M3 conditional associations'); save(fig, '02_primary_estimates')
    fig, axes = plt.subplots(2,3,figsize=(13,7))
    for i, feature in enumerate(cfg['features']):
        for ax, term in zip(axes[i], ['Older', 'MRT_z', 'VSM_z']):
            rows = [r for r in tables['coefficients'] if r['term']==term and r['feature']==feature and r['model'] in ['M1_design','M2_abilities','M3_quality']]
            for j, r in enumerate(rows):
                ax.errorbar(j, r['estimate'], yerr=[[r['estimate']-r['lower_95']],[r['upper_95']-r['estimate']]],fmt='o',capsize=3)
            ax.set_xticks(range(len(rows)),[r['model'].split('_')[0] for r in rows]); ax.axhline(0,color='gray',lw=.8)
            ax.set(title=LABELS.get(term,term), ylabel=LABELS[feature]+' units')
    fig.suptitle(f'{version}: successive conditioning changes the association estimand'); save(fig,'03_model_sequence')
    fig, axes = plt.subplots(1,2,figsize=(15,5))
    interactions = ['Older_x_MRT','Older_x_VSM','Older_x_Mixed','Older_x_Realistic']
    for ax, feature in zip(axes,cfg['features']):
        rows=[r for r in tables['coefficients'] if r['feature']==feature and r['term'] in interactions]
        forest(ax,rows,interactions,LABELS[feature])
    fig.suptitle(f'{version}: exploratory interactions from separate specified models'); save(fig,'04_interactions')
    fig, axes=plt.subplots(2,3,figsize=(13,8))
    for i,feature in enumerate(cfg['features']):
        rows=[r for r in tables['residuals'] if r['model']=='M3_quality' and r['feature']==feature]
        for age in ['Younger','Older']:
            group=[r for r in rows if r['age_group']==age]
            axes[i,0].scatter([r['conditional_fitted'] for r in group],[r['conditional_residual'] for r in group],s=10,alpha=.6,color=COLORS[age],label=age)
            axes[i,2].scatter([r['support_percent'] for r in group],[r['conditional_residual'] for r in group],s=10,alpha=.6,color=COLORS[age])
        q, ordered=stats.probplot([r['standardized_residual'] for r in rows],fit=False)
        axes[i,1].scatter(q,ordered,s=9); axes[i,1].plot([-3,3],[-3,3],color='gray',lw=.8)
        axes[i,0].set(xlabel='Conditional fitted',ylabel=LABELS[feature]+' residual')
        axes[i,1].set(xlabel='Normal theoretical quantile',ylabel='Standardized conditional residual')
        axes[i,2].set(xlabel='Observed support (%)',ylabel='Conditional residual')
        axes[i,0].axhline(0,color='gray',lw=.8); axes[i,2].axhline(0,color='gray',lw=.8)
    axes[0,0].legend();fig.suptitle(f'{version}: M3 residual diagnostics, in-sample only');save(fig,'05_residual_diagnostics')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,feature in zip(axes,cfg['features']):
        rows=[r for r in tables['residual_by_age_style'] if r['model']=='M3_quality' and r['feature']==feature]
        ax.bar(range(6),[r['residual_SD'] for r in rows],color=[COLORS[r['age_group']] for r in rows])
        ax.set_xticks(range(6),[r['age_group']+'\n'+r['condition'] for r in rows],fontsize=8)
        ax.set(ylabel='Conditional residual SD',title=LABELS[feature])
    fig.suptitle(f'{version}: residual variance heterogeneity');save(fig,'06_residual_groups')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,feature in zip(axes,cfg['features']):
        for i,term in enumerate(['Older','MRT_z','VSM_z','Realistic']):
            values=sorted([r['change_in_full_SE'] for r in tables['primary_influence'] if r['feature']==feature and r['term']==term and r['change_in_full_SE'] is not None])
            ax.scatter(np.linspace(i-.2,i+.2,len(values)),values,s=12)
        ax.axhline(0,color='gray',lw=.8);ax.set_xticks(range(4),['Older','MRT','VSM','Realistic'])
        ax.set(ylabel='Coefficient change / full model SE',title=LABELS[feature])
    fig.suptitle(f'{version}: every participant deletion, variance components held fixed');save(fig,'07_participant_influence')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    data=fitted[('M3_quality',cfg['features'][0])][5]
    people={r['person_alias']:r for r in data}
    for ax,field in zip(axes,['MRT40','VSM24']):
        for i,age in enumerate(['Younger','Older']):
            values=sorted(float(r[field]) for r in people.values() if r['age_group']==age)
            ax.scatter(values,np.linspace(i-.2,i+.2,len(values)),s=16,color=COLORS[age])
        ax.set_yticks([0,1],['Younger','Older']);ax.set(xlabel=field+' supplied score',title='One point per eligible participant')
    fig.suptitle(f'{version}: ability overlap, no low/high split');save(fig,'08_ability_overlap')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,feature in zip(axes,cfg['features']):
        for model,color,offset in [('M3_quality','#3978a8',-.2),('S_common_M3','#679b69',0),('S_no_realistic_M3','#c16c36',.2)]:
            records=[r for r in tables['coefficients'] if r['feature']==feature and r['model']==model]
            forest(ax,records,['Older','MRT_z','VSM_z'],LABELS[feature],color,offset,model)
        # Repeated forest calls invert the axis; reset explicitly.
        ax.set_ylim(2.6,-.6);ax.legend(fontsize=7)
    fig.suptitle(f'{version}: full, common-set and no-Realistic M3');save(fig,'09_subset_sensitivities')


def compare_figures(folder,results,compared,cfg):
    plt,save=setup(folder)
    fig,axes=plt.subplots(1,2,figsize=(15,5))
    terms=['Older','Mixed','Realistic','MRT_z','VSM_z','Support_between_10pp','Support_within_10pp']
    for ax,feature in zip(axes,cfg['features']):
        for version,color,offset in [('Strict','#3978a8',-.12),('Flexible','#c16c36',.12)]:
            records=[r for r in results[version][0]['coefficients'] if r['feature']==feature and r['model']=='M3_quality']
            forest(ax,records,terms,LABELS[feature],color,offset,version)
        ax.set_ylim(len(terms)-.4,-.6);ax.legend()
    fig.suptitle('Primary M3: overlapping selected cohorts, pointwise 95% intervals');save(fig,'01_primary_comparison')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,feature in zip(axes,cfg['features']):
        for version,color,offset in [('Strict','#3978a8',-.12),('Flexible','#c16c36',.12)]:
            records=[r for r in results[version][0]['coefficients'] if r['feature']==feature and r['model']=='S_common_M3']
            forest(ax,records,['Older','MRT_z','VSM_z'],LABELS[feature],color,offset,version)
        ax.set_ylim(2.6,-.6);ax.legend()
    fig.suptitle('Fixed 226-episode set: feature and support-processing sensitivity');save(fig,'02_common_set')
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for i,version in enumerate(cfg['versions']):
        for ax,feature in zip(axes[i],cfg['features']):
            for source,color,offset in [('mixed','#3978a8',-.12),('clusterOLS','#c16c36',.12)]:
                records=results[version][0]['primary_cluster_OLS'] if source=='clusterOLS' else [r for r in results[version][0]['coefficients'] if r['model']=='M3_quality']
                forest(ax,[r for r in records if r['feature']==feature],['Older','MRT_z','VSM_z'],version+': '+LABELS[feature],color,offset,source)
            ax.set_ylim(2.6,-.6);ax.legend(fontsize=8)
    fig.suptitle('Same-design estimator sensitivity: MixedLM vs participant-cluster OLS');save(fig,'03_cluster_robust_sensitivity')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    terms=['Older_x_MRT','Older_x_VSM','Older_x_Mixed','Older_x_Realistic']
    for ax,feature in zip(axes,cfg['features']):
        for version,color,offset in [('Strict','#3978a8',-.12),('Flexible','#c16c36',.12)]:
            records=[r for r in results[version][0]['coefficients'] if r['feature']==feature and r['term'] in terms]
            forest(ax,records,terms,LABELS[feature],color,offset,version)
        ax.set_ylim(3.6,-.6);ax.legend()
    fig.suptitle('Exploratory interactions: same specifications across policies');save(fig,'04_interactions_comparison')
