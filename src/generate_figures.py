"""Render Figures 1-5, Extended Data Figs. 1-4 and aggregate Source_Data.xlsx."""
import sys, os
sys.dont_write_bytecode=True
from plot_style import *
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.ticker import FixedLocator,NullLocator
from complete_record_and_meta import read, TASKS, run_secondary_and_sensitivity
from source_data import write_source_data, record, effect
PALE='#EAF1F5'
INK='#192C3D'
def _sci(v):
    m,e=f'{v:.2e}'.split('e')
    sign='−' if int(e)<0 else ''
    return f'{m} × 10$\\mathregular{{^{{{sign}{abs(int(e))}}}}}$'
def ci(x):
    return f"{x[0]:.2f} ({x[1]:.2f}–{x[2]:.2f})"

def forest(a,rows,positions,limit,left,right):
    """Point estimates and 95% CI on a shared log scale with text columns."""
    a.set_xscale('log')
    a.set_xlim(.65,2.4)
    a.set_ylim(-.68,limit)
    a.spines['left'].set_visible(False)
    a.set_yticks([])
    a.xaxis.set_major_locator(FixedLocator([.7,1.,1.5,2.2]))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xticklabels(['0.7','1.0','1.5','2.2'])
    a.set_xlabel('Hazard ratio',labelpad=5)
    a.axvline(1,ymin=.145 if len(rows)==7 else 0,color=GREY,ls=(0,(3,3)),lw=.85)
    tr=a.get_yaxis_transform()
    for (name,hr,lo,hi,color,kind),y in zip(rows,positions):
        if kind=='diamond':
            a.fill([lo,hr,hi,hr],[y,y+.27,y,y-.27],color=color,zorder=4)
        else:
            a.errorbar(hr,y,xerr=[[hr-lo],[hi-hr]],fmt='s' if kind=='square' else 'o',
                       markersize=4.8,elinewidth=1.1,capsize=2,color=color)
        weight='bold' if kind=='diamond' else 'normal'
        a.text(left,y,name,ha='left',va='center',transform=tr,fontsize=7.8,fontweight=weight)
        text = ci((hr,lo,hi))
        if kind=='square':
            text=next(v['Effect (95% CI)'] for v in read(RES/'secondary_and_sensitivity_results.json')['meta']['cohorts_cmpm']['cohort_estimates']['data']
                      if v['Cohort']==name.upper()).replace('-','–')
        a.text(right,y,text,ha='right',va='center',transform=tr,fontsize=7.7,fontweight=weight)
    a.text(right,limit+.12,'HR (95% CI)',transform=tr,ha='right',va='bottom',fontsize=8,fontweight='bold')

def _p_clause(p):
    s = str(p).strip()
    if s.startswith('<'):
        return 'P ' + s
    v = float(s.replace('−', '-'))
    return 'P < 0.001' if v < 0.001 else f'P = {v:.3f}'

def _endpoint(ax,panel,src,key,name):
    native=src['complete_record_cox'][key]
    val=native['e_value'][0]
    summary=next(r for r in native['model_summary'] if r['Model']=='Model 3')
    ref,exposed=native['table'][:2]
    assert ref['Variable']=='exposed_shock' and exposed['Level']=='1'
    p=exposed['Model 3 P-value']
    record(ax,panel,'Model 3',name,'HR',estimate=val['Effect'],low=val['CI_lower'],
           high=val['CI_upper'],p=p,n=summary['N'],events=summary['Events'])
    return val,summary,p


def fig3():
    src=read(RES/'secondary_and_sensitivity_results.json')
    fig=plt.figure(figsize=(7.21,8.05))
    local=pd.read_csv(RES/'table3_incident_multimorbidity_cox_logit.csv')
    for i,(win,letter,task,caption) in enumerate([('gt0','a',TASKS[1],'Onset after t0'),
                                                  ('ge0','b',TASKS[0],'Onset at or after t0')]):
        x0=.094+.50*i
        a=fig.add_axes([x0,.620,.363,.246])
        label(a,letter,-.224,1.34)
        a.set(xlim=(0,8.06),ylim=(0,40),xticks=[0,2,4,6,8],yticks=[0,10,20,30,40])
        a.set_ylabel('Cumulative CMPM incidence (%)')
        a.set_xlabel('Years from shock index (t0)' if win=='gt0' else 'Years from baseline (t−1)')
        a.set_axisbelow(True)
        a.yaxis.grid(color=PALE,lw=.7)
        val,summary,p_m3=_endpoint(a,letter,src,task,caption)
        w='t_gt_0' if win=='gt0' else 't_ge_0'
        l=local.query("design=='A_never' and outcome=='cmpm_broad_bin' and model=='Cox_Breslow' and window==@w").iloc[0]
        effect(a,letter,'Pair-clustered Cox',caption,l,ratio=True)
        excess=src['sensitivity']['excess']['cmpm_broad_bin_'+win]
        record(a,letter,'First-interval excess',caption,'Per 1,000 exposed',estimate=excess['estimate'],
               low=excess['low'],high=excess['high'],p=excess['p_value'],n=excess['n_people'],
               n_exp=excess['n_exposed'],pairs=excess['n_pairs'])
        assert summary['N']==excess['n_people']==sum(q['n'] for q in src['km'][win])
        assert summary['Events']==sum(q['events'] for q in src['km'][win])
        lines=[(1.37,f"{caption}   ({summary['N']:,} partners, {summary['Events']:,} events)",NAVY),
               (1.27,f"HR {val['Effect']:.3f} ({val['CI_lower']:.3f}–{val['CI_upper']:.3f}), {_p_clause(p_m3)}",INK),
               (1.18,f"Pair-robust HR {l.ratio:.3f}, P = {_sci(l.p_value)}",INK),
               (1.08,f"First-interval excess {excess['estimate']:+.1f} (95% CI {excess['low']:.1f}–{excess['high']:.1f}) per 1,000",NAVY)]
        for y,txt,col in lines:
            a.text(-.038,y,txt,transform=a.transAxes,ha='left',va='center',fontsize=7.9,color=col,
                   fontweight='bold' if y==1.37 else 'normal')
        a.text(-.21,-.32,'At risk',transform=a.transAxes,fontweight='bold',fontsize=8,ha='left')
        for j,(arm,col) in enumerate(zip(src['km'][win],[BLUE,RED])):
            k=pd.DataFrame(arm['points']).query("t <= 8").copy()
            k.loc[len(k)]=k.iloc[-1].copy()
            k.loc[len(k)-1,'t']=8.06
            group=['Control','Exposed'][j]
            for point in k.itertuples():
                record(a,letter,'Cumulative incidence',group,'%',level=caption,years=point.t,
                       estimate=point.inc,low=point.low,high=point.high,n=arm['n'],events=arm['events'])
            a.fill_between(k.t,k.low,k.high,step='post',alpha=.20,color=col,lw=0)
            a.step(k.t,k.inc,where='post',color=col,lw=1.7,ls='-' if j else (0,(4,1.5)))
            pos=-.435-.112*j
            a.text(-.075,pos,['Control','Exposed'][j],color=col,ha='right',va='center',fontsize=7.6,transform=a.transAxes)
            for tick,risk in zip([0,2,4,6,8],arm['risk']):
                a.text(tick,pos,f'{risk:,}',color=col,ha='center',va='center',fontsize=7.7,transform=a.get_xaxis_transform())
                record(a,letter,'At risk',group,level=caption,years=tick,n=risk)
    c=fig.add_axes([.194,.092,.135,.297])
    d=fig.add_axes([.694,.092,.135,.297])
    for ax,key in [(c,'c'),(d,'d')]:
        ax.patch.set_visible(False)
        label(ax,key,-1.34,1.09)
    m=read(RES/'secondary_and_sensitivity_results.json')['meta']['cohorts_cmpm']
    rows=[(q['Cohort'].replace('KLOSA','KLoSA'),q['HR'],q['CI_lower'],q['CI_upper'],BLUE,'square')
          for q in m['cohort_estimates']['data']]
    pooled=m['table']['data'][-1]
    rows.append(('Pooled',pooled['Estimate'],pooled['CI_lower'],pooled['CI_upper'],NAVY,'diamond'))
    forest(c,rows,[7.9,6.85,5.8,4.75,3.7,2.65,1.24],8.6,-1.02,2.05)
    c.text(-1.02,8.72,'Cohort',ha='left',va='bottom',fontsize=8,fontweight='bold',transform=c.get_yaxis_transform())
    het=m['heterogeneity']['data'][0]
    for q in m['cohort_estimates']['data']:
        record(c,'c','Inclusive broad CMPM',q['Cohort'].replace('KLOSA','KLoSA'),'HR',n=q['N'],events=q['Events'],
               estimate=q['HR'],low=q['CI_lower'],high=q['CI_upper'],p=q['P_value'])
    record(c,'c','Inclusive broad CMPM','Pooled','HR',estimate=pooled['Estimate'],
           low=pooled['CI_lower'],high=pooled['CI_upper'],p=pooled['P_value'],
           i2=het['I2_percent'],q_p=het['Q_P_value'],n=sum(r['N'] for r in m['cohort_estimates']['data']),
           events=sum(r['Events'] for r in m['cohort_estimates']['data']))
    c.text(-1.02,.02,f"I² = {het['I2_percent']:.1f}%, heterogeneity P = {het['Q_P_value']}, pooled {_p_clause(pooled['P_value'])}",transform=c.get_yaxis_transform(),fontsize=7.8)
    rows=[]
    for j,(nm,k) in enumerate(zip(['CMPM, t > 0 (lagged)','CMPM, t ≥ 0','Strict CMPM','Somatic CMM'],
                                   (TASKS[1],TASKS[0],*TASKS[2:]))):
        q,*_=_endpoint(d,'d',src,k,nm)
        rows.append((nm,q['Effect'],q['CI_lower'],q['CI_upper'],NAVY if j<3 else GREY,'endpoint'))
    for row in src['subtype_cox']:
        nm={'ADL':'ADL onset','Single':'1 domain','Multiple':'≥2 domains'}.get(row['subtype'],row['subtype'])
        rows.append((nm,row['hr'],row['low'],row['high'],RED if len(rows)<7 else TEAL,'dot'))
        record(d,'d','Inclusive broad CMPM',nm,'HR',estimate=row['hr'],low=row['low'],high=row['high'],
               p=row['p_value'],n=row['n'],pairs=row['pairs'],events=row['events'])
    forest(d,rows,[8.15,7.25,6.35,5.45,4.17,3.27,2.37,1.03,.13],8.6,-1.105,2.05)
    d.text(-1.105,8.72,'Endpoint / shock',transform=d.get_yaxis_transform(),va='bottom',fontsize=8,fontweight='bold')
    for yy in (4.82,1.68):
        d.plot([-1.02,2.05],[yy,yy],lw=.75,color='#C5D2DB',clip_on=False,transform=d.get_yaxis_transform())
    return fig

def ed4():
    data=read(RES/'secondary_and_sensitivity_results.json')['care']
    tbl=pd.read_csv(RES/'table4_resilience_buffers_and_subgroups.csv',low_memory=False)
    t=tbl.query("modifier=='external_care_support' and severity_adjusted==1 and term=='acute'")
    fig=plt.figure(figsize=(7.4,6.05))
    a=fig.add_axes([.213,.638,.507,.294])
    label(a,'a',-.385,1.08)
    y=[4.36,3.36,2,1,0]
    names=['1 domain','≥2 domains','ADL count 0','ADL count 1','ADL count ≥2']
    a.set(yticks=y,yticklabels=names,ylim=(-.55,4.95),xlim=(20,61),xticks=[20,30,40,50,60])
    a.set_xlabel('External care at onset among known responses (%)')
    a.spines['left'].set_visible(False)
    a.tick_params(axis='y',length=0,pad=8)
    a.grid(axis='x',lw=.75,color=PALE)
    a.text(1.073,1.046,'Care / known',transform=a.transAxes,weight='bold',fontsize=8)
    a.text(1.445,1.046,'%',transform=a.transAxes,ha='right',weight='bold',fontsize=8)
    for r,k,group in zip(data,y,names):
        v,l,h=[100*r[key] for key in ['proportion','low','high']]
        record(a,'a','External care',group,'%',estimate=v,low=l,high=h,y=k,
               count=r['supported'],denom=r['n'],n=r['total'])
        a.errorbar(v,k,xerr=[[v-l],[h-v]],fmt='o',color=TEAL,capsize=3,lw=1.35,ms=5.5)
        a.text(1.073,k,f"{r['supported']:,} / {r['n']:,}",va='center',transform=a.get_yaxis_transform(),fontsize=8.5)
        a.text(1.445,k,f"{v:.1f}",ha='right',va='center',transform=a.get_yaxis_transform(),color=NAVY,fontsize=8.5,weight='bold')
    a.plot([-.264,1.45],[2.68]*2,transform=a.get_yaxis_transform(),color='#C5D2DB',lw=.7,clip_on=False)
    for index,(kind,lab) in enumerate([('ic4_z','Change in functional reserve (SD)'),('psych_cont_z','Change in psychological score (SD)')]):
        ax=fig.add_axes([.213+.406*index,.14,.343,.306])
        if not index:
            label(ax,'b',-.57,1.182)
        ax.set(xlim=(-.85,.24),ylim=(-.64,5.02),xticks=[-.8,-.6,-.4,-.2,0,.2],yticks=y,
               yticklabels=names if not index else ['']*5)
        ax.set_xlabel(lab)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=8)
        ax.axvline(0,color=GREY,ls=(0,(3,3)),lw=.85)
        ax.grid(axis='x',lw=.7,color=PALE)
        ax.axhline(2.68,color='#C5D2DB',lw=.7)
        measure=['IC4','Mood'][index]
        for r,k,group in zip(data,y,names):
            for z in r['change']:
                if z['outcome']!=kind:continue
                v,l,h=[z[key] for key in ['mean','low','high']]
                flag=z['external']
                record(ax,'b',measure+' change',group,'SD',level='External care' if flag else 'No external care',
                       estimate=v,low=l,high=h,n=z['n'],y=k+.16-.32*flag)
                ax.errorbar(v,k+.16-.32*flag,xerr=[[v-l],[h-v]],fmt='o' if flag else 's',
                            color=TEAL if flag else NAVY,ms=4.4,capsize=2,lw=1.03)
        rr=t[t.outcome==kind].iloc[0]
        effect(ax,'b','Adjusted interaction',measure,rr)
        text=f"Adjusted Δβ = {rr.beta:.3f} ({rr.ci_low:.3f}, {rr.ci_high:.3f})".replace('-','−')
        ax.text(.5,1.05,text,ha='center',va='bottom',transform=ax.transAxes,fontsize=7.9)
    handles=[Line2D([0],[0],color=c,marker=m,lw=1,ms=4.7) for c,m in [(NAVY,'s'),(TEAL,'o')]]
    fig.legend(handles,['No external care','External care'],loc='center',bbox_to_anchor=(.58,.513),ncol=2,fontsize=8.5)
    return fig

def figures():
    from figures_geography import fig1,fig4,ed1,ed3
    from figures_effects import fig2,fig5,ed2
    for prefix,funcs in [('Figure_',[fig1,fig2,fig3,fig4,fig5]),('Extended_Data_Fig_',[ed1,ed2,ed3,ed4])]:
        for i,func in enumerate(funcs,1):
            yield prefix+str(i),func


def generate():
    tables={}
    for name,func in figures():
        fig=func()
        tables[name]=fig.aggregate_points
        save(fig,name)
        print('Rendered',name,flush=True)
    write_source_data(tables)
if __name__=='__main__':
    run_secondary_and_sensitivity()
    generate()

