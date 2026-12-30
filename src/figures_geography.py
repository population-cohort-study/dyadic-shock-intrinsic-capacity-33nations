"""Geographic coverage, matching, selection, and sensitivity panels.

Coordinates are approximate country centres in decimal degrees, in longitude,
latitude order. The background consists of deliberately generalized, manually
specified continental outlines and has no political or survey-area boundaries.
Only the point symbols encode participation. No geodata service is called.
"""
from functools import lru_cache
from matplotlib.patches import Rectangle, FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from matplotlib import transforms
from plot_style import *
from source_data import record, effect

INK = '#203344'
RULE = '#C6D4DF'
PALE = '#EFF4F8'
COLORS = {'North America': NAVY, 'Latin America': ORANGE, 'Northern Europe': BLUE,
          'Western Europe': TEAL, 'Eastern Europe': '#8564A2', 'Southern Europe': RED,
          'Western Asia': '#AE7719', 'East Asia': '#39705B'}
SHAPES = dict(zip(COLORS, ('s','D','o','s','^','o','D','^')))
CENTRES = {
    'USA':(-98.5,39.8),'MEX':(-102.6,23.6),'CHN':(104.2,35.9),'KOR':(127.8,36.3),
    'ENG':(-1.5,52.6),'AUT':(14.55,47.55),'DEU':(10.45,51.17),'SWE':(16.45,62.0),
    'NLD':(5.29,52.13),'ESP':(-3.7,40.4),'ITA':(12.56,42.8),'FRA':(2.2,46.6),
    'DNK':(9.5,56.26),'GRC':(21.82,39.06),'CHE':(8.23,46.82),'BEL':(4.47,50.5),
    'ISR':(34.85,31.05),'CZE':(15.47,49.82),'POL':(19.15,51.92),'LUX':(6.13,49.81),
    'HUN':(19.5,47.16),'PRT':(-8.22,39.4),'SVN':(14.99,46.15),'EST':(25.01,58.60),
    'HRV':(16.45,45.40),'LTU':(23.88,55.17),'BGR':(25.49,42.73),'CYP':(33.43,35.13),
    'FIN':(25.7,64.45),'LVA':(24.60,56.88),'MLT':(14.38,35.94),'ROU':(24.97,45.94),
    'SVK':(19.7,48.67)}
# Endpoints of label leaders on the enlarged inset, manually spaced in degrees.
LABELS = {
    'PRT':(-12.1,37.8),'ESP':(-3.9,38.0),'FRA':(-3.9,44.5),'ENG':(-12.1,56.7),
    'BEL':(-12.1,51.7),'NLD':(-.6,56.1),'LUX':(-3.2,48.1),'CHE':(2.6,42.9),
    'DEU':(10.4,54.1),'DNK':(5.3,59.5),'SWE':(10.6,63.6),'FIN':(32.,64.6),
    'EST':(32.,60.3),'LVA':(32.,57.6),'LTU':(32.,54.9),'POL':(19.9,55.2),
    'CZE':(15.6,53.1),'AUT':(10.4,48.9),'SVN':(10.9,44.7),'HRV':(17.9,42.),
    'HUN':(31.7,47.6),'SVK':(31.7,50.8),'ROU':(32.,44.5),'BGR':(32.,41.4),
    'GRC':(27.5,38.1),'ITA':(7.8,40.2),'MLT':(13.9,32.6),'CYP':(37.3,37.4),
    'ISR':(30.2,30.5)}


def _coast(ax, coords):
    # Clip the enlarged view in data coordinates so that PDF editing programs
    # cannot expose off-axis continental outlines when ungrouping the drawing.
    for dim,limits in enumerate((ax.get_xlim(),ax.get_ylim())):
        for edge,sign in zip(limits,(1,-1)):
            if not coords:
                return
            poly=[]
            for a,b in zip(coords[-1:]+coords[:-1],coords):
                inside=lambda p: sign*(p[dim]-edge)>=0
                if inside(a)!=inside(b):
                    t=(edge-a[dim])/(b[dim]-a[dim])
                    poly.append(tuple(x+t*(y-x) for x,y in zip(a,b)))
                if inside(b):
                    poly.append(b)
            coords=poly
    if coords:
        ax.fill(*zip(*coords),color='#DDE7ED',ec='none',lw=0,zorder=-2,joinstyle='round')


def _background(ax, detail=False):
    # Europe and western Asia, also used in the enlarged location inset.
    _coast(ax,[(-9.5,43),(-8.8,39),(-9,37),(-5.6,36),(-.6,37.6),(.2,39.6),(3.2,42),
          (3.3,43.5),(5,43.3),(6.5,43),(9,44.3),(10.5,43.7),(11.4,42.3),(12.9,41.4),
          (14.5,40.6),(15.8,39.8),(16,38),(16.7,38.8),(16.6,40.3),(17.8,40.6),
          (18.4,39.8),(18.4,40.7),(16,41.8),(15,42),(13.5,43.5),(12.4,45.4),
          (13.5,45.7),(13.9,44.9),(14.4,45.3),(15.6,44),(17,43),(19.4,41.8),
          (19.6,40),(20.8,39),(21.3,38.3),(22,36.5),(23.2,36.8),(22.9,38),
          (23.8,37.9),(22.8,40.4),(24.4,40.9),(26.7,40.8),(28,41.5),(27.4,43.1),
          (28.8,44.3),(29.7,45.5),(31.5,46.5),(33.3,46.1),(33.8,44.5),(36.5,45.1),
          (35.3,46.3),(39,47.1),(36.8,45.1),(39.5,43.5),(41.6,41.7),(37,41),
          (34,42),(31,41.1),(29,41),(28,40.4),(26,40.3),(26.7,38.4),(27.2,36.9),
          (30.5,36.3),(31.4,36.8),(33.5,36.1),(35.7,36.6),(35.5,33.8),(34.3,31.3),
          (32.6,31.1),(33.7,29.3),(35,28.4),(39,21),(42,16),(44,12.8),(51,15.8),
          (57,17.8),(60,22.4),(56,25.6),(50.5,25.3),(48,30.6),(56.3,27.2),
          (62,25),(68,23.6),(72.7,20.3),(77.4,8),(80.5,13),(81.6,16),(89,22),
          (92,21.4),(97,15.6),(101,4),(104,1.5),(100.6,13.6),(105,9),(109,11.7),
          (106,20),(113,22),(118,24),(121.5,29),(120,34),(122.5,37),(118,38),
          (121,41),(125,39.8),(126,34.1),(129,35.2),(129.6,40.8),(135,43),(141,49),
          (139,54),(145,59),(156,59),(158,51),(163,60),(179,65),(173,69),(147,72),
          (135,71),(124,74),(109,75),(100,77),(79,73),(66,69),(58,70),(44,68),
          (35,65.9),(41,67.5),(31,70.2),(23,70.8),(17,68.8),(13,66.7),(10.6,64.1),
          (5.4,62),(5,59),(8,58),(11,59.1),(12.8,55.4),(15,56.1),(16.6,58.2),
          (18.7,59.5),(17.4,61),(19.5,63.6),(23.4,65.8),(25.3,65),(21.4,63.3),
          (21.8,60.4),(23.5,59.9),(29.5,60),(27.5,59.3),(24.5,59.4),(23,58.2),
          (24.2,57.1),(21.6,57.6),(21,55.3),(19.4,54.7),(14.4,54),(11,54.3),
          (10.3,56.9),(8.6,56.4),(8.5,54.1),(5,53.4),(3.1,51.3),(1.5,50),(-1.8,49.5),
          (-4.8,48.5),(-2.2,47.3),(-1.3,45.7),(-1.8,43.4),(-4.6,43.6),(-8.1,43.7)])
    _coast(ax,[(-5.7,50.1),(-3.2,51.3),(-5.2,51.7),(-4.7,53.4),(-3.1,53.6),(-3.6,54.8),
               (-5.7,55.7),(-5.6,58.4),(-3.1,58.6),(-1.9,57.3),(-3,56),(-.2,53.8),
               (1.7,52.8),(.9,51.4),(1.3,51),(-2,50.7)])
    _coast(ax,[(-10.2,51.6),(-9.9,53.5),(-8,55.2),(-6.1,55.1),(-6.2,52.4),(-9.5,51.4)])
    _coast(ax,[(12.5,38),(15.5,38.1),(15.1,36.7)])
    _coast(ax,[(32.3,35),(34.3,35.4),(33.5,34.7)])
    _coast(ax,[(-17.4,15),(-16,23),(-10,29),(-6,35),(-1,35.7),(8,37),(11,36.4),(11,33.3),
               (15,32.2),(18.7,30.4),(21.1,32.9),(25,31.7),(30.3,31.5),(32.6,31.1),
               (35,24),(41,14),(44,11),(51,11),(50,7),(42,-1),(40,-12),(35,-20),(35,-25),
               (29,-33),(19,-35),(15,-28),(11,-16),(13,-6),(9,4),(1,5),(-7,4),(-14,8)])
    if detail:
        return
    _coast(ax,[(-167,65),(-165,71),(-143,70),(-124,72),(-109,69),(-95,69),(-94,61),(-82,55),
               (-80,61),(-66,59),(-56,52),(-66,47),(-60,45),(-68,44),(-74,40),(-76,35),(-81,31),
               (-80,25),(-84,29),(-94,30),(-97,26),(-96,19),(-91,19),(-87,22),(-88,17),(-84,15),
               (-79,9),(-83,8),(-89,14),(-100,17),(-106,21),(-114,32),(-110,23),(-116,28),
               (-119,34),(-124,40),(-124,48),(-130,53),(-140,59),(-151,60),(-162,55)])
    _coast(ax,[(-81,8),(-72,12),(-60,8),(-50,1),(-39,-3),(-35,-7),(-39,-16),(-42,-23),(-50,-28),
               (-56,-35),(-63,-41),(-65,-49),(-69,-55),(-75,-50),(-72,-34),(-70,-19),(-76,-14),(-81,-5)])
    _coast(ax,[(-61,76),(-49,81),(-26,82),(-18,76),(-26,70),(-44,60),(-53,66)])
    _coast(ax,[(113,-22),(123,-15),(132,-12),(138,-16),(143,-11),(151,-22),(154,-28),(149,-37),
               (143,-39),(135,-33),(128,-32),(116,-35)])
    _coast(ax,[(130,31),(134,33),(141,36),(145,44),(140,42),(138,36)])
    _coast(ax,[(44,-22),(48,-15),(50,-13),(48,-22),(45,-25)])


def _canvas(height,width=500):
    fig=plt.figure(figsize=(width/72,height/72))
    def area(x,y,w,h):
        return fig.add_axes([x/width,1-(y+h)/height,w/width,h/height])
    return fig,area


def _text(ax,x,y,msg,ha='left',size=8,**kw):
    return ax.text(x,y,msg,ha=ha,va='center',fontsize=size,clip_on=False,**kw)


def _json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def _table(pattern):
    return pd.read_csv(next(RES.glob(pattern)),low_memory=False)


@lru_cache(maxsize=1)
def _baseline():
    d = pd.read_csv(ROOT/'data_clean/dyadic_matched_baseline_t0_survival_33countries.csv',
                    usecols=['person_uid','cohort','country_iso','region','pair_id','couple_id','cmpm_broad_bin_ge0_event'])
    d['region_macro'] = d['region'].where(~d['country_iso'].eq('MEX'), 'Latin America')
    return d


def _meta(which):
    return _json(RES/'secondary_and_sensitivity_results.json')['meta'][which]


def _region_map():
    return _baseline().set_index('country_iso').region_macro.to_dict()


def _null(ax):
    ax.set_axis_off()
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    return ax


def _grid(ax,xlim,ylim,xticks,yticks):
    ax.set(xlim=xlim,ylim=ylim,xticks=xticks,yticks=yticks)
    ax.set_xticklabels([str(abs(x))+'°'+('W' if x<0 else 'E' if x>0 else '') for x in xticks])
    ax.set_yticklabels([str(abs(y))+'°'+('S' if y<0 else 'N' if y>0 else '') for y in yticks])
    ax.tick_params(labelsize=7.5,pad=2,length=2.2,color=GREY)
    ax.spines[['left','bottom']].set_color('#9BB1BF')


def _map(area):
    regions = _region_map()
    assert set(CENTRES) == set(regions)
    n = _baseline().groupby('cohort').size()
    country_n = _baseline().groupby('country_iso').size()
    world = area(29,20,198,109)
    label(world,'a',-29/198,1.06)
    _grid(world,(-180,180),(-60,85),[-120,-60,0,60,120],[-30,0,30,60])
    _background(world)
    detail = area(264,20,230,175)
    _grid(detail,(-15,41),(28,67),[-10,0,10,20,30,40],[30,40,50,60])
    _background(detail,True)
    world.add_patch(Rectangle((-15,28),56,39,ec=NAVY,lw=.8,ls='--',fc='none'))
    for iso,pos in CENTRES.items():
        reg=regions[iso]
        record(world,'a','Country centre',iso,level=reg,longitude=pos[0],latitude=pos[1],
               n=country_n[iso])
        if iso in LABELS:
            ax=detail
            endpoint=LABELS[iso]
            ax.annotate(iso,pos,xytext=endpoint,ha='center',va='center',fontsize=7.5,
                        bbox=dict(fc='white',ec='none',pad=.16,alpha=.82),
                        arrowprops=dict(arrowstyle='-',color=GREY,lw=.5,shrinkA=1.,shrinkB=2.8),
                        zorder=4)
        else:
            ax=world
            endpoint={'USA':(-146,54),'MEX':(-144,0),'CHN':(88,64),'KOR':(144,9)}[iso]
            ax.annotate(iso,pos,xytext=endpoint,ha='center',va='center',fontsize=7.5,
                        arrowprops=dict(arrowstyle='-',color=GREY,lw=.55,shrinkA=1,shrinkB=3))
        ax.scatter(*pos,s=32 if ax is detail else 40,c=COLORS[reg],marker=SHAPES[reg],
                   edgecolor='white',lw=.55,zorder=5)
    # The inset is anchored by the dashed bounding box on the world panel.
    world.annotate('29\ncountries',(13,28),xytext=(82,-29),ha='center',va='center',
                   arrowprops=dict(arrowstyle='-',color=GREY,lw=.5),fontsize=7.5)
    call=_null(area(29,148,198,58))
    record(call,'a','Matched sample','All',n=n.sum(),pairs=n.sum()//2,countries=len(CENTRES))
    record(call,'a','Inset','Europe and western Asia',countries=len(LABELS))
    _text(call,.01,.88,f'{n.sum():,} partners in {n.sum()//2:,} matched pairs',
          size=9,color=NAVY,weight='bold')
    for i,c in enumerate(['HRS','ELSA','SHARE','CHARLS','KLOSA','MHAS']):
        record(call,'a','Cohort','KLoSA' if c=='KLOSA' else c,n=n[c])
        x=.01+(i%2)*.53
        y=.60-(i//2)*.24
        _text(call,x,y,'KLoSA' if c=='KLOSA' else c)
        _text(call,x+.38,y,f'{n[c]:,}','right',weight='bold')
    legend=_null(area(20,215,474,26))
    for i,(r,col) in enumerate(COLORS.items()):
        x=(i//2)*.25+.012
        y=.76-(i%2)*.54
        legend.scatter(x,y,c=col,s=28,marker=SHAPES[r])
        _text(legend,x+.022,y,r)


def _design(area):
    ax=_null(area(20,270,474,92))
    # The two illustrative IC paths have no empirical vertical scale.
    record(ax,'b','Minimum age','Pre-index','Years',estimate=50,wave=-1)
    record(ax,'b','Matching caliper','Index','SD of logit',estimate=.20,wave=0)
    record(ax,'b','Matching ratio','Index','Controls per case',estimate=1,wave=0)
    for k in (1,2,3):
        record(ax,'b','Follow-up interview','k ≥ 3' if k==3 else f'k = {k}',wave=k)
    label(ax,'b',-20/474,1.035)
    for i,(x,time,msg,colour) in enumerate([
        (.155,'Pre-index  t−1','Age ≥50 years and IC4 observed\nSame living spouse, shock-free\nNo prior CMPM for incidence',BLUE),
        (.50,'Index  t0','New spousal disability vs none\n1:1 within country and wave\nCaliper = 0.20 SD of logit',RED),
        (.845,'Follow-up  k ≥ 1','IC trajectory and CMPM onset\nCensor at partnership loss\nor death',NAVY)]):
        _text(ax,x,.96,time,'center',9,weight='bold',color=colour)
        _text(ax,x,.63,msg,'center',8,linespacing=1.3)
        if i<2:
            ax.add_patch(FancyArrowPatch((x+.118,.96),(x+.223,.96),arrowstyle='-|>',
                                         mutation_scale=9,lw=.85,color=GREY))
    ax.plot([.035,.5,.96],[.278,.278,.215],color=BLUE,lw=1.2,ls=(0,(3,2)))
    ax.plot([.035,.5,.5,.96],[.258,.258,.10,.04],color=RED,lw=1.35)
    for x in [.155,.50,.65,.80,.95]:
        ax.scatter(x,.278-max(0,x-.5)*.137,c=BLUE,s=17,ec='white',lw=.4,zorder=3)
        ax.scatter(x,.258 if x<.5 else .1-(x-.5)*.13,c=RED,marker='s',s=15,ec='white',lw=.4,zorder=3)
    _text(ax,.008,.083,'IC',size=7.5,weight='bold')
    for i,(color,name,mark) in enumerate([(BLUE,'Control','o'),(RED,'Exposed','s')]):
        x=.123+i*.155
        ax.scatter(x,.076,c=color,marker=mark,s=16)
        _text(ax,x+.018,.076,name,size=7.5,color=color)


def fig1():
    fig,area=_canvas(601)
    # The zoom inset and Love plot have independent scales and widths.
    fig.panel_audit_options=dict(panel_ids=['world','inset','counts','key','b','c'],
                                 column_groups=[['world','counts'],['key','b']])
    _map(area)
    _design(area)
    ax=area(131,402,362,170)
    label(ax,'c',-131/362,1.078)
    d=_table('table1_*.csv')
    d=d[d.design.eq('A_never')].copy()
    names=['Age','Age squared','Female sex','Spouse age','Education','Wealth tertile','Rural residence',
           'Functional reserve','Psychological health','Physical function','Chronic disease count',
           'Social engagement','Vigorous activity']
    maximum=d.post_smd.abs().max()
    rows=d.iloc[:len(names)].copy()
    rows['name']=names
    rows=rows.sort_values('pre_smd',key=lambda x: x.abs())
    y=np.arange(len(rows))
    for j,row in enumerate(rows.itertuples()):
        record(ax,'c','Before matching',row.name,'Absolute SMD',estimate=abs(row.pre_smd),
               n_exp=row.pre_n_exposed,n_ctl=row.pre_n_controls,y=j)
        record(ax,'c','After matching',row.name,'Absolute SMD',estimate=abs(row.post_smd),
               n_exp=row.post_n_exposed,n_ctl=row.post_n_controls,y=j)
    record(ax,'c','Maximum after matching','All checks','Absolute SMD',estimate=maximum)
    ax.set(ylim=(-.7,len(y)-.3),xlim=(-.012,.50),yticks=y,yticklabels=rows.name)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Absolute standardized mean difference')
    ax.set_xticks([0,.05,.10,.20,.30,.40,.50])
    ax.set_xticklabels(['0','0.05','0.10','0.20','0.30','0.40','0.50'])
    ax.tick_params(axis='y',length=0,pad=7)
    for cut in (.05,.1):
        ax.axvline(cut,c=GREY,lw=.7,ls=(0,(3,3)))
    ax.hlines(y,rows.post_smd.abs(),rows.pre_smd.abs(),color=RULE,lw=1.1)
    ax.scatter(rows.pre_smd.abs(),y,s=23,edgecolor=ORANGE,facecolor='white',lw=1.1,label='Before matching',zorder=3)
    ax.scatter(rows.post_smd.abs(),y,s=18,color=NAVY,marker='s',label='After matching',zorder=4)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.29,1.04),handletextpad=.25,columnspacing=1.3)
    _text(ax,.50,14.07,f'Maximum after matching = {maximum:.4f}','right',8,weight='bold',color=NAVY)
    return fig


def _sci(v):
    m, e = f'{v:.2e}'.split('e')
    sign = '−' if int(e) < 0 else ''
    return f'{m} × 10$\\mathregular{{^{{{sign}{abs(int(e))}}}}}$'

def _num(v, digits=3):
    return f'{v:.{digits}f}'.replace('-', '−')


def _diamond(ax,y,m,l,h):
    ax.add_patch(Polygon([[l,y],[m,y+.39],[h,y],[m,y-.39]],
                         facecolor=NAVY,ec=NAVY,lw=.75,zorder=5))


def _forest_style(ax,xlim,xticks,n,ref,caption):
    ax.set(xlim=xlim,xticks=xticks,yticks=[],ylim=(n+.68,-.65))
    ax.spines['left'].set_visible(False)
    ax.set_xlabel(caption,labelpad=3)
    ax.axvline(ref,color=GREY,ls=(0,(3,2.5)),lw=.75,zorder=0)
    ax.grid(axis='x',color=PALE,lw=.65,zorder=-1)
    ax.tick_params(axis='x',length=2.5,pad=2)


def _geo_forest(fig,area,letter,top,h,rows,pool,het):
    n=len(rows)
    country=letter=='a'
    left,width=186,206
    ax=area(left,top,width,h)
    tr=transforms.blended_transform_factory(fig.transFigure,ax.transData)
    _forest_style(ax,(-1.95,1.52) if country else (-.61,.22),
                  [-1.5,-1,-.5,0,.5,1,1.5] if country else [-.6,-.4,-.2,0,.2],
                  n,0,('Paired difference in IC4 change (SD)' if country else
                        'Adjusted difference in IC4 change (SD)'))
    # All labels occupy the same typographic columns across panels.
    def text(x,y,msg,ha='left',size=7.7,**kw):
        return _text(ax,x/500,y,msg,ha,size,transform=tr,**kw)
    def bar(y,color=RULE,lw=.6):
        ax.plot([.032,.998],[y,y],transform=tr,c=color,lw=lw,clip_on=False)
    label(ax,letter,-left/width,1+6/h)
    head=-(.65+9*(n+1.33)/h)
    for x,ha,k in [(18,'left','Country' if country else 'Region'),(174,'right','N'),
                   (496,'right','Difference (95% CI)')]:
        text(x,head,k,ha,8.2,weight='bold')
    if country:
        text(86,head,'Region',size=8.2,weight='bold')
    else:
        text(126,head,'P','right',8.2,weight='bold',style='italic')
    text(288,head,'IC4 change (SD)','center',8.2,weight='bold')
    bar(-.55)
    for i,(name,reg,people,b,l,u,p) in enumerate(rows):
        color=COLORS[reg]
        text(18,i,name)
        if country:
            text(86,i,reg,size=7.5)
        else:
            text(126,i,p,'right')
        text(174,i,f'{people:,}','right')
        text(496,i,f'{_num(b)} ({_num(l)}, {_num(u)})','right')
        ax.plot([l,u],[i,i],c=color,lw=.95)
        ax.scatter(b,i,marker=SHAPES[reg],s=19 if country else 25,
                   facecolor=color,edgecolor='white',lw=.42,zorder=3)
        if country and (i+1)%5==0 and i<n-2:
            bar(i+.5,PALE,.55)
    b,l,u,p=pool
    y=n-.01
    bar(n-.52)
    text(18,y,'Pooled',weight='bold',color=NAVY)
    text(46 if country else 51,y,f'I² = {het:.1f}%',size=7.6,color=NAVY)
    text(145 if country else 126,y,p,'right',7.6,color=NAVY)
    text(174,y,f'{sum(q[2] for q in rows):,}','right',weight='bold',color=NAVY)
    text(496,y,f'{_num(b)} ({_num(l)}, {_num(u)})','right',7.7,weight='bold',color=NAVY)
    _diamond(ax,y,b,l,u)
    return ax


def fig4():
    fig,area=_canvas(606)
    fig.panel_audit_options=dict(column_groups=[['a','b']])
    data=_table('table_s1_*.csv')
    block=data[(data.outcome=='ic4_z') & (data.term=='did_tm1_to_t0')]
    regions=_region_map()
    ranked=block[block.scope=='country'].sort_values('beta')
    pooled=block[block.region=='All'].iloc[0]
    rows=[(r.country_name,regions[r.country_iso],int(r.n_people),r.beta,r.ci_low,r.ci_high,r.p_value)
          for r in ranked.itertuples()]
    assert len(rows)==33 and sum(r[2] for r in rows)==len(_baseline())
    p=_sci(pooled.p_value)
    a=_geo_forest(fig,area,'a',20,384,rows,(pooled.beta,pooled.ci_low,pooled.ci_high,'P = '+p),pooled.I2_pct)
    for i,(name,reg,n,b,lo,hi,p) in enumerate(rows):
        record(a,'a','Paired IC4 change',name,'SD',level=reg,n=n,pairs=n//2,estimate=b,
               low=lo,high=hi,p=p,y=i)
    record(a,'a','Paired IC4 change','Pooled','SD',n=pooled.n_people,pairs=pooled.n_pairs,
           estimate=pooled.beta,low=pooled.ci_low,high=pooled.ci_high,p=pooled.p_value,
           i2=pooled.I2_pct,q_p=pooled.Q_p,y=len(rows)-.01)
    meta=_meta('regions_ic4')
    re=next(x for x in meta['table']['data'] if x['Model']=='Random effects')
    rows=[(r['Cohort'],r['Cohort'],r['N'],r['Beta'],r['CI_lower'],r['CI_upper'],r['P_value'])
          for r in sorted(meta['cohort_estimates']['data'],key=lambda r:r['Beta'])]
    for _,reg,n,*_ in rows:
        assert n==(_baseline().region_macro==reg).sum()
    het=meta['heterogeneity']['data'][0]
    axis=_geo_forest(fig,area,'b',459,119,rows,(re['Estimate'],re['CI_lower'],re['CI_upper'],re['P_value']),
                     het['I2_percent'])
    for i,(name,reg,n,b,lo,hi,p) in enumerate(rows):
        record(axis,'b','Adjusted IC4 change',name,'SD',n=n,estimate=b,low=lo,high=hi,p=p,y=i)
    record(axis,'b','Adjusted IC4 change','Pooled','SD',n=sum(v[2] for v in rows),estimate=re['Estimate'],
           low=re['CI_lower'],high=re['CI_upper'],p=re['P_value'],i2=het['I2_percent'],
           q_p=het['Q_P_value'],y=len(rows)-.01)
    return fig


def _flow_inputs(ax=None):
    audit=_json(RES/'harmonization_audit.json')
    a=pd.read_csv(ROOT/'data_clean/dyadic_unmatched_person_wave_33countries.csv',
                  usecols=['person_uid','linked','eligible_baseline','at_risk_index','never_control_eligible'])
    total=sum(v['source_people'] for v in audit['cohorts'].values())
    cnt=lambda k: a.loc[a[k]==1,'person_uid'].nunique()
    partner=a.person_uid.nunique()
    link=cnt('linked')
    older=cnt('eligible_baseline')
    risk=cnt('at_risk_index')
    couple=sum(v['unique_couples'] for v in audit['active_dyads'])
    base=audit['matching']['A_never']
    hist=_json(RES/'primary_analysis_summary.json')
    p=hist['matching']['A_never']
    visits=hist['pooled_support']
    outcomes={k:sum(r['observed_visits'] for r in visits if r['design']=='A_never' and
                    r['country_iso']=='All' and r['outcome']==k) for k in ['ic4_z','ic5_z']}
    b=_baseline()
    s=b.cmpm_broad_bin_ge0_event
    t=_table('table2_*.csv')
    t5=t[(t.design=='A_never') & (t.outcome=='ic5_z')].iloc[0]
    balance=_table('table1_*.csv').query("design=='A_never' and covariate=='age_tm1'").iloc[0]
    assert p['available_incidents']==balance.pre_n_exposed
    assert t5.n_obs==outcomes['ic5_z'] and b.person_uid.nunique()==base['persons']
    if ax is not None:
        for group,unit,count in [
                ('Source extracts','Cohorts',len(audit['cohorts'])),('Source extracts','People',total),
                ('Study-period interviews','People',partner),('Study-period interviews','Interviews',len(a)),
                ('Living spouse linked','People',link),('Living spouse linked','Couples',couple),
                ('Living spouse linked','Interviews',a.linked.sum()),('Baseline age ≥50','People',older),
                ('Eligible index interviews','People',risk),('Eligible index interviews','Visits',a.at_risk_index.sum()),
                ('Potential matches','Incident cases',p['potential_incidents']),
                ('Potential matches','Control visits',p['potential_control_visits']),
                ('Available for matching','Incident cases',balance.pre_n_exposed),
                ('Available for matching','Control visits',balance.pre_n_controls),
                ('Matched sample','Country–wave strata',p['strata'])]:
            record(ax,'a','Selection',group,unit,count=count)
        record(ax,'a','Matched sample','All',n=p['persons'],pairs=p['pairs'],visits=p['visits'],
               countries=p['countries'])
        record(ax,'a','Analysis sample','Functional reserve',n=base['persons'],pairs=base['pairs'],
               visits=outcomes['ic4_z'],countries=base['countries'])
        record(ax,'a','Analysis sample','Inclusive CMPM',n=s.count(),events=s.sum(),countries=p['countries'])
        record(ax,'a','Analysis sample','Intrinsic capacity',n=t5.n_people,pairs=t5.n_pairs,
               visits=t5.n_obs,countries=32)
    return [
        ('Six longitudinal cohorts', f'{total:,} people in source extracts',
         'HRS, ELSA, SHARE, CHARLS, KLoSA and MHAS'),
        ('Study-period interviews',f'{partner:,} people with {len(a):,} interviews',
         'Assigned survey midpoints, 2010–2021.8'),
        ('Living spouse linked',f'{link:,} people in {couple:,} distinct couples',
         f'{a.linked.sum():,} partnered interviews with both members alive'),
        ('Baseline age ≥50 years',f'{older:,} people at an eligible baseline',
         'Age criterion applied to the respondent'),
        ('Eligible index interviews',f'{risk:,} people with {a.at_risk_index.sum():,} candidate visits',
         'Same spouse at both visits, IC4 observed twice and no earlier shock'),
        ('Potential matches',f"{p['potential_incidents']:,} incident cases and {p['potential_control_visits']:,} control visits",
         f"{balance.pre_n_exposed:,} cases and {balance.pre_n_controls:,} control visits available for matching"),
        ('Propensity score matching',f"{p['pairs']:,} pairs in {p['strata']:,} country–wave strata",
         '1:1 without replacement within 0.20 SD of the logit'),
        ('Matched participants',f"{p['persons']:,} partners across 33 countries",
         f"{p['visits']:,} person-visits before outcome-specific exclusions")], [
        (f'{total-partner:,}', 'No study-period interview'),
        (f'{partner-link:,}', 'No linked partner interview'),
        (f'{link-older:,}', 'No qualifying baseline age'),
        (f'{older-risk:,}', 'No eligible transition'),
        (f"{a.at_risk_index.sum()-p['potential_incidents']-p['potential_control_visits']:,}",'Other candidate visits'),
        (f"{p['potential_incidents']-p['pairs']:,}",'Unmatched potential cases')], [
        ('Functional reserve', '33 countries',f"{base['persons']:,} partners", f"{base['pairs']:,} pairs",f"{outcomes['ic4_z']:,} visits"),
        ('Incident CMPM', '33-country panel', f"{s.count():,} at risk",f"{int(s.sum()):,} events",'Onset at or after index'),
        ('Intrinsic capacity', '32 countries', f"{t5.n_people:,} partners",f"{t5.n_pairs:,} pairs represented",f"{t5.n_obs:,} visits")]


def ed1():
    fig,area=_canvas(583)
    ax=_null(area(0,0,500,583))
    ax.set_xlim(0,500)
    ax.set_ylim(583,0)
    steps,excluded,outcomes=_flow_inputs(ax)
    def arrow(p,q):
        ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',color=GREY,lw=.8,shrinkA=0,
                                     shrinkB=0,mutation_scale=8))
    def box(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,facecolor='white',edgecolor=RULE,lw=.7))
        ax.add_patch(Rectangle((x,y),2.4,h,facecolor=c,lw=0))
    midpoint=160
    for i,(stage,count,detail) in enumerate(steps):
        y=2+58*i
        primary=i==len(steps)-1
        box(3,y,314,42,RED if primary else NAVY)
        _text(ax,midpoint,y+8,stage,'center',8.2,weight='bold',color=RED if primary else NAVY)
        _text(ax,midpoint,y+20,count,'center',9.2,weight='bold')
        _text(ax,midpoint,y+33,detail,'center',7.7)
        if not primary:
            arrow((midpoint,y+42),(midpoint,y+58))
        if i<len(excluded):
            n,reason=excluded[i]
            record(ax,'a','Excluded',reason,'People' if i<4 else 'Visits' if i==4 else 'Cases',
                   count=int(n.replace(',','')))
            arrow((midpoint,y+50),(347,y+50))
            _text(ax,356,y+44.5,n,size=9,weight='bold',color=GREY)
            _text(ax,356,y+56,reason,size=8)
    ax.plot([midpoint,midpoint],[450,472],c=GREY,lw=.8)
    ax.plot([82,418],[472,472],c=GREY,lw=.8)
    for i,(title,k,n,m,t) in enumerate(outcomes):
        x=82+168*i
        arrow((x,472),(x,487))
        box(x-79,487,158,92,TEAL)
        _text(ax,x,501,title,'center',9.2,color=NAVY,weight='bold')
        _text(ax,x,515,k,'center',8.2,color=GREY)
        ax.plot([x-65,x+65],[526,526],lw=.65,c=RULE)
        _text(ax,x,538,n,'center',9.2,weight='bold')
        _text(ax,x,552,m,'center',8.4)
        _text(ax,x,566,t,'center',8.4)
    return fig


def _leave_out(fig,area,left,letter,which,ratio):
    meta=_meta(which)
    rows=meta['leave_one_out']['data']
    re=next(x for x in meta['table']['data'] if x['Model']=='Random effects')
    heterogeneity=meta['heterogeneity']['data'][0]['I2_percent']
    ax=area(left+79,28,116,192)
    _forest_style(ax,(.95,1.65) if ratio else (-.3,.015),
                  [1.,1.2,1.4,1.6] if ratio else [-.3,-.2,-.1,0],
                  len(rows),1 if ratio else 0,
                  'CMPM hazard ratio' if ratio else 'IC4 change (SD)')
    label(ax,letter,-79/116,1.025)
    tr=transforms.blended_transform_factory(fig.transFigure,ax.transData)
    def text(x,y,msg,ha='left',**kw):
        return _text(ax,(left+x)/500,y,msg,ha,8,transform=tr,**kw)
    head=-(.65+8*(len(rows)+1.33)/192)
    text(16,head,'Cohort omitted' if ratio else 'Region omitted',weight='bold')
    text(137,head,'HR (95% CI)' if ratio else 'Difference (95% CI)','center',weight='bold')
    text(236,head,'I² (%)','right',weight='bold')
    ax.axvline(re['Estimate'],color=TEAL,lw=.85,ls=':',zorder=0)
    for i,row in enumerate(rows):
        y=i
        record(ax,letter,'CMPM' if ratio else 'IC4 change',row['Omitted_cohort'].replace('KLOSA','KLoSA'),
               'HR' if ratio else 'SD',level='Cohort omitted' if ratio else 'Region omitted',
               estimate=row['Estimate'],low=row['CI_lower'],high=row['CI_upper'],i2=row['I2_percent'],y=y)
        text(16,y,row['Omitted_cohort'].replace('KLOSA','KLoSA'))
        text(236,y,f"{row['I2_percent']:.1f}",'right')
        col=BLUE if ratio else COLORS[row['Omitted_cohort']]
        ax.plot([row['CI_lower'],row['CI_upper']],[y,y],lw=1.2,c=col)
        ax.scatter(row['Estimate'],y,s=26,marker='o' if ratio else SHAPES[row['Omitted_cohort']],
                   c=col,edgecolor='white',lw=.48,zorder=4)
    n=len(rows)
    record(ax,letter,'CMPM' if ratio else 'IC4 change','None','HR' if ratio else 'SD',
           level='Cohort omitted' if ratio else 'Region omitted',estimate=re['Estimate'],
           low=re['CI_lower'],high=re['CI_upper'],i2=heterogeneity,p=re['P_value'],y=n)
    for y in (-.51,n-.52):
        ax.plot([(left+15)/500,(left+237)/500],[y,y],lw=.6,c=RULE,transform=tr,clip_on=False)
    text(16,n,'None',weight='bold',color=NAVY)
    text(236,n,f'{heterogeneity:.1f}','right',weight='bold',color=NAVY)
    _diamond(ax,n,re['Estimate'],re['CI_lower'],re['CI_upper'])
    return ax


def _source(ax,fig,left,rows,ratio):
    # Each row is one model. The shock and outcome definitions stay constant
    # within each comparison. Use exponentiated limits for survival contrasts.
    label_col=(left+15)/500
    tr=transforms.blended_transform_factory(fig.transFigure,ax.transData)
    _forest_style(ax,(.8,1.24) if ratio else (-.19,.01),
                  [.8,.9,1,1.1,1.2] if ratio else [-.15,-.1,-.05,0],
                  4,1 if ratio else 0,
                  'CMM3 hazard ratio' if ratio else 'Acute difference (SD)')
    def text(x,y,msg,ha='left',**kw):
        return _text(ax,(left+x)/500,y,msg,ha,7.6,transform=tr,**kw)
    for i,(group,src,r) in enumerate(rows):
        y=i if not ratio else [0,1,3,4][i]
        name,colour,mark={'raw':('Item-reconstructed',NAVY,'o'),
                          'preset':('Precomputed score',ORANGE,'D'),
                          'adjacent':('Consecutive waves',TEAL,'s')}[src]
        effect(ax,'c','Acute difference' if not ratio else 'Somatic CMM',group,
               pd.Series(r._asdict()) if hasattr(r,'_asdict') else r,ratio=ratio,level=name,y=y)
        if i==0 or group!=rows[i-1][0]:
            text(15,y,group,weight='bold')
        text(49 if ratio else 42,y,name)
        if ratio:
            m,l,h=r.HR,r.ratio_low,r.ratio_high
        else:
            m,l,h=r.beta,r.ci_low,r.ci_high
        ax.plot([l,h],[y,y],color=colour,lw=1.2)
        ax.scatter(m,y,c=colour,marker=mark,s=26,edgecolor='white',lw=.42,zorder=3)
        text(237,y,_num(m),'right',color=INK)
    for y in (-.52,2 if ratio else 2.5):
        ax.plot([label_col,(left+238)/500],[y,y],lw=.6,c=RULE,transform=tr,clip_on=False)
    text(15,-1,'Window' if ratio else 'Score',weight='bold')
    text(49 if ratio else 42,-1,'Specification',weight='bold')
    text(163,-1,'HR (95% CI)' if ratio else 'Difference (95% CI)','center',weight='bold')
    text(237,-1,'HR' if ratio else 'β','right',weight='bold')


def ed3():
    fig,area=_canvas(455)
    fig.panel_audit_options=dict(row_groups=[['a','b'],['c','d']],column_groups=[['a','c'],['b','d']])
    _leave_out(fig,area,0,'a','cohorts_cmpm',True)
    _leave_out(fig,area,260,'b','regions_ic4',False)
    m=_table('table2_*.csv')
    m=m[(m.design=='A_never') & (m.model=='ols_pair_cluster') & (m.term=='acute')]
    c=_table('table3_*.csv')
    c=c[(c.design=='A_never') & (c.model=='Cox_Breslow') & (c.outcome=='cmm3_bin')]
    s=_table('table_s4_*.csv')
    rows=[]
    for k,outcome in [('IC5','ic5_z'),('IC4','ic4_z')]:
        rows.append((k,'raw',m[m.outcome==outcome].iloc[0]))
        for row in s[(s.term=='acute') & (s.outcome==outcome)].itertuples():
            rows.append((k,'preset' if row.design.startswith('CHARLS') else 'adjacent',row))
    ax=area(121,286,84,138)
    _source(ax,fig,0,rows,False)
    label(ax,'c',-121/84,1.025)
    rows=[]
    for k,w in [('t ≥ 0','t_ge_0'),('t > 0','t_gt_0')]:
        rows.append((k,'raw',c[c.window==w].iloc[0]))
        rows.append((k,'preset',s[(s.window==w) & (s.outcome=='cmm3_bin')].iloc[0]))
    _source(area(381,286,84,138),fig,260,rows,True)
    return fig
