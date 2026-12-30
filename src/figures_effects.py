"""Event-study, effect-modification and design-sensitivity figures.

All subgroup interaction tests in the paired forest are read from the complete-record
diagnostic records. The effect intervals in those records retain full precision.
"""
import json
from plot_style import (plt, np, pd, ROOT, RES, NAVY, BLUE, RED, TEAL,
                        ORANGE, GREY, label, save)
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator
from source_data import record, effect


def _data(name):
    return pd.read_csv(RES / name, low_memory=False)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _models():
    table = _data("table2_piecewise_lmm_trajectories.csv")
    return table[table.model.eq("ols_pair_cluster")].set_index(["design", "outcome", "term"])


def _sym(colour, symbol, text):
    return Line2D([0], [0], ls="none", color=colour, marker=symbol, ms=5, label=text)


def _number(v, places=3):
    return f"{v:.{places}f}".replace("-", "−")


def _sp(v):
    m, e = f"{v:.2e}".split("e")
    sign = "−" if int(e) < 0 else ""
    return f"{m} × 10$\\mathregular{{^{{{sign}{abs(int(e))}}}}}$"


def _tick(precision=2):
    return FuncFormatter(lambda v, pos: _number(0 if abs(v)<1e-8 else v,precision))


def _row(fig,left,bottom,width,height,gutter):
    grid = fig.add_gridspec(1,2,left=left,bottom=bottom,right=left+2*width+gutter,
                            top=bottom+height,wspace=gutter/width)
    return fig.add_subplot(grid[0]),fig.add_subplot(grid[1])


def _xci(a, y, estimate, lo, hi, color, symbol="o", size=4.8):
    a.plot([lo, hi], [y, y], lw=1.12, color=color, solid_capstyle="round", zorder=3)
    a.plot(estimate, y, marker=symbol, ms=size, color=color, mec="white", mew=.46, zorder=4)


def _vline(a, x):
    a.axvline(x, color=GREY, lw=.77, ls=(0, (3, 2)), zorder=1)


def _waveaxis(a):
    a.set(xlim=(-3.4, 3.4), xlabel="Relative interview wave k")
    a.set_xticks(range(-3, 4), ["−3", "−2", "−1", "0", "+1", "+2", "+3+"])
    a.axvspan(0, 3.4, color="#F2F6F9", zorder=-3)
    a.axhline(0, color=GREY, lw=.77, ls=(0,(3,2)), zorder=1)
    a.axvline(0, lw=.7, color="#B7CBD7", zorder=1)
    a.yaxis.set_major_formatter(_tick())


def _events(a, ev, shift, color, marker, panel, group, by_time=False):
    for r in ev.itertuples():
        k = r.rel_wave
        record(a,panel,'Event study',group,'SD',wave=k,x=k+shift if k!=-1 else k,
               estimate=r.beta,low=r.ci_low,high=r.ci_high,p=r.p_value,joint_p=r.pre_joint_p,
               n_exp=r.n_exposed_at_wave,n_ctl=r.n_controls_at_wave)
        if k == -1:
            if not by_time:
                continue
            a.plot(k, 0, marker="o", ms=5, mec=GREY, mfc="white", zorder=8)
            continue
        ink = BLUE if by_time and k < 0 else color
        x = k + shift
        a.plot([x, x], [r.ci_low, r.ci_high], lw=1.1, color=ink, zorder=3)
        a.plot([x, x], [r.ci_low, r.ci_high], linestyle="none", marker="_",
               markersize=4.4, mew=1.05, color=ink, zorder=3)
        a.plot(x, r.beta, marker=marker, mfc=ink, ms=5.4, mec="white", mew=.55, zorder=5)


def _piecewise_wave(a, visit, table, pre, outcome, title):
    """Show calendar-time contrasts against the event-study reference.

    The x coordinates are wave bins. The piecewise model is evaluated at the
    observed mean calendar times of those bins for the relevant outcome.
    """
    ev = pre[pre.outcome == outcome].sort_values("rel_wave")
    short = outcome[:3].upper()
    panel = "a" if short=="IC5" else "b"
    fits = table.loc[("A_never", outcome), :]
    raw = table.loc[("A_never", outcome[:3]+"_raw"), :]
    ml_fit = pd.DataFrame(_json(RES / "secondary_and_sensitivity_results.json")["complete_record_ml"][outcome[:3]]).set_index("term")
    ml = ml_fit.loc["exp_x_post: 1 vs 0"]
    acute = fits.loc["acute"]
    six = fits.loc["year6"]
    valid = visit[visit[outcome].notna() & visit.rel_wave.ge(-3)]
    mean_time = valid.groupby(valid.rel_wave.clip(upper=3)).rel_time_yrs.mean()
    slope = fits.loc["pre_trend"].beta
    intercept = -mean_time.loc[-1] * slope
    predicted_before = mean_time.loc[-3:-1] * slope + intercept
    predicted_after = acute.beta + mean_time.loc[0:3] * fits.loc["post_slope"].beta + intercept
    support = _data("table_s3_effective_sample_size.csv")
    obs = support[(support.design=="A_never")&(support.country_iso=="All")&(support.outcome==outcome)]
    n, at0, at6 = [int(obs[col].sum()) for col in ("kish_ess_unit_weights","persons_t0","persons_6yr")]
    assert n == acute.n_people and at0 == valid.rel_wave.eq(0).sum()
    assert at6 == acute.n_exposed_followed_6y+acute.n_controls_followed_6y
    _waveaxis(a)
    a.set(ylim=(-.262,.142), ylabel=title)
    a.set_yticks(np.arange(-.25,.101,.05))
    xx = [-3,-2,-1,0,0,1,2,3]
    yy = [*predicted_before,intercept,*predicted_after]
    a.plot(xx,yy,lw=1.35,ls=(0,(4,2)),color=NAVY,zorder=2)
    _events(a, ev, 0, RED, "o", panel,short,by_time=True)
    for i,(k,v) in enumerate(zip(xx,yy)):
        record(a,panel,'Piecewise model',short,'SD',wave=k,years=mean_time.loc[k],
               level='Before step' if i<4 else 'After step',estimate=v)
    for key,txt in [('acute','Step'),('year6','Model 6-year contrast')]:
        effect(a,panel,txt,short,fits.loc[key])
        effect(a,panel,txt,short,raw.loc[key],'Points')
    for txt,key in [('ML step','exp_x_post: 1 vs 0'),('ML pre-slope','exp_x_time_pre')]:
        r=ml_fit.loc[key]
        record(a,panel,txt,short,'SD' if txt=='ML step' else 'SD/year',estimate=r.estimate,
               low=r.confidence_interval_lower,high=r.confidence_interval_upper,p=r.p_value)
    for name,count in [('Any visit',n),('At t0',at0),('At least 6 years',at6)]:
        record(a,panel,'Observed participants',short,level=name,n=count)
    total = f"{n:,} total, " if n!=at0 else ""
    lines = [(1.196, f"Step  {_number(acute.beta)} SD ({_number(raw.loc['acute'].beta,2)} pts)"),
             (1.126, f"Model 6-yr  {_number(six.beta)} SD ({_number(raw.loc['year6'].beta,2)} pts)"),
             (1.052, f"n = {total}{at0:,} at t0, {at6:,} at ≥6 yr")]
    for y,txt in lines:
        a.text(.005,y,txt,transform=a.transAxes,ha='left',va='center',fontsize=8.2,
               color=NAVY if y>1.1 else '#253A49',weight='bold' if y>1.1 else 'normal')
    for y,txt,ink in [(.940, f"Pre-shock P = {ev.pre_joint_p.iloc[0]:.3f}",NAVY),
                      (.868, f"ML pre-slope P = {ml_fit.loc['exp_x_time_pre','p_value']:.3f}",GREY),
                      (.250, f"Step P = {_sp(acute.p_value)}","#A83043"),
                      (.157, f"ML step  {_number(ml.estimate)} SD",NAVY),
                      (.086, f"P = {_sp(ml.p_value)}",NAVY)]:
        a.text(.032,y,txt,transform=a.transAxes,ha="left",va="center",fontsize=7.8,color=ink)


def fig2():
    table = _models().sort_index()
    pre = _data("table_s2_relative_wave_event_study.csv")
    extra = _json(RES/"secondary_and_sensitivity_results.json")
    visit = pd.read_csv(ROOT / "data_clean"/"dyadic_matched_piecewise_panel_33countries.csv",
                        usecols=["rel_wave","rel_time_yrs","ic4_z","ic5_z"])
    fig = plt.figure(figsize=(7.06, 8.06))
    grid = fig.add_gridspec(2,2,left=.108,bottom=.069,right=.997,top=.860,
                            wspace=.099/.395,hspace=.134/.352)
    a,b,c,d = [fig.add_subplot(cell) for cell in grid]
    for ax, key, title in [(a,"ic5_z","5-domain intrinsic capacity (SD)"),
                            (b,"ic4_z","4-domain functional reserve (SD)")]:
        _piecewise_wave(ax, visit, table, pre, key, title)
    handles = [_sym(BLUE, "o", "Pre-shock"), _sym(GREY, "o", "Reference"),
               _sym(RED, "o", "At or after shock"),
               Line2D([], [], c=NAVY, lw=1.4, ls="--", label="Piecewise model (calendar years)")]
    handles[1].set_markerfacecolor("white")
    fig.legend(handles=handles, ncol=4, loc="center", bbox_to_anchor=(.513,.978),
               handletextpad=.4, handlelength=1.7, columnspacing=1.8)
    domains = ["psych_z", "loc_z", "sens_z", "vit_z", "cog_z"]
    y = np.arange(len(domains))[::-1]
    c.set(xlim=(-.215, .045), ylim=(-.55,4.55), xlabel="Domain difference (SD)")
    c.set_xticks([-.2, -.15, -.1, -.05, 0])
    c.xaxis.set_major_formatter(_tick())
    c.set_yticks(y, ["Psychological", "Locomotor", "Sensory", "Vitality", "Cognition"])
    c.tick_params(axis="y", length=0, pad=6)
    _vline(c,0)
    keys = [("acute","Acute",RED,"o"), ("year4","4 years",BLUE,"s"), ("year6","6 years",TEAL,"D")]
    for j, (k,name) in enumerate(zip(y,domains)):
        if j % 2 == 0:
            c.axhspan(k-.47,k+.47, color="#F4F7F9", zorder=-1)
        for n,(term,when,ink,marker) in enumerate(keys):
            row = table.loc[("A_never",name,term)]
            _xci(c,k+.228*(1-n),row.beta,row.ci_low,row.ci_high,ink,marker,5.2)
            effect(c,'c',when,c.get_yticklabels()[j].get_text(),row,y=k+.228*(1-n))
    c.legend(handles=[_sym(col,m,t) for _,t,col,m in keys], loc="lower center",
             bbox_to_anchor=(.5,1.011),ncol=3,handlelength=1,handletextpad=.4,columnspacing=1.35)
    _waveaxis(d)
    ev_vit = pd.DataFrame(extra["vitality_event"]).sort_values("rel_wave")
    ev_cog = pre[pre.outcome.eq("cog_z")].sort_values("rel_wave")
    both = pd.concat([ev_vit,ev_cog])
    low = min(-.18, both.ci_low.min()-.025)
    high = max(.14, both.ci_high.max()+.113)
    d.set(ylim=(low,high),ylabel="Domain difference (SD)")
    d.set_yticks(np.arange(np.ceil(low*20)/20,high-.026,.05))
    for ev,off,ink,m,key in ((ev_vit,-.087,ORANGE,"o",'Vitality'), (ev_cog,.087,BLUE,"s",'Cognition')):
        _events(d,ev,off,ink,m,'d',key)
        d.plot(ev.rel_wave + np.where(ev.rel_wave.eq(-1),0,off),ev.beta,
               lw=.85, color=ink, alpha=.68, zorder=2)
    d.plot(-1,0,marker="o",mec=GREY,ms=5,mfc="white",zorder=5)
    d.legend(handles=[_sym(ORANGE,"o","Vitality"),_sym(BLUE,"s","Cognition")],
             loc="lower center",bbox_to_anchor=(.5,1.011),ncol=2,handlelength=1,
             handletextpad=.4,columnspacing=1.55)
    v = table.loc[("A_never","vit_z","post_slope")]
    vit = table.loc[("A_never","vit_z","acute")]
    cog = table.loc[("A_never","cog_z","acute")]
    effect(d,'d','Step','Cognition',cog)
    effect(d,'d','Step','Vitality',vit)
    effect(d,'d','Model 6-year contrast','Vitality',table.loc[('A_never','vit_z','year6')])
    effect(d,'d','Post-slope','Vitality',v,'SD/year')
    for x,txt,ink in [
        (.035, f"Vitality step\n{_number(vit.beta)} SD\nP = {vit.p_value:.3f}\n"
         f"6 years  {_number(table.loc[('A_never','vit_z','year6')].beta)} SD", "#A94835"),
        (.554, f"Cognition step\n{_number(cog.beta)} SD\nP = {cog.p_value:.3f}\n"
         f"Pre-shock P = {ev_cog.pre_joint_p.iloc[0]:.3f}",BLUE)]:
        d.text(x,.967,txt,fontsize=7.9,ha="left",va="top",color=ink,transform=d.transAxes,
               linespacing=1.25)
    d.text(.035,.04, f"Vitality slope\n{_number(v.beta,4)} SD/year\nP = {v.p_value:.3f}",
           fontsize=7.9,ha="left",va="bottom",color="#A94835",transform=d.transAxes,
           linespacing=1.25)
    for ax,letter in zip((a,b,c,d),"abcd"):
        label(ax,letter,x=-.267,y=1.16 if letter in 'ab' else 1.041)
    return fig


def _subgroup_forest(ax, is_cox):
    """Plot observed-record subgroup contrasts, excluding missing modifier records."""
    groups = _json(RES / "secondary_and_sensitivity_results.json")["sensitivity"]["subgroups"]["groups"]
    count = sum(sum(1 for r in g["levels"] if not r["is_missing"]) + 1 for g in groups)
    ax.set_ylim(-.65,count-.38)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    if is_cox:
        ax.set_xscale("log")
        ax.set(xlim=(.94,1.98), xlabel="CMPM (HR)")
        ax.set_xticks([1,1.25,1.5,1.8],["1.00","1.25","1.50","1.80"])
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set(xlim=(-.268,.016), xlabel="ΔIC4 (SD)")
        ax.set_xticks([-.2,-.1,0])
        ax.xaxis.set_major_formatter(_tick(1))
    _vline(ax,1 if is_cox else 0)
    yy = count
    for g in groups:
        yy -= 1
        caption = g["caption"]
        pint = g["cmpm_p_int" if is_cox else "ic4_p_int"]
        ax.axhspan(yy-.49,yy+.49, color="#ECF2F6", zorder=1.5)
        if not is_cox:
            ax.text(-.91,yy,caption,transform=ax.get_yaxis_transform(),
                    va="center",ha="left",fontsize=7.7,weight="bold",color=NAVY)
        ax.text(.5,yy,f"P = {pint:.4f}",transform=ax.get_yaxis_transform(),
                va="center",ha="center",fontsize=7.55,color=NAVY)
        for rec in g["levels"]:
            if rec["is_missing"]:
                continue
            name = rec["level"]
            est = rec["cmpm_hr" if is_cox else "ic4_beta"]
            lo = rec["cmpm_low" if is_cox else "ic4_low"]
            hi = rec["cmpm_high" if is_cox else "ic4_high"]
            pv = rec["cmpm_p" if is_cox else "ic4_p"]
            nn = rec["known_n_cmpm" if is_cox else "known_n_ic4"]
            yy -= 1
            if not is_cox:
                ax.text(-.86,yy,name,transform=ax.get_yaxis_transform(),va="center",
                        ha="left",fontsize=7.7)
            _xci(ax,yy,est,lo,hi,RED if is_cox else BLUE,
                 "s" if is_cox else "o",4.6)
            record(ax,'c','CMPM' if is_cox else 'IC4 change',caption,'HR' if is_cox else 'SD',
                   level=name,estimate=est,low=lo,high=hi,
                   p=pv,joint_p=pint,n=int(nn),
                   events=int(rec["cmpm_events"]) if is_cox else None,y=yy)


def _contours(ax):
    rows = _json(RES/"secondary_and_sensitivity_results.json")["evalues"]
    colors = [BLUE, RED, TEAL]
    ax.set(xlim=(1,4),ylim=(1,4),xlabel="Confounder–exposure RR",ylabel="Confounder–outcome RR")
    ticks = np.arange(1,4.1,.5)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.plot([1,4],[1,4],color="#A7B4BE",ls=(0,(2,2)),lw=.8,zorder=-1)
    for i,(rec,color) in enumerate(zip(rows,colors)):
        for target,ev,style in (("rr","point","-"),("lower","limit","--")):
            k = rec[target]
            # Start at the exact intersection with the top edge. Keeping the
            # path in the visible region also preserves clean editable paths.
            x = np.linspace(k * 3 / (4-k),4,1100)
            y = k * (x-1)/(x-k)
            e = rec[ev]
            assert abs(k+np.sqrt(k*(k-1))-e) < .008
            ax.plot(x,y,lw=1.15,ls=style,color=color)
            ax.plot(e,e,"o",ms=3.4,mec=color,mew=.82,mfc="white" if style=="--" else color,zorder=4)
            level = 'Point' if style=='-' else 'CI limit'
            record(ax,'d','E-value',rec['outcome'],'RR',level=level,estimate=e,x=e,y=e)
            for xx,yy in zip(x,y):
                record(ax,'d','Confounding contour',rec['outcome'],'RR',level=level,
                       estimate=k,x=xx,y=yy)
        ay = 1.405-.078*i
        ax.text(-.17,ay,rec["outcome"],va="center",ha="left",color=color,fontsize=8,
                weight="bold",transform=ax.transAxes)
        for position, k in [(.56,"point"),(.895,"limit")]:
            ax.text(position,ay,f"{rec[k]:.2f}",va="center",ha="center",fontsize=8,
                    transform=ax.transAxes)
    for xx,txt in [(-.17,"E-value"),(.56,"Point"),(.895,"CI limit")]:
        ax.text(xx,1.493,txt,fontsize=8.1,ha="left" if xx<0 else "center",va="center",
                weight="bold",transform=ax.transAxes)
    for y in (1.452,1.208):
        ax.plot([-.17,1.02],[y,y],transform=ax.transAxes,color="#B6C4CE",lw=.7,clip_on=False)
    ax.legend(handles=[Line2D([],[],c=GREY,lw=1.2,ls=ls,label=t) for ls,t in
                       [("-","Point"),("--","CI limit")]],loc="lower center",ncol=2,
              bbox_to_anchor=(.47,1.029),handletextpad=.5,columnspacing=1.5)


def fig5():
    t = _data("table4_resilience_buffers_and_subgroups.csv")
    t = t[t.model.eq("ols_pair_cluster")].set_index(
        ["modifier","level","outcome","term","contrast"]).sort_index()
    fig = plt.figure(figsize=(7.04,8.24))
    a,b = _row(fig,.142,.689,.346,.243,.159)
    requests = [("soc_active_tm1","psych_cont_z","acute","Social (t−1)\nMood, acute"),
                ("vig_active_tm1","ic5_z","year4","Vigorous (t−1)\nIC5, 4 years"),
                ("vig_active_tm1","ic5_z","year6","Vigorous (t−1)\nIC5, 6 years"),
                ("vig_active_t0","ic5_z","year4","Vigorous (t0)\nIC5, 4 years"),
                ("vig_active_t0","ic5_z","year6","Vigorous (t0)\nIC5, 6 years")]
    a.set(xlim=(-.100,.477),ylim=(-.56,4.56),xlabel="Activity interaction (SD)")
    a.set_xticks([-.1,0,.1,.2])
    a.xaxis.set_major_formatter(_tick(1))
    a.spines['bottom'].set_bounds(-.1,.23)
    a.xaxis.set_label_coords(.29,-.135)
    a.set_yticks([4,3,2,1,0],[s[3] for s in requests])
    a.tick_params(axis="y",length=0,pad=6)
    _vline(a,0)
    a.axhspan(-.49,1.49,color="#F3F7F9",zorder=-2)
    a.legend(handles=[_sym(BLUE,'o','t−1'),_sym('#B4502D','s','t0')],ncol=2,
             loc="lower center",bbox_to_anchor=(.26,1.012),handlelength=1,
             handletextpad=.42,columnspacing=1.1)
    for x,heading in [(.300,'Δβ'),(.423,'P')]:
        a.text(x,1.068,heading,ha='center',va='center',color=NAVY,fontsize=8,
               weight='bold',transform=a.get_xaxis_transform())
    for i,(mod,outcome,term,lab) in enumerate(requests):
        y = 4-i
        r = t.loc[(mod,"1",outcome,term,"interaction")]
        assert -.10<r.ci_low<=r.beta<=r.ci_high<.23
        ink,mark = (BLUE,"o") if i<3 else ('#B4502D','s')
        _xci(a,y,r.beta,r.ci_low,r.ci_high,ink,mark,5.7)
        a.text(.300,y,f"{r.beta:+.3f}",fontsize=8,color=ink,ha="center",va="center")
        a.text(.423,y,f"{r.p_value:.4f}",fontsize=7.8,ha="center",va="center")
        modifier,level=lab.split('\n')
        effect(a,'a','Activity interaction',modifier,r,level=level,y=y)
    b.set(xlim=(-.065,.28),ylim=(-.6,3.63),xlabel="Wealth interaction vs lowest tertile (SD)")
    b.set_yticks([3,2,1,0],["IC5, 4 years","IC5, 6 years","Mood, 4 years","Mood, 6 years"])
    b.tick_params(axis="y",length=0,pad=6)
    _vline(b,0)
    styles = [("2",BLUE,"s","Middle"),("3",TEAL,"D","Highest")]
    for i,(outcome,term) in enumerate([("ic5_z","year4"),("ic5_z","year6"),
                                      ("psych_cont_z","year4"),("psych_cont_z","year6")]):
        y = 3-i
        if i>=2:
            b.axhspan(y-.5,y+.5,color="#F3F7F9",zorder=-2)
        for j,(k,ink,m,wealth) in enumerate(styles):
            r = t.loc[("wealth_tertile_tm1",k,outcome,term,"interaction")]
            _xci(b,y+.135*(1-2*j),r.beta,r.ci_low,r.ci_high,ink,m,5.4)
            effect(b,'b','Wealth interaction',wealth+' vs lowest',r,
                   level=b.get_yticklabels()[i].get_text(),y=y+.135*(1-2*j))
    b.legend(handles=[_sym(ink,s,txt) for _,ink,s,txt in styles],ncol=2,
             loc="lower center",bbox_to_anchor=(.5,1.012),handlelength=1,
             handletextpad=.42,columnspacing=1.1)
    c1,c2 = _row(fig,.178,.07,.18,.481,.026)
    c1.set_gid("c")
    c2.set_gid("c_cox")
    # E-value panel is independent of the two paired forests. Its upper area
    # contains the threshold key and its lower area has continuous RR axes.
    d = fig.add_axes([.681,.07,.312,.326])
    d.set_gid("d")
    _subgroup_forest(c1,False)
    _subgroup_forest(c2,True)
    _contours(d)
    label(a,"a",x=-.403,y=1.127)
    label(b,"b",x=-.42,y=1.127)
    label(c1,"c",x=-.977,y=1.039)
    label(d,"d",x=-.315,y=1.53)
    return fig


def ed2():
    extra = _json(RES/"secondary_and_sensitivity_results.json")
    counts = _json(RES/"harmonization_audit.json")["matching"]
    counts['Dual_risk_strict']=extra['dual']
    new = pd.DataFrame(extra['dual_trajectory'])
    effects = pd.concat([_models(),new.set_index(["design","outcome","term"])]).sort_index()
    hazard = pd.DataFrame(extra["design_cox"]).set_index(["design","outcome","window"])
    assert effects.index.is_unique and hazard.index.is_unique and len(hazard)==30
    groups = [("A_never","A, never shocked",RED,"o"),
              ("A_risk_set","A, risk set",BLUE,"s"),
              ("ADL_stroke_never","ADL or stroke",TEAL,"D"),
              ("B_never","B, never shocked",NAVY,"^"),
              ("Dual_risk_strict","Dual-partner risk set","#8E52A2","P")]
    fig = plt.figure(figsize=(7.04,6.51))
    a,b = _row(fig,.107,.100,.362,.778,.163)
    handles = [_sym(col,m,f"{txt}\n{counts[design]['pairs']:,} pairs") for design,txt,col,m in groups]
    fig.legend(handles=handles,ncol=5,loc="center",bbox_to_anchor=(.515,.977),handletextpad=.32,
               columnspacing=1.55,handlelength=1.0)
    a.set(xlim=(-.235,.018),xlabel="Piecewise difference (SD)")
    a.set_xticks([-.20,-.15,-.10,-.05,0])
    a.xaxis.set_major_formatter(_tick())
    b.set_xscale("log")
    b.set(xlim=(.70,1.74),xlabel="Hazard ratio")
    b.set_xticks([.8,1,1.2,1.4,1.6],["0.8","1.0","1.2","1.4","1.6"])
    b.xaxis.set_minor_locator(NullLocator())
    _vline(a,0)
    _vline(b,1)
    contrast = [(key,term,f"{text}\n{when}") for key,text in [("ic5_z","IC5"),("ic4_z","IC4")]
                for term,when in [("acute","Acute"),("year4","4 years"),("year6","6 years")]]
    endpoints = [(key,w,f"{name}\n{when}") for key,name in
                 [('cmpm_broad_bin','Broad CMPM'),('cmpm_strict_bin','Strict CMPM'),('cmm3_bin','Somatic CMM')]
                 for w,when in [('t_gt_0','After t0'),('t_ge_0','At or after t0')]]
    for ax, rows, table, keys in [
            (a,contrast,effects,["beta","ci_low","ci_high"]),
            (b,endpoints,hazard,["ratio","ratio_low","ratio_high"])]:
        y = np.arange(len(rows))[::-1]
        ax.set_ylim(-.5,len(rows)-.5)
        ax.set_yticks(y,[v[2] for v in rows])
        ax.tick_params(axis="y",length=0,pad=7)
        for i,(k,w,caption) in enumerate(rows):
            if i%2==0:
                ax.axhspan(y[i]-.49,y[i]+.49,color="#F3F7F9",zorder=-2)
            for j,(design,group,colour,marker) in enumerate(groups):
                row = table.loc[(design,k,w)]
                mid,lo,hi=row[keys]
                left,right = ax.get_xlim()
                assert left<lo<=mid<=hi<right,(design,k,w,lo,hi)
                yy=y[i]+(2-j)*.173
                _xci(ax,yy,mid,lo,hi,colour,marker,5.4)
                metric,level=caption.split('\n')
                effect(ax,'a' if ax is a else 'b',metric,group,row,ratio=ax is b,
                       level=level,y=yy,design_pairs=counts[design]['pairs'])
    label(a,"a",x=-.28,y=1.025)
    label(b,"b",x=-.431,y=1.025)
    return fig


if __name__ == "__main__":
    for name, function in (("Figure_2",fig2),("Figure_5",fig5),("Extended_Data_Fig_2",ed2)):
        save(function(), name)
