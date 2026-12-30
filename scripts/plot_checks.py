"""Rebuild the figures for the visual review, from the companion root."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

navy, rust, blue, grey = '#18365D', '#AE4515', '#21699B', '#3B4C60'
plt.rcParams.update({'pdf.fonttype':42,'font.size':8.5,'axes.titlesize':9.5,
 'axes.titleweight':'bold','legend.fontsize':8.1,'axes.linewidth':1,
 'axes.edgecolor':navy,'text.color':navy,'axes.labelcolor':navy,
 'xtick.major.width':1,'ytick.major.width':1,'lines.linewidth':1.55})
def read(key):
    return json.loads(Path('data/'+key+'.json').read_text('utf8'))
def panels(wspace=.44,left=.107,right=.97,bottom=.2,top=.85,height=2.58):
    fig,(a,b)=plt.subplots(1,2,figsize=(5.5,height))
    fig.subplots_adjust(left=left,right=right,top=top,bottom=bottom,wspace=wspace)
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#DFE4EA',linewidth=.85)
    return fig,a,b
def save(fig,key):
    for ext in ('pdf','png'):
        fig.savefig('figures/fig_ch'+key+'_color.'+ext,dpi=300)
    print('Drawn',key,flush=True)
    plt.close(fig)
def terms(ax,labels):
    ax.set_yticks(np.arange(len(labels)),labels,fontsize=10.8)
    ax.tick_params(axis='y',pad=1.)
def compact(ax,loc='best',**kw):
    return ax.legend(loc=loc,framealpha=1,facecolor='white',edgecolor='white',
                     borderpad=.18,handlelength=1.45,handletextpad=.4,**kw)
def factors(ax,items,labels):
    ax.grid(False)
    ax.grid(axis='x',color='#DFE4EA',linewidth=.85)
    vals=[items[key]for key in labels]
    bars=ax.barh(range(len(vals)),vals,color=[navy]*(len(vals)-1)+[rust],height=.64)
    terms(ax,list(labels.values()))
    ax.set(xlim=(0,98),xticks=[0,20,40,60,80],xlabel='FORM importance (%)')
    ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)

samples=read('figure_samples')
ch3=read('ch03_verified_summary')
ch4=read('ch04_full_verified_summary')
ch6=read('ch06_full_verified_summary')
ch7=read('ch07_full_verified_summary')
labels={'f_c':r"$f'_c$",'A_s':r'$A_s$','d':'d','M_D':r'$M_D$','M_L':r'$M_L$',
        'f_y':r'$f_y$','theta_R':r'$\theta_R$'}

def steel():
    fig,l,r=panels(.51,.116,.96,.211)
    m=ch3['we31']
    tr=samples['steel']
    x,mean,lo,hi=np.array([[q['n']/1e6,1000*q['pf'],1000*q['ci_lo'],1000*q['ci_hi']]for q in tr]).T
    l.fill_between(x,lo,hi,color='#D5DFEA',label='95% Wilson')
    l.plot(x,mean,color=navy,label='MCS')
    l.axhline(m['form_pf']*1000,color=rust,ls='--',label='FORM')
    l.set(xlim=(0,10.25),ylim=(1.81,2.44),xticks=[0,2,4,6,8,10],
          xlabel='Draws (millions)',ylabel='Failures per 1,000',title='(a) Steel beam')
    compact(l,'upper right')
    z=np.array([.5,2,10,20,50])
    r.plot(z,40*z*1e6/2**20,'o-',ms=4,color=navy,label='Full array')
    r.plot(z,np.full_like(z,40*500000/2**20),'s--',ms=4,color=rust,label='500k chunk')
    r.set(xlim=(-2,52),ylim=(-70,2060),xticks=[0,10,20,30,40,50],
          xlabel='Draws (millions)',ylabel='Array size (MiB)',title='(b) Five variables')
    compact(r,'upper left')
    save(fig,'03_chunked_mcs')
    fig,l,r=panels(.42,.106,.978,.21)
    hist=m['history']
    l.plot([v['iter']for v in hist],[v['beta'] for v in hist],color=navy,marker='o',ms=4,label='iHL-RF')
    l.axhline(m['mcs_beta'],ls='--',color=rust,label='MCS (10M)')
    l.set(title='(a) FORM iterations',xlabel='Iteration',ylabel='Reliability index β',xticks=range(1,9),ylim=(2.84,3.43))
    compact(l,'upper right')
    f={x['name']:x['alpha_sq_pct']for x in m['mpp_rows']}
    factors(r,f,{'Z_p':r'$Z_p$','M_D':r'$M_D$','theta_R':r'$\theta_R$','f_y':r'$f_y$','M_L':r'$M_L$'})
    r.set_title('(b) Squared direction cosines',fontsize=8.4)
    save(fig,'03_beam_form')

def concrete():
    fig,l,r=panels(.47,.128,.976,.215)
    obj=samples['concrete']
    counts=np.array(obj['hist'])
    e=np.array(obj['edges'])
    assert sum(counts[e[:-1]<0])==385
    l.stairs(counts/(np.diff(e)*1e7),e,fill=True,color='#9BB1C8',edgecolor=navy,linewidth=1)
    l.axvline(0,ls='--',color=rust,label='Failure limit')
    l.set(xlim=(-110,400),ylim=(0,.014),xticks=[-100,0,100,200,300,400],
          yticks=[0,.004,.008,.012],title='(a) Simulated margin',xlabel='Margin g (kN·m)',ylabel='Density per kN·m')
    compact(l,'upper left')
    f={k:100*v for k,v in ch4['we41']['alpha_sq'].items()}
    factors(r,f,{k:labels[k]for k in ['A_s','f_c','d','M_D','f_y','theta_R','M_L']})
    r.set_title('(b) Local sensitivity')
    save(fig,'04_full_rc_flex')

def footing():
    q=read('ch05_full_verified_summary')['width_sweep']
    fig,l,r=panels(.48,.089,.972,.216)
    x=[v['b_m']for v in q]
    l.plot(x,[v['beta_neg05']for v in q],'o-',ms=4,color=navy,label='ρ = −0.50')
    l.plot(x,[v['beta_indep']for v in q],'s--',ms=4,color=rust,label='ρ = 0')
    l.axhline(3.8,color=grey,ls=':',label='RC2 (3.80)')
    l.set(title='(a) Bearing resistance',ylabel='FORM index β',ylim=(1.1,6.9))
    compact(l,'lower right',fontsize=7.9)
    r.plot(x,[100*v['dc_c2']for v in q],'o-',ms=4,color=rust)
    r.axhline(100,color=navy,ls='--',label='Limit (100%)')
    r.set(title='(b) EC7 DA1-C2',ylabel='Utilization (%)')
    compact(r,'upper right')
    for ax in [l,r]:ax.set_xlabel('Footing width B (m)')
    save(fig,'05_full_footing_width')

def ess():
    fig,l,r=panels(.56,.117,.97,.21)
    d=ch6['sigma_diag']
    l.plot(d['sigs'],d['ess'],'o-',ms=4,color=navy)
    l.axvline(1,ls='--',color=rust)
    l.set(title='(a) Column, 15k draws',xlabel='Proposal spread σ',ylabel='Failure ESS',ylim=(0,2300))
    q=ch6['we66_footing']
    y=np.cumprod([v['p_cond']for v in q['sus']['levels']])
    assert np.isclose(y[-1],q['sus']['pf'],rtol=1e-12,atol=0)
    r.semilogy(np.arange(len(y))+1,y,'s-',color=rust,ms=4,label='SubSim')
    r.axhline(q['is']['pf'],ls='--',color=navy,label='MPP-IS')
    r.set(title='(b) Footing',xlabel='Level',ylabel='Cumulative probability',xticks=range(1,6),ylim=(3e-6,.32))
    r.set_yticks([1e-1,1e-2,1e-3,1e-4,1e-5],['1e−1','1e−2','1e−3','1e−4','1e−5'])
    r.minorticks_off()
    compact(r,'upper right')
    save(fig,'06_full_ess_diag')

def whiskers(ax,stats,keys,y):
    ax.grid(False)
    ax.grid(axis='x',color='#DEE4EA',linewidth=.85)
    for offset,field,pr,color,mark,name in [(.15,'first_order','s1',blue,'o','First order'),
                                             (-.15,'total_order','st',rust,'s','Total order')]:
        x,lo,hi=100*np.array([[stats[a][k]for k in keys]for a in (field,pr+'_low',pr+'_high')])
        assert np.all((lo<=x)&(x<=hi))
        ax.errorbar(x,y+offset,xerr=[x-lo,hi-x],fmt=mark,ms=3.4,color=color,
                    capsize=2,capthick=1,elinewidth=1.15,label=name)
    ax.set_xlabel('Variance share (%)')

def sensitivity():
    fig,l,r=panels(.36,.078,.976,.208,.837,2.83)
    q=ch7['we71_rc_beam']
    oat=samples['concrete']['oat']
    keys=[v['name']for v in reversed(oat['rows'])]
    low,high=np.array([sorted([v['y_low'],v['y_high']])for v in reversed(oat['rows'])]).T-oat['y_base']
    y=np.arange(7)
    l.grid(False)
    l.barh(y,high-low,left=low,color=navy,height=.57)
    l.axvline(0,c=rust,ls='--',lw=1.1)
    l.set(title='(a) One input at a time',xlabel='Margin change (kN·m)',xticks=[-40,-20,0,20,40])
    terms(l,[labels[k]for k in keys])
    r.plot([100*q['form_a2'][k]for k in keys],y-.25,'D',color=grey,mfc='white',ms=3.7,label='FORM')
    whiskers(r,q['sobol'],keys,y+.10)
    terms(r,[labels[k]for k in keys])
    r.set(xlim=(-2,81),xticks=[0,20,40,60,80],xlabel='Index (%)',title='(b) Sobol and FORM')
    for ax in (l,r): ax.set_ylim(-.52,6.56)
    compact(r,'lower right',fontsize=7.9)
    save(fig,'07_full_rc_beam_gsa')
    fig,l,r=panels(.46,.088,.977,.21,.853,2.65)
    t=ch7['we73_footing']
    names={'gamma':'γ','c_prime':"c′",'theta_R':r'$\theta_R$','phi_prime':"φ′"}
    whiskers(l,t,names,np.arange(4))
    terms(l,list(names.values()))
    l.set(xlim=(-3,98),ylim=(-.55,3.57),xticks=[0,20,40,60,80],title='(a) Footing resistance')
    compact(l,'lower right')
    z=samples['slopes']
    for k,offset,c,mark,label in [('c_prime',-.14,navy,'s',"c′"),('phi_prime',0,blue,'o',"φ′"),('m_water',.14,rust,'^','Water')]:
        val,lo,hi=100*np.array([[row[u].get(k,0)for row in z]for u in ['total_order','st_low','st_high']])
        r.errorbar(np.arange(3)+offset,val,yerr=[val-lo,hi-val],color=c,fmt=mark,ms=4,capsize=2,label=label,elinewidth=1.15)
    r.set(xlim=(-.4,2.4),ylim=(-3,81),ylabel='Total index (%)',title='(b) Slope stability',xlabel='Water regime')
    r.set_xticks([0,1,2],['Dry','Monsoon','Typhoon'],fontsize=7.9)
    compact(r,'upper center',ncol=3,columnspacing=.42,fontsize=7.8)
    save(fig,'07_full_geotech_sobol')

if __name__=='__main__':
    steel()
    concrete()
    footing()
    ess()
    sensitivity()

