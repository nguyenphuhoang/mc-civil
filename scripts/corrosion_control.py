"""Supplementary frozen-age check. Uses a fresh stream and common input rows across ages."""
import sys,numpy as np
from pathlib import Path
sys.path.insert(0,'scripts')
from rebuild_ak import m,beam,rv
from mc_civil.mechanics import corroded_rebar_area_mm2
from scipy.stats import norm
inputs=beam[:2]+beam[3:]+[rv('T0','lognormal',10.,.25),rv('I','lognormal',1.5,.30)]
rng=np.random.default_rng(76401)
N=3_000_000
ages=[0,10,20,30,40,50]
counts=np.zeros(6,dtype=int)
sums=np.zeros(6)
for i in range(30):
 u=rng.random((100000,8))
 fc,fy,d,t,D,L,T,I=[r.ppf(u[:,j])for j,r in enumerate(inputs)]
 for j,age in enumerate(ages):
  area=corroded_rebar_area_mm2(age,T,I,n_bars=4,d0_mm=np.sqrt(1600/np.pi))
  vals=m.rc_beam_limit_state(np.column_stack([fc,fy,area,d,t,D,L]))
  counts[j]+=np.sum(vals<=0)
  sums[j]+=area.sum()
assert np.all(np.diff(counts)>=0)
print('Seed 76401; N 3000000; frozen-age control with common inputs.')
for j,age in enumerate(ages):
 lo,hi=m.wilson_ci(int(counts[j]),N)
 print(age,'mean As',sums[j]/N,'k',counts[j],'pf',counts[j]/N,'beta',norm.isf(counts[j]/N),'pointwise Wilson on beta',norm.isf(hi),norm.isf(lo))
print('PASS six ages. Supplementary experiment only.')
