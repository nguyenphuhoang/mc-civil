"""Independent deterministic checks & grid enumeration. No imports from mc_civil.
SLSQP in independent Normal space; verify feasibility and re-solve from dispersed starts.
Run from data/ to recreate the beam and footing design grids. Illustrative cases only."""
import csv,math,itertools
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import ndtr,ndtri,betaincinv
from scipy.integrate import quad
from scipy.stats import norm
def ln(m,c,z):s=np.sqrt(np.log1p(c*c));return m*np.exp(s*z-.5*s*s)
def gu(m,c,z):return m-m*c*math.sqrt(6)/np.pi*(np.euler_gamma+np.log(-np.log(ndtr(np.clip(z,-8,8)))))
def demand(z):return 2100+210*z[0]+gu(1000,.20,z[1])
def solve(g,n):
 hits=[]
 for u in (np.zeros(n),np.linspace(-1,1,n)):
  q=minimize(lambda x:.5*x@x,u,method='SLSQP',constraints={'type':'eq','fun':g},options={'maxiter':130,'ftol':1e-11})
  if q.success and abs(g(q.x))<1e-7:hits.append(q)
 assert hits
 q=min(hits,key=lambda z:z.fun)
 return np.linalg.norm(q.x)*np.sign(g(np.zeros(n))),q.x,abs(g(q.x)),len(hits)
def beam(b,h,A):
 def margin(z):
  fc,fy=ln(34.5,.145,z[0]),ln(480.9,.05,z[1])
  T=A*(1+.02*z[2])*fy
  return (ln(1.02,.06,z[4])*T*(.99*(h-60)+10*z[3]-T/(1.7*fc*b))/1e6-126-12.6*z[5]-gu(95,.18,z[6]))/300
 beta,u,e,n=solve(margin,7)
 a=A*420/(.85*30*b);eps=.003*((h-60)*(.85-.05*2/7)/a-1)
 phiMn=.90*A*420*(h-60-a/2)/1e6 if eps>=.0051 else np.nan
 cost=160*b*h/1e6 +1.8*7850*A/1e6 +35*(b+2*h)/1000
 return (b,h,A,cost,phiMn,eps,beta,e,n,bool(.0033<=A/(b*(h-60))<=.018 and phiMn>=296 and beta>=3.8))
def bearing(c,phi,g,B,D):
 p=np.deg2rad(phi); t=np.tan(p);Nq=np.exp(np.pi*t)*(1+np.sin(p))/(1-np.sin(p))
 return B**2*(c*(Nq*(1+np.sin(p))-1)/t+g*D*Nq*(1+np.sin(p))+.7*g*B*(Nq-1)*t)
def foot_factory(r=-.5,cv=.3,pv=.1,rev=False):
 # For equal beta shape parameters (15,45), mean=30.
 a=((.5/pv)**2-1)/2
 phi=lambda z:15+30*betaincinv(a,a,ndtr(z))
 # One-dimensional Gauss-Hermite integration, conditioning lognormal on phi latent score.
 x,w=np.polynomial.hermite.hermgauss(60);x*=np.sqrt(2);w/=np.sqrt(np.pi)
 rho=brentq(lambda f:w@((ln(15,cv,x*f)*np.exp(.5*np.log1p(cv*cv)*(1-f*f))-15)*(phi(x)-30))/(15*cv*30*pv)-r,-.999,.999)
 def foot(B,D):
  def margin(z):
   u,v=z[0],rho*z[0]+np.sqrt(1-rho**2)*z[1]
   if rev:u,v=v,u
   return (ln(1,.10,z[3])*bearing(ln(15,cv,u),phi(v),19+.95*z[2],B,D)-demand(z[4:]))/5000
  return solve(margin,6)
 return foot
def sls(B):
 return solve(lambda z:(25-ln(1,.15,z[1])*demand(z[2:])*.91*.88/(B*ln(55,.3,z[0])))/25,4)[0]
def c2(B,D):return 3300/bearing(8,np.rad2deg(np.arctan(np.tan(np.deg2rad(27))/1.25)),19,B,D)
def main():
 print('parabola',quad(lambda u:norm.pdf(u)*ndtr(.2*u*u-3),-12,12,epsabs=1e-14))
 print('four-branch',2*ndtr(-3)+quad(lambda v:2*norm.pdf(v)*ndtr(-3-.2*v*v),-3,3)[0])
 print('eigen',np.linalg.eigvalsh([[1,.8,.8],[.8,1,-.5],[.8,-.5,1]]))
 for pars in [(-.5,), (0,),(.3,),(-.5,.15),(-.5,.3,.05),(-.5,.3,.10,True)]:
  fn=foot_factory(*pars); b,u,e,n=fn(2.5,1.5); print('FOOT',pars,b,ndtr(-b),'a2',np.round((u/b)**2,6))
  if pars in [(-.5,),(0,)]:
   print('root',brentq(lambda B:fn(B,1.5)[0]-3.8,2,3))
   for B in [2.2,2.4,2.6]:print(B,fn(B,1.5)[0],c2(B,1.5))
 for case in [(300,600,1600),(300,600,np.pi*22**2),(250,550,1850),(300,500,2038)]:print('beam refs',beam(*case))
 beamgrid=[beam(*t) for t in itertools.product([250,300,350],range(500,621,20),range(1400,2401,100))]
 for B in [None,250,300,350]:
  print('best beam',min((x for x in beamgrid if x[-1] and B in (None,x[0])),key=lambda z:z[3]))
 with open('beam_grid.csv','w',newline='')as o:
  w=csv.writer(o);w.writerow('b h As cost phiMn_if_TC eps beta residual starts_ok pass'.split());w.writerows(beamgrid)
 fn=foot_factory();rows=[]
 for i in range(20,31):
  B=i/10;s=sls(B)
  for j in range(10,21):
   D=j/10;beta,u,e,n=fn(B,D);cost=28*(B+.6)**2*D+220*(.5*B*B+.45**2*(D-.5))
   rows.append((B,D,cost,beta,e,n,c2(B,D),s))
 with open('foot_grid.csv','w',newline='')as o:
  w=csv.writer(o);w.writerow('B D cost beta residual starts_ok C2_ratio beta_SLS25'.split());w.writerows(rows)
 for target in [3.2,3.5,3.8,4.2,4.5]:
  print('target',target,min((x for x in rows if x[3]>=target),key=lambda x:x[2]))
 for x in rows:
  if x[0:2] in [(2.5,1.4),(2.2,1.7),(2.3,1.1),(2.7,1.1)]:print('published',x)
if __name__=='__main__':main()
