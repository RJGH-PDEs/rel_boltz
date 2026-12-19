"""Mass matrix condition number, the matched basis (Laguerre in r/2), and an exact radial solution."""
import numpy as np,time
from exact_tensor import *
from scipy.integrate import solve_ivp
# 1. condition number of the mass matrix in the current basis
from scipy.special import roots_genlaguerre
for n in (3,4,5,10,15,20):
    x,w=roots_genlaguerre(2*n+2,2); r=2*x; B=np.array([eval_genlaguerre(k,2,r) for k in range(n)])
    M=(B*w*8)@(np.array([mu(k,0) for k in range(n)])[:,None]*B).T
    print('cond M, l=0, n',n,f'{np.linalg.cond(M):.1e}')
# 2. matched basis: Laguerre in r/2, M = identity
te=lambda k,l,r: mu(k,l)*eval_genlaguerre(k,2*l+2,r/2)/2**(l+1.5)
for n in (5,10,15):   # n = 20 takes about 160 s
    t=time.time(); A,_=factor(n,n,te,te); t=time.time()-t
    A2,_=factor(n,n,te,te,nr=2*n+6,nc=3*n+8)
    mx=max(np.abs(a).max() for a in A.values())
    print(f'matched n={n}: {t:.1f} s, {sum(a.size for a in A.values())} numbers, {sum(a.size for a in A.values())*8/1e6:.1f} MB, max {mx:.2f}, self-check {max(np.abs(A[k]-A2[k]).max() for k in A)/mx:.1e}, nonzero {sum((np.abs(a)>1e-11*mx).sum() for a in A.values())/sum(a.size for a in A.values()):.2f}')
    if n==5: 
        a=A[0,0,0]; print('radial: nonzero only where ks+ku=ki, or a loss term:',[(i,s,u) for i in range(5) for s in range(5) for u in range(5) if abs(a[i,s,u])>1e-12*mx])
# 3. exact solution (Bazow et al.): F = e^{-r/K}[(4K-3)/K^4 + (1-K) r/K^5]/(8 pi), K = 1 - exp(-tau/6)/4, tau = 2 pi rho * time
# here in units r/2 -> temperature 2 : F2(r) = F(r/2)/8
def F(r,tau):
    K=1-np.exp(-tau/6)/4; x=r/2
    return np.exp(-x/K)*((4*K-3)/K**4+(1-K)*x/K**5)/(8*np.pi)/8
for n in (4,8,12,16):
    A,G=factor(n,1,te,te); Q=A[0,0,0]*G[0,0,0][0,0,0]
    x,w=roots_genlaguerre(60,2); r=2*x; w=8*w; B=np.array([te(k,0,r) for k in range(n)])*np.sqrt(1/(4*np.pi))
    proj=lambda tau: 4*np.pi*(B*w)@(F(r,tau)*np.exp(r/2))
    s=solve_ivp(lambda t,g: np.einsum('isu,s,u->i',Q,g,g)/(2*np.pi),(0,12),proj(0.),rtol=1e-12,atol=1e-14,t_eval=[1,5,12])
    print('exact solution, n',n,['coeff err %.1e  function err/peak %.1e'%(np.abs(s.y[:,j]-proj(t)).max(),np.abs((s.y[:,j]@B)*np.exp(-r/2)-F(r,t)).max()/F(r,t).max()) for j,t in enumerate(s.t)])
