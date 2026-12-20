"""The collision operator with no tensor, stable version. Derivation, tests and limits: light_cone.md. Use L <= 20. Basis and normalization of fast_q.py (matched basis): g[l, m+l, k].
On the light cone with t = 4 i rho/(1 + 4 i rho), z = 1 - t, the transforms are polynomials in t:
  u = int (f/|p|) e^{-ip.y}:  16 pi z / 2^1.5 sum_j (j+l)!/j! t^(l+j) sum_{k>=j} mu_k g_k
  F = int f e^{-ip.y}:        64 pi z / 2^1.5 (l+1)! sum_k mu_k g_k t^(l+k) [C(k+l+1,k) - C(k+l,k-1)/2 - C(k+l+1,k) t/2]
  J.J = z^2 V,  V = -8 F u_t - 16 z^2 u_t^2 - 16/t^2 (u Lam u - Lam(u^2)/2),  Lam = l(l+1);   gain^ = 2 pi z sum_m V_m t^m/(m+1).
Points: t on the unit circle (FFT), theta Gauss, phi uniform. Back: the two-term relation of F, solved for g_k upwards (factor sqrt(k/(k+2l+2)) < 1)."""
import numpy as np
from scipy.special import gammaln,roots_genlaguerre
from numpy.polynomial.legendre import leggauss
def legendre(L,m,x):
    j=np.arange(1,m+1); P=np.zeros((L-m,len(x)))
    P[0]=(-1)**m*np.sqrt((2*m+1)/(4*np.pi)*(2 if m else 1))*np.exp(.5*(np.log((2*j-1)/(2*j)).sum()+m*np.log1p(-x*x)))
    for l in range(m+1,L):
        b=np.sqrt(((l-1)**2-m*m)/(4*(l-1)**2-1))*P[l-m-2] if l>m+1 else 0
        P[l-m]=np.sqrt((4*l*l-1)/(l*l-m*m))*(x*P[l-m-1]-b)
    return P
def radial_table(K,l,r):
    """te(k,l,r) r^l e^{-r/4}, by the normalized recurrence in x = r/2, a = 2l+2"""
    x=r/2; a=2*l+2; h=np.zeros((K,len(r))); h[0]=np.exp(-.5*gammaln(a+1)+l*np.log(x)-x/2)/2**1.5
    for k in range(K-1): h[k+1]=((2*k+a+1-x)*h[k]-(np.sqrt(k*(k+a))*h[k-1] if k else 0))/np.sqrt((k+1)*(k+1+a))
    return h
class TensorFree:
    def __init__(s,K,L,loss=True):
        s.K,s.L=K,L; s.M=M=2*(K+L)+4; s.nt=nt=M//2+1; s.t=np.exp(2j*np.pi*np.arange(nt)/M); k=np.arange(K); s.l=np.arange(L)
        lg=gammaln; s.A=[];s.b0=[];s.b1=[];s.up=[]
        for l in range(L):
            lmu=.5*(lg(k+1)-lg(k+2*l+3)); q=np.exp(lmu+lg(k+l+1)-lg(k+1)); s.A.append(16*np.pi/2**1.5*q)             # u: t^(l+j)
            c=64*np.pi/2**1.5*np.exp(lmu+lg(k+l+2)-lg(k+1)); s.b0.append(c*(1-.5*k/(k+l+1))); s.b1.append(-.5*c)     # F: t^(l+k), t^(l+k+1)
            s.up.append(np.sqrt((k+1)/(k+2*l+3)))                                                                   # mu_{k+1}/mu_k
        x,w=leggauss(3*L//2+1); s.nth=len(x); s.nph=3*L; ph=2*np.pi*np.arange(s.nph)/s.nph; s.w=w*2*np.pi/s.nph
        s.ms=list(range(1-L,L)); P=[legendre(L,m,x) for m in range(L)]; s.P=[P[abs(m)] for m in s.ms]; s.trig=np.array([np.cos(m*ph) if m>=0 else np.sin(-m*ph) for m in s.ms])
        sth=np.sqrt(1-x*x); n=[sth[:,None]*np.cos(ph),sth[:,None]*np.sin(ph),np.repeat(x[:,None],s.nph,1)]
        if loss:                                                        # f (rho - phat.j): couples l to l+1
            r,wr=roots_genlaguerre(K+L+2,2); r=2*r; R=[radial_table(K,l,r) for l in range(L)]; W=np.exp(np.log(8*wr)+r/2)
            s.R=[(R[l]*W)@R[l+1].T for l in range(L-1)]; Y=[np.array([(s.P[m+L-1][l-abs(m)][:,None]*s.trig[m+L-1][None]) for m in range(-l,l+1)]).reshape(2*l+1,-1) for l in range(L)]
            ww=np.repeat(s.w,s.nph); s.X=[[(Y[l]*(ww*c.ravel()))@Y[l+1].T for c in n] for l in range(L-1)]; s.Y1=.5/np.sqrt(np.pi)
            s.m0=np.array([(R[0][kk]*W*np.exp(-r/4)*1).sum() for kk in range(K)]); s.m1=np.array([(R[1][kk]*W*np.exp(-r/4)).sum() for kk in range(K)]) if L>1 else None
    def ang(s,C):
        """C[l, m+l, t] -> points [t, th, ph]"""
        L=s.L; v=np.array([np.array([C[l,l+m] for l in range(abs(m),L)]).T@P for m,P in zip(s.ms,s.P)])
        return np.tensordot(v,s.trig,(0,0))
    def back(s,q):
        L=s.L; z=(q@s.trig.T)*s.w[None,:,None]; o=np.zeros((L,2*L-1,q.shape[0]),complex)
        for i,(m,P) in enumerate(zip(s.ms,s.P)):
            a=z[:,:,i]@P.T
            for l in range(abs(m),L): o[l,l+m]=a[:,l-abs(m)]
        return o
    def gain(s,g):
        K,L,M=s.K,s.L,s.M; cu=np.zeros((L,2*L-1,M)); cF=np.zeros((L,2*L-1,M))
        for l in range(L):
            S=g[l].copy()
            for k in range(K-2,-1,-1): S[:,k]+=s.up[l][k]*S[:,k+1]
            cu[l,:,l:l+K]=S*s.A[l]; cF[l,:,l:l+K]=g[l]*s.b0[l]; cF[l,:,l+1:l+K+1]+=g[l]*s.b1[l]
        z=lambda c: c-np.concatenate([np.zeros_like(c[...,:1]),c[...,:-1]],-1); cu,cF=z(cu),z(cF); n=np.arange(M); du=np.zeros_like(cu); du[...,:-1]=cu[...,1:]*n[1:]
        ev=lambda c: np.conj(np.fft.rfft(c,axis=-1)); lam=(s.l*(s.l+1))[:,None,None]
        F,u,ut=ev(cF),ev(cu),ev(du); Lu=s.ang(lam*u); F,u,ut=s.ang(F),s.ang(u),s.ang(ut); t=s.t[:,None,None]
        V=s.back(-8*F*ut-16*(1-t)**2*ut**2-16/t**2*u*Lu)+8*lam*s.back(u*u/t**2)
        c=np.fft.irfft(np.conj(V),n=M,axis=-1)*2*np.pi/(n+1); o=np.zeros_like(g)
        for l in range(L):
            p=0
            for k in range(K):
                p=(c[l,:,l+k]-(s.b1[l][k-1]*p if k else 0))/s.b0[l][k]; o[l,:,k]=p
        return o
    def loss(s,g):
        L=s.L; rho=np.sqrt(4*np.pi)*g[0,0]@s.m0; o=rho*g
        if L>1:
            j1=np.sqrt(4*np.pi/3)*(g[1,:3]@s.m1); j=np.array([-j1[2],-j1[0],j1[1]])   # m = 1, -1, 0: sign of lpmv
            for l in range(L-1):
                X=sum(a*b for a,b in zip(j,s.X[l])); o[l+1,:2*l+3]-=X.T@(g[l,:2*l+1]@s.R[l]); o[l,:2*l+1]-=X@(g[l+1,:2*l+3]@s.R[l].T)
        return 2*np.pi*o
    def __call__(s,g): return s.gain(g)-s.loss(g)
if __name__=='__main__':
    import time
    from fast_q import FastQ
    rng=np.random.default_rng(3)
    def rand(K,L):
        g=np.zeros((L,2*L-1,K))
        for l in range(L): g[l,:2*l+1]=rng.normal(size=(2*l+1,K))
        return g
    for K,L in ((2,2),(3,3),(5,5),(8,8),(10,10),(12,12),(15,15),(30,5),(5,15)):
        t0=time.time(); q=FastQ(K,L); tb=time.time()-t0; g=rand(K,L); a=q(g[...,None])[...,0]; t0=time.time(); T=TensorFree(K,L); ts=time.time()-t0; b=T(g); t0=time.time(); [T(g) for _ in range(3)]; te_=(time.time()-t0)/3
        d=np.abs(a-b); hi=d[L-1].max()/np.abs(a[L-1]).max(); cons=max(np.abs(b[0,0,:2]).max(),np.abs(b[1,:3,0]).max())/np.abs(b).max()
        print(f'K={K:2d} L={L:2d}: largest difference {d.max()/np.abs(a).max():.1e}; only the highest l {hi:.1e}; conserved {cons:.0e}; setup {ts:.2f} s (tensor {tb:.1f} s), one evaluation {te_*1e3:.1f} ms',flush=True)
