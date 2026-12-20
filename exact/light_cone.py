"""Test: the collision operator from products at points on the light cone, no tensor. Prototype: see light_cone.md.
F(x) = int f e^{-i(|p||x| - p.x)} dp, u(x) = the same for f/|p|. Then J.J = 2i F u_r + |grad u|^2 and gain^(x) = 2 pi int_0^1 (J.J)(a x) da.
All in powers of rho = |x|, on a circle in the complex rho plane."""
import numpy as np
from fast_q import FastQ,te
from scipy.special import roots_genlaguerre,gammaln,lpmv
from numpy.polynomial.legendre import leggauss
def kappa(l,N):
    """Taylor coefficients of i^l e^{-iz} j_l(z): z^(l+j), j < N"""
    # i^l e^{-iz} j_l = (i z)^l 2^l l!/(2l+1)! 1F1(l+1; 2l+2; -2iz)   (from e^{iz} j_l with z -> -z)
    j=np.arange(N); la=gammaln(l+1+j)-gammaln(l+1)-gammaln(2*l+2+j)+gammaln(2*l+2)-gammaln(j+1)+j*np.log(2)+l*np.log(2)+gammaln(l+1)-gammaln(2*l+2)
    return (1j)**l*(-1j)**j*np.exp(la)
def harm(L,x,phi):
    Y={}
    for l in range(L):
        for m in range(-l,l+1):
            a=abs(m); c=np.sqrt((2*l+1)/(4*np.pi)*np.exp(gammaln(l-a+1)-gammaln(l+a+1)))*(np.sqrt(2) if m else 1)
            Y[l,m]=(c*lpmv(a,l,x)[:,None]*(np.cos(a*phi) if m>=0 else np.sin(a*phi))[None]).ravel()
    return Y
class Cone:
    def __init__(s,K,L,R=.1):
        s.K,s.L=K,L; D=K+L-2; s.N=N=2*D+6; s.rho=R*np.exp(2j*np.pi*np.arange(N)/N)
        x,w=leggauss(3*L//2+2); M=3*L+2; ph=2*np.pi*np.arange(M)/M; s.w=np.repeat(w*2*np.pi/M,M); s.Y=harm(L,x,ph); s.mu=np.repeat(x,M); st=np.sqrt(1-s.mu**2); P=np.tile(ph,len(x)); s.n=np.array([st*np.cos(P),st*np.sin(P),s.mu])
        r,wr=roots_genlaguerre(K+L+D+4,2); r=2*r; wr=8*wr; s.r,s.wr=r,wr          # weight r^2 e^{-r/2}
        s.F,s.U,s.dU,s.T,s.B=[],[],[],[],[]
        for l in range(L):
            t=np.array([te(k,l,r)*r**l for k in range(K)]); J=D+2-l; k=kappa(l,J+1); j=np.arange(J+1)
            m1=4*np.pi*k*np.array([(t*wr*r**(l+i)).sum(1) for i in j]).T; m0=4*np.pi*k*np.array([(t*wr*r**(l+i-1)).sum(1) for i in j]).T
            z=s.rho[None]**(l+j)[:,None]; s.F.append(m1@z); s.U.append(m0@z); s.dU.append(m0@((l+j)[:,None]*z/s.rho)); s.T.append(t)
            # phi_k = sum_j c_kj r^(l+j); int g r^(l+j) Y = [rho^(l+j)] g^ / (4 pi kappa)
            c=np.array([np.polynomial.polynomial.polyfit(r[:K+2]/r[K+1],te(kk,l,r[:K+2]),K-1)/r[K+1]**np.arange(K) for kk in range(K)]) if K>1 else np.array([[te(0,l,0.)]])
            jj=np.arange(K); fft=np.exp(-2j*np.pi*np.outer(l+jj,np.arange(N))/N)/N/R**(l+jj)[:,None]
            s.B.append(c@(fft/(4*np.pi*k[:K,None])*(2*np.pi/(l+jj+1))[:,None]))
    def __call__(s,g):
        L,K=s.L,s.K; pt=lambda X:sum(np.outer(g[l,l+m]@X[l],s.Y[l,m]) for l in range(L) for m in range(-l,l+1))
        F,U,dU=pt(s.F),pt(s.U),pt(s.dU); LU=pt([l*(l+1)*s.U[l] for l in range(L)]); rr=s.rho[:,None]
        W1=(2j*F*dU+dU*dU+U*LU/rr**2)*s.w; W2=U*U/rr**2*s.w
        f=pt(s.T); rho=(s.wr@f)@s.w; j=s.n@((s.wr@f)*s.w); Lo=2*np.pi*f*(rho-j@s.n)*s.w; out=np.zeros_like(g); im=0
        for l in range(L):
            for m in range(-l,l+1):
                a=s.B[l]@(W1@s.Y[l,m]-l*(l+1)/2*(W2@s.Y[l,m])); im=max(im,np.abs(a.imag).max()); out[l,l+m]=a.real-(s.T[l]*s.wr)@(Lo@s.Y[l,m])
        s.im=im; return out
if __name__=='__main__':
    rng=np.random.default_rng(3)
    for n in (2,3,4,5,6,8,10):
        q=FastQ(n,n); g=np.zeros((n,2*n-1,n))
        for l in range(n): g[l,:2*l+1]=rng.normal(size=(2*l+1,n))
        a=q(g[...,None])[...,0]
        for R in (.05,.1,.2):
            try: c=Cone(n,n,R); b=c(g); print(f'n={n} R={R}: largest difference {np.abs(a-b).max()/np.abs(a).max():.1e}, imaginary part {c.im/np.abs(a).max():.0e}; points {len(c.rho)} x {len(c.w)}',flush=True)
            except Exception as e: print(n,R,repr(e)); break
