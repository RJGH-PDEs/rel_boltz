"""Collision tensor of the massless hard-ball Boltzmann operator, C = A * Gaunt. See README.md.
Weak form: the test function is moved to xi', and the integral over omega is done first:
  |xi'| = (E + |P| x)/2,  xi'.Phat = (|P| + E x)/2,  x = omega.Phat   (no square roots)
Left: three integrals (r, rho, cos angle), all of polynomials, exact with Gauss rules."""
import numpy as np
from scipy.special import eval_genlaguerre, roots_genlaguerre, lpmv, gammaln, eval_legendre
from math import factorial, pi
def Y(l,m,ct,ph):
    a=abs(m); N=np.sqrt((2*l+1)/(4*pi)*factorial(l-a)/factorial(l+a))*(np.sqrt(2) if m else 1)
    return N*lpmv(a,l,ct)*(np.cos(a*ph) if m>=0 else np.sin(a*ph))
def ylm_table(L,ct,ph): return [np.array([Y(l,m,ct,ph) for m in range(-l,l+1)]) for l in range(L)]
def gaunts(L):
    x,w=np.polynomial.legendre.leggauss(2*L+2); M=4*L+4; ph=2*pi*np.arange(M)/M
    X,P=np.meshgrid(x,ph,indexing='ij'); W=np.repeat(w[:,None],M,1)*2*pi/M
    T=ylm_table(L,X.ravel(),P.ravel()); W=W.ravel()
    return {(i,s,u):np.einsum('ap,bp,cp,p->abc',T[i],T[s],T[u],W,optimize=True)
      for i in range(L) for s in range(L) for u in range(L) if (i+s+u)%2==0 and abs(s-u)<=i<=s+u}
def mu(k,l): return np.exp(.5*(gammaln(k+1)-gammaln(k+2*l+3)))
def factor(K,L,test=None,trial=None,nr=None,nc=None):
    """A[(li,ls,lu)][ki,ks,ku]; test(k,l,r), trial(k,l,r): radial parts over r^l (trial without exp(-r/2))"""
    test=test or (lambda k,l,r: eval_genlaguerre(k,2*l+2,r))
    trial=trial or (lambda k,l,r: mu(k,l)*eval_genlaguerre(k,2*l+2,r))
    nr=nr or K+L; nc=nc or 2*L+K
    x,w=roots_genlaguerre(nr,2); r=2*x; w=8*w
    c,wc=np.polynomial.legendre.leggauss(nc)
    R,S,C=np.meshgrid(r,r,c,indexing='ij'); sh=R.shape
    E=R+S; P=np.sqrt(R**2+S**2+2*R*S*C); cP=(R+S*C)/P          # xi along z, zeta in the xz plane
    t,wt=np.polynomial.legendre.leggauss(K+L)
    W=w[:,None,None]*w[None,:,None]*wc*(1-C)/2*8*pi**2
    post=(E[...,None]+P[...,None]*t)/2; cs=np.clip((P[...,None]+E[...,None]*t)/2/post,-1,1)
    YP=ylm_table(L,cP.ravel(),np.zeros(cP.size)); YZ=ylm_table(L,c,np.zeros(nc)+0.)
    pole=ylm_table(L,np.array([1.]),np.array([0.])); G=gaunts(L)
    a=[np.array([2*pi*(test(k,l,post)*post**l*eval_legendre(l,cs))@wt for k in range(K)]) for l in range(L)]
    b=[np.array([4*pi*test(k,l,R)*R**l for k in range(K)]) for l in range(L)]
    tr=[np.array([trial(k,l,r)*r**l for k in range(K)]) for l in range(L)]
    A={}
    for (i,s,u),g in G.items():
        n2=(g**2).sum()
        # xi is at the pole, with polar angle of P measured in the same half plane as zeta
        gy=np.einsum('abc,b->ac',g,pole[s][:,0])/n2
        thP=gy@YZ[u]              # (mi, c)
        ang_g=(YP[i].reshape(2*i+1,*sh)*thP[:,None,None,:]).sum(0)
        ang_l=(pole[i][:,0]@thP)                                                        # c
        H=(a[i]*ang_g-b[i]*ang_l)*W
        A[i,s,u]=np.einsum('kxyc,sx,uy->ksu',H,tr[s],tr[u],optimize=True)
    return A,G
