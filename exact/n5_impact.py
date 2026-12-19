"""Effect of the radial error of the saved n = 5 tensor (11 points instead of 13): entries, decay rates, time evolution.
Takes about a minute. Needs the saved tensor and src/mass/mass_n5_lag11.pkl. 'l4_stress' is a made-up initial state
that excites the affected modes; the other cases are those of time_evol/time_ev.py."""
import sys,pickle,numpy as np
from pathlib import Path
R=str(Path(__file__).resolve().parents[1])+'/'
sys.path[:0]=[R+'exact',R+'src']
from exact_tensor import factor
from sparse import ind
from math import sqrt
n=5;N=n**3
d=pickle.load(open(R+'src/results/tensor_n5_lag11_leb17_sparse_fast.pkl','rb'))['results']
M=pickle.load(open(R+'src/mass/mass_n5_lag11.pkl','rb')); Mi=np.linalg.inv(M)
A,G=factor(n,n)
old=np.zeros((N,N,N)); new=np.zeros((N,N,N))
for (a,b,c),v in d:
    i,s,u=ind(*a,n),ind(*b,n),ind(*c,n); old[i,s,u]=v
    key=(a[1],b[1],c[1])
    if key in A: new[i,s,u]=2*A[key][a[0],b[0],c[0]]*G[key][a[2]+a[1],b[2]+b[1],c[2]+c[1]]
# full exact tensor: is anything missed by the saved select list?
full=np.zeros((N,N,N))
for (i,s,u),a in A.items():
    for ki in range(n):
        for ks in range(n):
            for ku in range(n):
                ii=[ind(ki,i,m,n) for m in range(-i,i+1)];ss=[ind(ks,s,m,n) for m in range(-s,s+1)];uu=[ind(ku,u,m,n) for m in range(-u,u+1)]
                full[np.ix_(ii,ss,uu)]=2*a[ki,ks,ku]*G[i,s,u]
print('entries outside saved list, max/max: %.1e'%(np.abs(full-new).max()/np.abs(full).max()))
new=full
# where do they differ, by test/trial l
K=np.zeros(N,int);L=np.zeros(N,int)
for k in range(n):
    for l in range(n):
        for m in range(-l,l+1): K[ind(k,l,m,n)]=k;L[ind(k,l,m,n)]=l
rel={}
for key in sorted(A):
    ix=np.ix_(L==key[0],L==key[1],L==key[2]); o,w=old[ix],new[ix]; rel[key]=np.abs(o-w).max()/np.abs(w).max()
print('blocks (li,ls,lu) with rel diff >1e-9:',{k:'%.1e'%v for k,v in rel.items() if v>1e-9})
# operator after M^-1
Lo=np.einsum('ij,jsu->isu',Mi,old);Ln=np.einsum('ij,jsu->isu',Mi,new)
print('M^-1 Q: max diff/max %.1e'%(np.abs(Lo-Ln).max()/np.abs(Ln).max()))
# which entries are wrong: 11 Gauss points are exact up to degree 21 in r
D=K+L; deg=D[:,None,None]+D[None,:,None]+D[None,None,:]; big=np.abs(new)>1e-6*np.abs(new).max(); r=np.abs(old-new)[big]/np.abs(new)[big]; g=deg[big]
for name,q in (('degree <= 21',g<=21),('degree >= 22',g>=22)): print(f'{name}: {q.sum()} large entries, {(r[q]>1e-8).sum()} wrong, max rel err {r[q].max():.1e}')
# linearised about the k=0 Juttner (T=2)
f0=np.zeros(N);f0[0]=1
def lin(T): return np.einsum('isu,u->is',T,f0)+np.einsum('isu,s->iu',T,f0)
for l in range(5):
    ix=np.array([ind(k,l,0,n) for k in range(n)])
    eo=np.sort(np.linalg.eigvals(lin(Lo)[np.ix_(ix,ix)]).real);en=np.sort(np.linalg.eigvals(lin(Ln)[np.ix_(ix,ix)]).real)
    print('l',l,'eig exact',np.array2string(en,precision=6),'max rel diff %.1e'%(np.abs(eo-en).max()/np.abs(en).max()))
# time evolution exactly as time_ev.py
def run(T,f,nt=10000,dt=1e-3):
    t=1.;f=f.copy();F=[f.copy()];T2=T.reshape(N,-1)
    nz=np.nonzero(np.abs(T)>1e-1);v=T[nz]
    for i in range(nt):
        q=np.bincount(nz[0],v*f[nz[1]]*f[nz[2]],minlength=N)
        f=f+dt*.5*t**-1.5*(Mi@q);t+=dt;F.append(f.copy())
    return np.array(F)
def ic(case):
    f=np.zeros(N)
    for k,v in enumerate((2.,-.8,-.1,-.05,-.02)): f[ind(k,0,0,n)]=v
    if case=='dipole': f[ind(0,1,0,n)]=.1
    if case=='zero_momentum': f[ind(1,1,0,n)]=.1;f[ind(2,1,0,n)]=.1/sqrt(3)
    if case=='l4_stress':
        for l in range(1,5): f[ind(4,l,0,n)]=.02; f[ind(0,l,0,n)]=.05
    return f
for c in ('radial','dipole','zero_momentum','l4_stress'):
    a=run(old,ic(c));b=run(new,ic(c)); D=np.abs(a-b)
    print(f'{c:14s} max |df| over run {D.max():.1e} (max|f| {np.abs(b).max():.2f}); final {D[-1].max():.1e}; moments drift saved {np.abs((a[-1]-a[0])@M.T)[[0,1,2,3,25]].max():.1e} exact {np.abs((b[-1]-b[0])@M.T)[[0,1,2,3,25]].max():.1e}')
