"""The transport test of the manuscript with larger waves, beta = 0.01 to 0.9, in flat spacetime (q = 0) and expanding (q = 1/2), and what
n = 5 gives for the same problem. Clock d as in transport_vary_q.py. The second harmonic (half the wavelength) is zero without
collisions. Also the resolution checks, including those of transport_large_n.py.
Writes data/transport_vary_beta.npz and figures/transport_n5_flat_vs_expanding.png (about 4 min)."""
import numpy as np
from pathlib import Path
import transport_large_n as T
from transport_vary_q import tt
HERE=Path(__file__).resolve().parent
def grid(n): T.NX=n; T.XG=2*np.pi*np.arange(n)/n; T.KAP=2*np.pi*np.fft.rfftfreq(n,2*np.pi/n); T.KAP[-1]=0
def run(K,L,q,beta,AG,coll=1.,D=18.,h=.02):
    """harmonics 1-3 of the density over its mean, non-fluid part of the first harmonic over beta, conservation error"""
    r=T.Run(K,L,1.,AG)
    def f(d,g):
        x=np.fft.irfft(1j*T.KAP*np.fft.rfft(g,axis=-1),n=T.NX,axis=-1); o=np.zeros_like(g)
        for l,b in enumerate(r.T): o[l]-=b@x[l+1]; o[l+1]-=b.T@x[l]
        return o if q is None else o+coll*tt(d,q)**(-2*q)*r.C(g)
    g=np.zeros((L,K,T.NX)); g[0,0]=(1+beta*np.cos(T.XG))*T.te(0,0,0.)/np.sqrt(4*np.pi); g0=g[:2].mean(-1).copy(); H=[];N=[];E=[]
    def rec():
        w=np.fft.rfft(g,axis=-1)*2/T.NX/g0[0,0]; H.append((w[0,0,1:4]).real); a=np.abs(w[...,1])**2
        N.append(np.sqrt(max(a.sum()-a[0,:2].sum()-a[1,0],0))/beta); m=g[:2].mean(-1); E.append(max(np.abs(m[0,:2]-g0[0,:2]).max(),abs(m[1,0]-g0[1,0])))
    rec()
    for j in range(int(round(D/h))):
        d=j*h; a=f(d,g); b=f(d+h/2,g+h/2*a); e=f(d+h/2,g+h/2*b); z=f(d+h,g+h*e); g=g+h/6*(a+2*b+2*e+z); rec()
    return np.array(H),np.array(N),max(E)/g0[0,0]
if __name__=='__main__':
    AG=T.factor(12,12,T.te,T.te); d=.02*np.arange(901); BB=(.01,.1,.5,.9); S={}; at=lambda x:int(round(x/.02))
    print('1. Size of the wave, 12 x 12 modes')
    for q in (0.,.5,None):
        for b in BB:
            h,n,e=S[q,b]=run(12,12,q,b,AG); lin=S[q,.01][0][:,0]/.01; k=np.abs(h[:,1]).argmax()
            print(f'   q={q} beta={b}: max |c/beta - linear| {np.abs(h[:,0]/b-lin).max():.1e}; second harmonic/mean density: max {abs(h[k,1]):.1e} at d={d[k]:.1f}, third {np.abs(h[:,2]).max():.1e}; non-fluid part at d=18 {n[-1]:.3f}; conservation {e:.0e}',flush=True)
    print('2. Error of n = 5 in c/beta against 12 x 12, by collision strength (total collisions up to d = 18: 18 x strength if flat, 1.8 x strength if q = 1/2)')
    for q in (0.,.5):
        for s in (1.,.3,.1):
            for b in (.1,.9):
                r=S[q,b] if s==1 else run(12,12,q,b,AG,s); x=run(5,5,q,b,AG,s); S['n5',q,s,b]=x; S['ref',q,s,b]=r; y=run(8,10,q,b,AG,s)
                print(f'   q={q} strength={s} beta={b}: n=5 {np.abs(x[0]-r[0])[:,0].max()/b:.1e}; 8 x 10 {np.abs(y[0]-r[0])[:,0].max()/b:.1e}; largest |c/beta| for d in [12,18] {np.abs(r[0][at(12):,0]).max()/b:.3f}',flush=True)
    print('3. Resolution, beta = 0.9: change in (first, second) harmonic over beta')
    for q in (0.,.5):
        r=S[q,.9][0]; p=lambda x:'%.1e, %.1e'%tuple(np.abs(x-r)[:,:2].max(0)/.9)
        a=p(run(8,12,q,.9,AG)[0]); b=p(run(12,10,q,.9,AG)[0]); c=p(run(12,12,q,.9,AG,h=.01)[0][::2]); grid(64); e=p(run(12,12,q,.9,AG)[0]); grid(32)
        print(f'   q={q}: K=8 {a}; L=10 {b}; half step {c}; 64 space points {e}',flush=True)
    print('4. Checks of transport_large_n.py: to t = 100, L = 12, beta = 0.1, q = 1/2')
    for c in (1.,.1,0.):
        R={K:T.Run(K,12,c,AG).amplitude(100.)[1] for K in (4,6,8,10,12)}
        print(f'   collisions {c}: against K=12:',*[f'K={K} {np.abs(R[K]-R[12]).max():.1e}' for K in (4,6,8,10)],'' if c else '; against exact: '+' '.join(f'K={K} {np.abs(R[K]-np.sinc(2*(np.sqrt(1+.05*np.arange(len(R[K])))-1)/np.pi)).max():.1e}' for K in R))
        if c:
            a=np.abs(T.Run(8,12,c,AG).amplitude(100.,dt=.025)[1][::2]-R[8]).max(); grid(64); b=np.abs(T.Run(8,12,c,AG).amplitude(100.)[1]-R[8]).max(); grid(32); print(f'      half step {a:.1e}; 64 space points {b:.1e}',flush=True)
    np.savez_compressed(HERE/'data/transport_vary_beta.npz',d=d,**{'_'.join(map(str,k))+s:v for k,r in S.items() for s,v in (('_harmonics',r[0]),('_nonfluid',r[1]))})
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f,a=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for x,q,l in ((a[0],0.,'Flat spacetime, q = 0'),(a[1],.5,'Expanding, q = 1/2')):
        x.plot(d,S[q,.9][0][:,0]/.9,color='#2a6fbb',lw=2.2,label='12 x 12 modes'); x.plot(d,S['n5',q,1.,.9][0][:,0]/.9,'--',color='#d1495b',lw=1.8,label='5 x 5 modes')
        x.axhline(0,color='k',lw=.5); x.set_title(l); x.set_xlabel(r'distance travelled by a particle, $d=\int_1^t s^{-q}\,ds$'); x.set_xlim(0,18); x.legend(frameon=False); x.spines[['top','right']].set_visible(False)
    a[0].set_ylabel(r'density wave $c/\beta$, with $\beta=0.9$'); f.tight_layout(); f.savefig(HERE/'figures/transport_n5_flat_vs_expanding.png',dpi=140)
