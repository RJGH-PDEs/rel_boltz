"""The transport amplitude test of the manuscript for several expansion exponents q (a(t) = t^q; q = 0 is flat spacetime).
Clock d = int_1^t s^-q ds, the distance travelled by a particle: dH/dd + xihat.grad H = t^(-2q) Q(H,H). Without collisions the
curve is the same for every q, so the differences come only from how fast collisions fade. The tensor does not depend on q.
Writes data/transport_vary_q.npz and figures/transport_vary_q.png (about 1 min)."""
import time,numpy as np
from pathlib import Path
import transport_large_n as T
HERE=Path(__file__).resolve().parent
tt=lambda d,q: np.exp(d) if q==1 else (1+(1-q)*d)**(1/(1-q))
def run(K,L,q,AG,D=18.,h=.02,beta=.1):
    r=T.Run(K,L,1.,AG); B=r.T
    def f(d,g):
        x=np.fft.irfft(1j*T.KAP*np.fft.rfft(g,axis=-1),n=T.NX,axis=-1); o=np.zeros_like(g)
        for l,b in enumerate(B): o[l]-=b@x[l+1]; o[l+1]-=b.T@x[l]
        return o+(0 if q is None else tt(d,q)**(-2*q))*r.C(g) if q is not None else o
    g=np.zeros((L,K,T.NX)); g[0,0]=(1+beta*np.cos(T.XG))*T.te(0,0,0.)/np.sqrt(4*np.pi)
    c=[];s=[];cons=[]
    def rec(g):
        m=g[0,0].mean(); c.append(2*np.mean(g[0,0]*np.cos(T.XG))/m/beta)
        w=np.fft.rfft(g,axis=-1)[...,1]*2/T.NX/m/beta; a=np.abs(w)**2; hyd=a[0,:2].sum()+a[1,0]; s.append(np.sqrt(max(a.sum()-hyd,0))); cons.append([g[0,0].mean(),g[0,1].mean(),g[1,0].mean()])
    rec(g); n=int(round(D/h))
    for j in range(n):
        d=j*h; a=f(d,g); b=f(d+h/2,g+h/2*a); e=f(d+h/2,g+h/2*b); z=f(d+h,g+h*e); g=g+h/6*(a+2*b+2*e+z); rec(g)
    cons=np.array(cons); return h*np.arange(n+1),np.array(c),np.array(s),np.abs(cons-cons[0]).max()/cons[0,0]
if __name__=='__main__':
    t0=time.time(); AG=T.factor(12,12,T.te,T.te); out={}
    Q=[0.,.2,1/3,.5,2/3,1.,None]
    for q in Q:
        t1=time.time(); d,c,s,e=run(12,12,q,AG); s1=time.time()-t1; _,c8,s8,_=run(8,12,q,AG); _,cl,_,_=run(8,10,q,AG)
        out[q]=(c,s); tot='-' if q is None else (f'{(tt(18.,q)**(1-3*q)-1)/(1-3*q):.2f}' if abs(q-1/3)>1e-9 else f'{np.log(tt(18.,q)):.2f}')
        print(f'q={q if q is None else round(q,3)}: {s1:.0f} s; t at d=18: {"-" if q is None else f"{tt(18.,q):.3g}"}; total collisions int t^-3q dt = {tot}; conservation {e:.0e}; radial 8 vs 12 {np.abs(c-c8).max():.1e}, angular 10 vs 12 {np.abs(cl-c8).max():.1e}',flush=True)
    old=np.load(HERE/'data/transport_large_n.npz'); dd=2*(np.sqrt(old['t'])-1); c=run(8,12,.5,AG)[1]
    print('q=1/2 against the earlier run in t: %.1e'%np.abs(np.interp(dd,d,c)-old['coll1.0_K8_L12']).max()); print('no collisions against exact sin(d)/d: %.1e'%np.abs(out[None][0]-np.sinc(d/np.pi)).max())
    for name,i in (('density wave c/beta',0),('non-fluid part of the wave (norm)',1)):
        print(name); print('   d  ',*[f'{"no coll" if q is None else "q="+format(q,".2f"):>9}' for q in Q])
        for x in (0,1,2,3,4,6,8,10,12,14,16,18): print(f'{x:5d} ',*[f'{out[q][i][int(round(x/.02))]:+9.4f}' for q in Q])
    for a,b in ((6,12),(12,18)):
        w=(d>=a)&(d<=b); print(f'max |c/beta| for d in [{a},{b}]:',*[f'{np.abs(out[q][0])[w].max():.4f}' for q in Q])
    np.savez_compressed(HERE/'data/transport_vary_q.npz',d=d,**{f'{n}_{q}':v for q in Q for n,v in zip(('c','nonfluid'),out[q])})
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    f,a=plt.subplots(1,2,figsize=(12,4.6))
    for q,l,c,s in ((0.,'q = 0 (flat)','#2a6fbb','-'),(.5,'q = 1/2 (expanding)','#d1495b','-'),(1.,'q = 1','#e3a008','-'),(None,'no collisions','#555555','--')):
        for i in (0,1): a[i].plot(d,out[q][i],s,color=c,label=l,lw=2)
    a[0].axhline(0,color='k',lw=.5); a[0].set_ylabel(r'density wave $c/\beta$'); a[1].set_ylabel('non-fluid part of the wave (norm)')
    for x in a: x.set_xlabel(r'distance travelled by a particle, $d=\int_1^t s^{-q}\,ds$'); x.legend(frameon=False); x.spines[['top','right']].set_visible(False); x.set_xlim(0,18)
    f.tight_layout(); f.savefig(HERE/'figures/transport_vary_q.png',dpi=140)
