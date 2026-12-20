"""The transport amplitude test of the manuscript (Section 7) at larger n, with the factored operator.
H(t0,x,xi) = (1 + beta cos x) J_2(xi): the solution is symmetric about the direction of x. Taking that direction as the polar axis,
only m = 0 is needed (the manuscript uses xi_1 and all m; the amplitude c(t) is the same)."""
import sys,time,numpy as np
from pathlib import Path
from fast_q import te
from exact_tensor import factor
from scipy.special import roots_genlaguerre
NX=32; XG=2*np.pi*np.arange(NX)/NX; KAP=2*np.pi*np.fft.rfftfreq(NX,2*np.pi/NX); KAP[-1]=0
def transport(K,L):
    """<xihat_z> between (l,k) and (l+1,k')"""
    x,w=roots_genlaguerre(K+L+1,2); r=2*x; w=8*w; R=[np.array([te(k,l,r)*r**l for k in range(K)]) for l in range(L)]
    return [(l+1)/np.sqrt((2*l+1)*(2*l+3))*(R[l]*w)@R[l+1].T for l in range(L-1)]
class Run:
    def __init__(s,K,L,coll=1.,AG=None):
        s.K,s.L,s.coll=K,L,coll; s.T=transport(K,L); s.bl=[]
        if coll:
            A,G=AG
            by={}
            for (i,a,b),v in A.items():
                if max(i,a,b)<L and a<=b:
                    g=G[i,a,b][i,a,b]; v=v[:K,:K,:K]
                    if a!=b: v=v+A[i,b,a][:K,:K,:K].transpose(0,2,1)
                    by.setdefault((a,b),[]).append((i,g*v.reshape(K,K*K)))
            s.bl=[(a,b,[i for i,_ in v],np.concatenate([w for _,w in v])) for (a,b),v in by.items()]
    def C(s,g):
        o=np.zeros_like(g); K=s.K
        for a,b,I,M in s.bl:
            W=(g[a][:,None]*g[b][None]).reshape(K*K,-1); o[I]+=(M@W).reshape(len(I),K,-1)
        return o
    def rhs(s,t,g):
        d=np.fft.irfft(1j*KAP*np.fft.rfft(g,axis=-1),n=NX,axis=-1); f=np.zeros_like(g)
        for l,B in enumerate(s.T): f[l]-=B@d[l+1]; f[l+1]-=B.T@d[l]
        f*=t**-.5
        return f+s.coll*t**-1.5*s.C(g) if s.coll else f
    def amplitude(s,tend,dt=.05,beta=.1):
        g=np.zeros((s.L,s.K,NX)); g[0,0]=1+beta*np.cos(XG); c=[beta]; t=1.; n=int(round((tend-1)/dt)); rho0=1/(np.sqrt(4*np.pi)*te(0,0,0.))
        # density = int H = sqrt(4 pi) (M g)_(0,0,0) with test function 1 = te(0,0)/te(0,0,0); normalize the mean to 1
        g*=1/(np.sqrt(4*np.pi)/te(0,0,0.)); 
        for j in range(n):
            t=1+j*dt; a=s.rhs(t,g); b=s.rhs(t+dt/2,g+dt/2*a); e=s.rhs(t+dt/2,g+dt/2*b); f=s.rhs(t+dt,g+dt*e); g=g+dt/6*(a+2*b+2*e+f)
            c.append(2*np.mean(g[0,0]*np.cos(XG))/np.mean(g[0,0]))
        s.g=g; return 1+dt*np.arange(n+1),np.array(c)/beta
if __name__=='__main__':
    P=Path.home()/'Documents/Research/Latex/relativistic_boltzmann_manuscript/data/transport_amplitude.npz'; old=np.load(P)
    tend=100.; KM,LM=8,24; t0=time.time(); AG=factor(KM,LM,te,te); print(f'A for K={KM}, L={LM}: {time.time()-t0:.0f} s',flush=True)
    t,e5=Run(5,5,1.,AG).amplitude(tend); print('n=5 with collisions against the manuscript data: max |dc/beta| %.1e'%np.abs(e5-old['collisional_n5']/.1).max())
    _,f5=Run(5,5,0.).amplitude(tend); print('n=5 without collisions: %.1e'%np.abs(f5-old['collisionless_n5']/.1).max(),flush=True)
    d=2*(np.sqrt(t)-1); ex=np.sinc(d/np.pi); R={}
    until=lambda c,r,tol:(t[np.argmax(np.abs(c-r)>tol)] if (np.abs(c-r)>tol).any() else np.inf)
    for coll in (1.,.1,0.):
        for K,L in [(4,4),(5,5),(6,6),(8,8),(8,10),(8,12),(8,16),(8,20),(8,24),(6,24),(4,24)]:
            t0=time.time(); R[coll,K,L]=Run(K,L,coll,AG).amplitude(tend)[1]
        ref=R[coll,8,24] if coll else ex
        print(f'collision strength {coll}: '+('reference K=8, L=24' if coll else 'reference exact'))
        for (c,K,L),v in R.items():
            if c==coll and not (coll and (K,L)==(8,24)): print(f'   K={K} L={L:2d}: max error {np.abs(v-ref).max():.1e}; within 0.01 until t = {until(v,ref,.01):.1f}, within 0.001 until t = {until(v,ref,.001):.1f}')
        sys.stdout.flush()
    if len(sys.argv)>1: np.savez_compressed(sys.argv[1],t=t,exact=ex,**{f'coll{c}_K{K}_L{L}':v for (c,K,L),v in R.items()})
