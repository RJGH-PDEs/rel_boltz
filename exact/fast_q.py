"""C(g,g) from A and the Gaunt numbers, without the full tensor, in the matched basis (mass matrix = identity).
g has shape (L, 2L-1, K, X): l, m + l (padded), k, and X independent states (space nodes)."""
import numpy as np
from numba import njit,prange
from scipy.special import eval_genlaguerre
from exact_tensor import factor,mu
te=lambda k,l,r:mu(k,l)*eval_genlaguerre(k,2*l+2,r/2)/2**(l+1.5)      # test = trial / exp(-r/2)

@njit(parallel=True,fastmath=True)
def _apply(g,AA,ls,lu,task,ptr,ms,mu_,val,first,blk):
    L,MM,K,X=g.shape; out=np.zeros_like(g)
    for t in prange(task.shape[0]):                                   # one task per output (l, m): no write conflicts
        li,mi=task[t]; W=np.empty((K*K,X)); o=out[li,mi]
        for e in range(first[t],first[t+1]):                          # blocks (li; ls,lu) with ls <= lu
            b=blk[e]; W[:]=0.
            for z in range(ptr[e],ptr[e+1]):
                v=val[z]; S=g[ls[b],ms[z]]; U=g[lu[b],mu_[z]]
                for a in range(K):
                    for c in range(K):
                        w=W[a*K+c]
                        for x in range(X): w[x]+=v*S[a,x]*U[c,x]
            for k in range(K):
                for q in range(K*K):
                    f=AA[b,k,q]
                    for x in range(X): o[k,x]+=f*W[q,x]
    return out

class FastQ:
    def __init__(s,K,L,AG=None):
        s.K,s.L=K,L; A,G=AG or factor(K,L,te,te); s.A,s.G=A,G
        keys=[k for k in A if k[1]<=k[2]]
        s.AA=np.array([(A[i,a,b]+(A[i,b,a].transpose(0,2,1) if a!=b else 0)).reshape(K,K*K) for i,a,b in keys])
        s.ls=np.array([k[1] for k in keys]); s.lu=np.array([k[2] for k in keys])
        task,first,blk,ptr,ms,mm,val=[],[0],[],[0],[],[],[]
        for li in range(L):
            for mi in range(2*li+1):
                for b,k in enumerate(keys):
                    if k[0]!=li: continue
                    g=G[k][mi]; ix=np.argwhere(np.abs(g)>1e-13)
                    if len(ix)==0: continue
                    blk.append(b); ms+=list(ix[:,0]); mm+=list(ix[:,1]); val+=list(g[ix[:,0],ix[:,1]]); ptr.append(len(val))
                task.append((li,mi)); first.append(len(blk))
        s.args=[np.array(v) for v in (task,ptr,ms,mm,val,first,blk)]
    def __call__(s,g):
        t,p,ms,mm,v,f,b=s.args; return _apply(g,s.AA,s.ls,s.lu,t,p,ms,mm,v,f,b)
    def bytes(s): return s.AA.nbytes+sum(a.nbytes for a in s.args)

def full_entries(q):
    """The same operator as a list of nonzero entries (flat index l, m, k), for comparison."""
    K,L=q.K,q.L; I=lambda l,m,k:(l*(2*L-1)+m)*K+k; mx=max(np.abs(a).max() for a in q.A.values()); out=[]
    for (i,s,u),a in q.A.items():
        g=q.G[i,s,u]; kk=np.argwhere(np.abs(a)>1e-14*mx)
        for mi,ms,mm in np.argwhere(np.abs(g)>1e-13):
            out.append(np.column_stack([I(i,mi,kk[:,0]),I(s,ms,kk[:,1]),I(u,mm,kk[:,2]),a[tuple(kk.T)]*g[mi,ms,mm]]))
    E=np.concatenate(out); E=E[np.argsort(E[:,0],kind='stable')]; i=E[:,0].astype(int); n=L*(2*L-1)*K
    return np.searchsorted(i,np.arange(n+1)),E[:,1].astype(int),E[:,2].astype(int),E[:,3]
@njit(parallel=True,fastmath=True)
def full_apply(p,s,u,v,g):
    out=np.zeros_like(g)
    for i in prange(len(p)-1):
        o=out[i]
        for z in range(p[i],p[i+1]):
            a=g[s[z]]; b=g[u[z]]; f=v[z]
            for x in range(g.shape[1]): o[x]+=f*a[x]*b[x]
    return out

if __name__=='__main__':
    import time
    rng=np.random.default_rng(1); X=32
    def state(K,L):
        g=rng.normal(size=(L,2*L-1,K,X))
        for l in range(L): g[l,2*l+1:]=0
        return g
    def best(f,n=7):
        f(); r=[]
        for _ in range(n): t=time.perf_counter(); f(); r.append(time.perf_counter()-t)
        return min(r)*1e3
    for n in (3,5,8,10,12,15):
        t=time.time(); q=FastQ(n,n); t=time.time()-t; g=state(n,n); a=q(g); tf=best(lambda:q(g))
        # conserved: g_(0,0), momentum (l=1,k=0), energy (l=0,k=0,1)
        cons=max(np.abs(a[0,0,:2]).max(),np.abs(a[1,:3,0]).max())/np.abs(a).max(); s=f'n={n:2d}: build {t:6.1f} s; C(g,g) at {X} nodes {tf:7.2f} ms, {q.bytes()/1e6:6.1f} MB; conserved/max {cons:.0e}'
        if n<=8:
            E=full_entries(q); h=g.reshape(-1,X); b=full_apply(*E,h).reshape(g.shape); tb=best(lambda:full_apply(*E,h))
            s+=f' | full tensor {len(E[3])} entries, {tb:7.2f} ms, {sum(e.nbytes for e in E)/1e6:.0f} MB; difference {np.abs(a-b).max()/np.abs(b).max():.0e}'
        print(s,flush=True)
