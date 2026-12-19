"""Is exact_tensor.py right? Each step of the derivation on its own, then whole blocks, then physics.
Reference side: postcoll_F, postcoll_G, kernel, basis_eval from src/ (the original code), never exact_tensor.py.
  1  |xi'| and xi'.Phat formulas                      against postcoll_F at random points
  2  int phi_klm(xi') d omega = a_kl(E,|P|) Y_lm(Phat)   against a sphere quadrature of basis_eval(postcoll_F)
  3  A, whole blocks, up to n = 10                    against the ORIGINAL form (collision in the trial functions),
     summed over m with the Gaunt numbers; that sum is rotation invariant, which fixes xi and the plane of zeta
  4  conservation, symmetry, null space of the linearized operator; C(J,J) = 0 for a moving Juttner"""
import sys,time,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from numba import njit,prange
from scipy.special import eval_genlaguerre,eval_legendre,roots_genlaguerre
from integrand_numba import postcoll_F,postcoll_G,kernel,sph_to_cart
from basis_numba import basis_eval,gen_laguerre,spher_const,mu_const as mu
from exact_tensor import factor      # the code under test, used nowhere on the reference side
rng=np.random.default_rng(0)
def sphere(N):   # exact up to degree N
    x,w=np.polynomial.legendre.leggauss(N//2+1); M=N+1; ph=2*np.pi*(np.arange(M)+.37)/M
    X,P=np.meshgrid(np.arccos(x),ph,indexing='ij'); return X.ravel(),P.ravel(),np.repeat(w,M)*2*np.pi/M
def randpt(): return rng.gamma(3,2),np.arccos(rng.uniform(-1,1)),rng.uniform(-np.pi,np.pi)
cart=lambda a:np.array(sph_to_cart(*a))

def step1():
    e=0
    for _ in range(2000):
        a,b=randpt(),randpt(); t,p=randpt()[1:]; xi,ze,om=cart(a),cart(b),cart((1.,t,p))
        q=postcoll_F(*a,*b,t,p); v=cart(q); E=a[0]+b[0]; P=np.linalg.norm(xi+ze); x=om@(xi+ze)/P
        e=max(e,abs(q[0]-(E+P*x)/2)/E,abs(v@(xi+ze)/P-(P+E*x)/2)/E)
    print(f'1  formulas for xi\', 2000 random points: max error {e:.1e}')

def step2(n=10,npts=6):
    T,Ph,W=sphere(2*n+2); x,w=np.polynomial.legendre.leggauss(n+2); e=0
    for _ in range(npts):
        a,b=randpt(),randpt(); Pv=cart(a)+cart(b); P=np.linalg.norm(Pv); E=a[0]+b[0]
        pc=np.array([postcoll_F(*a,*b,t,p) for t,p in zip(T,Ph)]); tP,pP=np.arccos(Pv[2]/P),np.arctan2(Pv[1],Pv[0])
        r=(E+P*x)/2; c=(P+E*x)/2/r
        for k in range(n):
            for l in range(n):
                akl=2*np.pi*w@(eval_genlaguerre(k,2*l+2,r)*r**l*eval_legendre(l,c))
                for m in range(-l,l+1):
                    C=spher_const(l,m); v=np.array([basis_eval(k,l,m,C,*q) for q in pc])
                    e=max(e,abs(W@v-akl*basis_eval(0,l,m,C,1.,tP,pP))/(W@np.abs(v)))
    print(f'2  omega integral, all (k,l,m) with n = {n}, {npts} random (xi,zeta): max relative error {e:.1e}')

@njit(parallel=True)
def original_block(K,li,ls,lu,ci,ms,cs,mu_,cu,g,scale,r,w,c,wc,T,Ph,W):
    """sum over m of Gaunt * (original integrand). Rotation invariant, so xi is put on the z axis and zeta in the xz plane."""
    nr=len(r); out=np.zeros((nr*nr,2,K,K,K))
    for ab in prange(nr*nr):
        a=ab//nr; b=ab%nr; S=np.zeros((K,K)); S2=np.zeros((K,K)); Rs=np.zeros(K); Ru=np.zeros(K)
        for j in range(len(c)):
            t=np.arccos(c[j]); px,py,pz=sph_to_cart(r[a],0.,0.); qx,qy,qz=sph_to_cart(r[b],t,0.)
            kw=.5*kernel(px,py,pz,qx,qy,qz)*w[a]*w[b]*wc[j]*8*np.pi**2
            for o in range(len(W)+1):
                if o<len(W):
                    A=postcoll_F(r[a],0.,0.,r[b],t,0.,T[o],Ph[o]); B=postcoll_G(r[a],0.,0.,r[b],t,0.,T[o],Ph[o]); f=kw*W[o]
                else: A=(r[a],0.,0.); B=(r[b],t,0.); f=-kw*4*np.pi
                y=0.
                for z in range(len(g)): y+=g[z]*basis_eval(0,ls,ms[z],cs[z],A[0],A[1],A[2])*basis_eval(0,lu,mu_[z],cu[z],B[0],B[1],B[2])
                for k in range(K): Rs[k]=gen_laguerre(k,2*ls+2,A[0]/scale); Ru[k]=gen_laguerre(k,2*lu+2,B[0]/scale)
                for k in range(K):
                    for q in range(K): v=f*y*Rs[k]*Ru[q]; S[k,q]+=v; S2[k,q]+=abs(v)
        yi=basis_eval(0,li,0,ci,r[a],0.,0.)
        for k in range(K): z_=yi*gen_laguerre(k,2*li+2,r[a]/scale); out[ab,0,k]=S*z_; out[ab,1,k]=S2*abs(z_)
    return out

def gaunt_ref(li,ls,lu):
    T,Ph,W=sphere(li+ls+lu); Y=lambda l:np.array([[basis_eval(0,l,m,spher_const(l,m),1.,t,p) for t,p in zip(T,Ph)] for m in range(-l,l+1)])
    return np.einsum('ap,bp,cp,p->abc',Y(li),Y(ls),Y(lu),W,optimize=True)

def step3(n,blocks,matched,more=0):
    s=2. if matched else 1.
    rad=(lambda k,l,r:mu(k,l)*eval_genlaguerre(k,2*l+2,r/2)/2**(l+1.5)) if matched else None
    A,G=factor(n,n,rad,rad); worst=0; wrel=np.nan
    x,w=roots_genlaguerre(3*n-2+more,2); r=2*x; w=8*w; c,wc=np.polynomial.legendre.leggauss(2*n+2+more); T,Ph,W=sphere(4*(n-1)+more)
    for li,ls,lu in blocks:
        t0=time.time(); g=gaunt_ref(li,ls,lu); eg=np.abs(g-G[li,ls,lu]).max(); ix=np.argwhere(np.abs(g[li])>1e-14)
        ms,mm=ix[:,0]-ls,ix[:,1]-lu
        R=original_block(n,li,ls,lu,spher_const(li,0),ms,np.array([spher_const(ls,m) for m in ms]),mm,np.array([spher_const(lu,m) for m in mm]),
            g[li][ix[:,0],ix[:,1]],s,r,w,c,wc,T,Ph,W).sum(0)/(g**2).sum()
        nt=lambda l:np.array([mu(k,l)/(2**(l+1.5) if matched else 1) for k in range(n)])
        R*=nt(ls)[:,None]*nt(lu)
        if matched: R*=nt(li)[:,None,None]
        R,size=R      # size: the same integral with |integrand|, the natural unit for round-off
        a=A[li,ls,lu]; d=np.abs(a-R); e=(d/size).max(); worst=max(worst,e); zero=np.abs(a).max()<1e-12*size.max()
        big=np.abs(a)>1e-6*np.abs(a).max(); rel=np.nan if zero else (d[big]/np.abs(a[big])).max(); wrel=np.fmax(wrel,rel)
        print(f"     n={n} l=({li};{ls},{lu}): error/size {e:.1e}, {'block is exactly zero' if zero else f'relative error {rel:.1e}'}, Gaunt {eg:.1e}  [{time.time()-t0:.0f} s]",flush=True)
    print(f'3  n = {n}, {"matched" if matched else "manuscript"} basis, {len(blocks)} blocks: max error/size {worst:.1e}, max relative error of entries above 1e-6 of their block {wrel:.1e}',flush=True)

def step4():
    te=lambda k,l,r:mu(k,l)*eval_genlaguerre(k,2*l+2,r/2)/2**(l+1.5)
    n=12; A,G=factor(n,n,te,te); mx=max(np.abs(a).max() for a in A.values())
    # in this basis 1 is (0,0), xi_j is (0,1), |xi| is a combination of (0,0) and (1,0)
    sw=lambda i,k:max(np.abs(A[i,s,u][k]*G[i,s,u].max()+A[i,u,s][k].T*G[i,s,u].max()).max() for (q,s,u) in A if q==i)
    print(f'4a conservation, n = {n}, all pairs (C[i,s,u]+C[i,u,s])/max: mass {sw(0,0)/mx:.1e}, momentum {sw(1,0)/mx:.1e}, energy {sw(0,1)/mx:.1e}, not conserved (0,2): {sw(0,2)/mx:.1e}')
    asym=0; nul=[]; top=-np.inf
    for l in range(n):
        g0=G[l,0,l][0,0,0]; L=(A[l,0,l][:,0,:]+A[l,l,0][:,:,0])*g0; asym=max(asym,np.abs(L-L.T).max()/np.abs(L).max())
        ev=np.linalg.eigvalsh((L+L.T)/2); z=np.abs(ev)<1e-10*np.abs(ev).max(); nul.append(int(z.sum())); top=max(top,(ev[~z]/np.abs(ev).max()).max())
    print(f'4b linearized about J, n = {n}: asymmetry {asym:.1e}; zero eigenvalues per l {nul} (expected 2,1,0,0,...); largest other eigenvalue/|most negative| {top:.2f} (must be < 0)')
    # moving Juttner exp(-gamma(r - v xi_z)/T), an equilibrium with every l > 0 present; m = 0 coefficients only
    T,v=2.,.3; ga=1/np.sqrt(1-v*v); x,w=roots_genlaguerre(80,2); r=2*x; w=8*w; c,wc=np.polynomial.legendre.leggauss(60); R,CC=np.meshgrid(r,c,indexing='ij')
    print('4c C(J,J) for a Juttner moving with v = 0.3 (truncated series, so it must go to 0 with n):')
    for n in (4,6,8,10,12):
        J=np.exp(-ga*(R-v*R*CC)/T+R/2)
        g=[np.array([2*np.pi*np.einsum('a,b,ab->',w,wc,J*te(k,l,R)*R**l*np.sqrt((2*l+1)/4/np.pi)*eval_legendre(l,CC)) for k in range(n)]) for l in range(n)]
        Q=np.zeros((n,n)); ab=np.zeros((n,n))
        for (i,s,u),a in A.items():
            if max(i,s,u)<n:
                q=np.einsum('ksu,s,u->k',a[:n,:n,:n],g[s],g[u])*G[i,s,u][i,s,u]; Q[i]+=q; ab[i]+=np.abs(q)
        print(f'     n={n}: |C(J,J)|/(sum of |terms|) {np.abs(Q).max()/ab.max():.1e}')

if __name__=='__main__':
    step1(); step2(); step4()
    allb=lambda n:[(i,s,u) for i in range(n) for s in range(n) for u in range(n) if (i+s+u)%2==0 and abs(s-u)<=i<=s+u]
    step3(5,allb(5),False)
    b=allb(10); pick=b   # all blocks
    step3(10,pick,True); step3(6,allb(6),False)
