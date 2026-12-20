# radial case (L = 1) with 60 digits: gain = 2 pi int_0^1 (2i F u' + u'^2)(a rho) da, power series only
import numpy as np, mpmath as mp
from exact_tensor import factor
from fast_q import te
mp.mp.dps=60
def coef(k): # te(k,0,r) = sum_j c_j r^j
    mu=mp.sqrt(mp.factorial(k)/mp.factorial(k+2))/mp.mpf(2)**mp.mpf('1.5'); return [mu*(-1)**j*mp.binomial(k+2,k-j)/mp.factorial(j)/mp.mpf(2)**j for j in range(k+1)]
mom=lambda p: mp.factorial(p)*mp.mpf(2)**(p+1)                       # int r^p e^{-r/2}
kap=lambda j: (-1j)**j*mp.mpf(2)**j/mp.factorial(j+1)                # e^{-iz} j_0(z)
rng=np.random.default_rng(0)
for K in (5,10,20,30,40):
    A=factor(K,1,te,te)[0][0,0,0]; g=rng.normal(size=K); Y=1/mp.sqrt(4*mp.pi); G=float(1/np.sqrt(4*np.pi)); ref=np.einsum('kab,a,b->k',A,g,g)*G
    c=[coef(k) for k in range(K)]; f=[mp.fsum(mp.mpf(float(g[k]))*c[k][j] for k in range(j,K)) for j in range(K)]
    M=lambda p: mp.fsum(f[j]*mom(p+j) for j in range(K)); m=[M(p) for p in range(1,K+3)]     # m[p-1] = int f r^p
    F=[4*mp.pi*kap(j)*m[j+1]*Y for j in range(K)]; du=[4*mp.pi*kap(j+1)*m[j+1]*(j+1)*Y for j in range(K)]
    W=[mp.fsum(2j*F[i]*du[p-i]+du[i]*du[p-i] for i in range(p+1)) for p in range(K)]
    gm=[2*mp.pi/(p+1)*W[p]/(Y*4*mp.pi*kap(p))/(4*mp.pi)*4*mp.pi for p in range(K)]          # int gain r^p r^2 dr, coefficient of Y_00
    rho=4*mp.pi*Y*m[1]; out=[mp.re(mp.fsum(c[k][j]*(gm[j]-2*mp.pi*rho*m[j+1]) for j in range(k+1))) for k in range(K)]
    o=np.array([float(x) for x in out]); print(f'K={K}, L=1, 60 digits: largest difference from the tensor {np.abs(o-ref).max()/np.abs(ref).max():.1e}',flush=True)
