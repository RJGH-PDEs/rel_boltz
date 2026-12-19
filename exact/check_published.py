"""Compare with formulas published by others, linearized about a Juttner, l = 0, 1, 2:
Wagner, Ambrus, Molnar, arXiv 2309.09335, eqs (83) loss and (85) gain, for trial p^r Y_l and test p^n Y_l.
One constant per l is fitted (their normalization of the irreducible tensors).
Then the nonlinear equations printed by Lu, Shi, arXiv 2509.23978: (3.1), l = 0, and (3.10), k = 0, m = 0. One constant in all (the time unit)."""
import numpy as np
from scipy.special import gamma as g
from exact_tensor import factor,mu
from scipy.special import eval_genlaguerre
b=.5        # their Juttner exp(-beta p), here exp(-r/2)
L={0:lambda r,n:b**(2-r-n)/4*(2*g(r+n+3)+g(r+3)*g(n+3)),
   1:lambda r,n:b**(-r-n)/36*(-6*g(r+n+5)+g(r+4)*g(n+4)),
   2:lambda r,n:b**(-2-r-n)/15*g(r+n+7)}
G={0:lambda r,n:b**(2-r-n)/((n+1)*(r+1))*(g(4+n+r)-g(3+r)*g(3+n)),
   1:lambda r,n:-b**(-r-n)/(3*(1+r)*(2+r)*(1+n)*(2+n))*((r+n+r*n-3)*g(6+n+r)+(3*r+3*n+r*n+11)*g(4+r)*g(4+n)),
   2:lambda r,n:2*b**(-2-r-n)/(15*(1+n)*(2+n)*(3+n)*(1+r)*(2+r)*(3+r))*((64-6*(r+n)+2*(r*r+n*n)-3*r*n+3*(n*n*r+r*r*n)+r*r*n*n)*g(8+r+n)-(22+4*(r+n)+r*n)*g(6+r)*g(6+n))}
K=8; mono=lambda k,l,r:r**k; A,_=factor(K,3,mono,mono)
for l in range(3):
    ours=(A[l,l,0][:,:,0]+A[l,0,l][:,0,:]).T                          # [r,n]
    ref=np.array([[G[l](float(r),float(n))-L[l](float(r),float(n)) for n in range(K)] for r in range(K)])
    size=np.array([[abs(L[l](float(r),float(n))) for n in range(K)] for r in range(K)])
    c=(ours[3,4]/ref[3,4]); print(f'l={l}: {K*K} entries, one constant {c:.6g}; max |difference|/loss term {(np.abs(ours/c-ref)/size).max():.1e}')

# Lu, Shi
n=11; te=lambda k,l,r:mu(k,l)*eval_genlaguerre(k,2*l+2,r/2)/2**(l+1.5)
A,G=factor(n,1,te,te); B,H=factor(5,5,te,te)
# their coefficient f_i = mu_i * ours; units: c0*tau*df/dt, fixed once from the decay rate of f2 (l=0), -1/3
m0=np.array([mu(k,0) for k in range(n)]); C=A[0,0,0]*G[0,0,0][0,0,0]*m0[:,None,None]/(m0[:,None]*m0)
S=C+C.transpose(0,2,1); u=-(1/3)/S[2,2,0]; C*=u
ref=np.zeros((n,n,n))
for i in range(2,n):
    for j in range(1,i): ref[i,j,i-j]+=1/(i+1)
    ref[i,0,i]-=(i-1)/(i+1)
sy=lambda T:(T+T.transpose(0,2,1))/2
print('eq (3.1), l = 0, all %d coefficients n <= 10: max difference %.1e (largest %.2f)'%(n**3,np.abs(sy(C)-sy(ref)).max(),np.abs(sy(ref)).max()))
def c(i,s,v):
    f=lambda a,b:B[i,a,b][0,0,0]*H[i,a,b][i,a,b]*mu(0,i)/(mu(0,a)*mu(0,b)) if (i,a,b) in B else 0.
    return u*(f(s,v)+(f(v,s) if s!=v else 0))
r5=np.sqrt(5)
for name,i,s,v,val in [('f2: f0 f2',2,0,2,-5/9),('f2: f2^2',2,2,2,-4*r5/9),('f3: f0 f3',3,0,3,-11/16),('f3: f2 f3',3,2,3,-3*r5/5),('f4: f0 f4',4,0,4,-19/25),('f4: f2^2',4,2,2,3/175),('f4: f3^2',4,3,3,-9/25),('f4: f2 f4',4,2,4,-16*r5/35)]:
    x=c(i,s,v); print(f'eq (3.10) {name:10s} ours {x:+.10f}  printed {val:+.10f}  ratio {x/val:.6f}')
