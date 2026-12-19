"""The integrand of src/integrand_numba.py for one n = 5 entry, with 11, 13 and 15 radial points (Lebedev 17)."""
import sys,numpy as np,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from integrand_numba import operator_numba
from basis_numba import spher_const, mu_const
from pylebedev import PyLebedev
from scipy.special import roots_genlaguerre
from multiprocessing import Pool
S=[(4,2,0),(4,4,3),(4,4,3)]
x,w=PyLebedev().get_points_and_weights(17); w=w*4*np.pi
th=np.arccos(x[:,2]); ph=np.arctan2(x[:,1],x[:,0]); m=len(w)
I,J,K=[a.ravel() for a in np.meshgrid(*[np.arange(m)]*3,indexing='ij')]
def one(a):
    r1,w1,r2,w2=a
    q=np.column_stack([np.full(I.size,r1),th[I],ph[I],np.full(I.size,r2),th[J],ph[J],th[K],ph[K],w[I]*w[J]*w[K]*w1*w2])
    (k,l,mm),(k1,l1,m1),(k2,l2,m2)=S
    return operator_numba(k,l,mm,spher_const(l,mm),k1,l1,m1,mu_const(k1,l1),spher_const(l1,m1),k2,l2,m2,mu_const(k2,l2),spher_const(l2,m2),q)
if __name__=='__main__':
    with Pool(8) as p:
        for n in (11,13,15):
            t=time.time(); r,v=roots_genlaguerre(n,2); r=2*r; v=8*v
            print(n,sum(p.map(one,[(r[i],v[i],r[j],v[j]) for i in range(n) for j in range(n)])),f'{time.time()-t:.0f} s',flush=True)
