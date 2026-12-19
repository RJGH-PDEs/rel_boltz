"""Compare with the saved tensors in src/results (saved = 2 C)."""
import pickle,numpy as np,time
from pathlib import Path
from exact_tensor import *
B=str(Path(__file__).resolve().parents[1]/"src/results")+"/"
for n,f in [(3,'tensor_n3_lag7_leb9_sparse_fast.pkl'),(4,'tensor_n4_lag11_leb13_sparse_fast.pkl'),(5,'tensor_n5_lag11_leb17_sparse_fast.pkl')]:
    t=time.time(); A,G=factor(n,n); t=time.time()-t
    A2,_=factor(n,n,nr=2*n+6,nc=3*n+8)
    self=max(np.abs(A[k]-A2[k]).max() for k in A)/max(np.abs(A[k]).max() for k in A)
    d=pickle.load(open(B+f,'rb')); res=d['results']
    old=np.array([v for _,v in res]); new=np.zeros(len(old)); sel=[s for s,_ in res]
    for j,((k,l,m),(k1,l1,m1),(k2,l2,m2)) in enumerate(sel):
        if (l,l1,l2) in A: new[j]=2*A[l,l1,l2][k,k1,k2]*G[l,l1,l2][m+l,m1+l1,m2+l2]
    e=np.abs(new-old); big=np.abs(new)>1e-6*np.abs(new).max()
    print(f'n={n}: ours {t:.2f} s, {sum(a.size for a in A.values())} numbers; stored {len(old)} entries; self-check {self:.1e}; max|old| {np.abs(old).max():.3e}; max diff/max {e.max()/np.abs(old).max():.1e}; worst relative (large entries) {(e[big]/np.abs(new[big])).max():.1e}')
    o=np.argsort(-e/np.maximum(np.abs(new),1e-6*np.abs(new).max()))[:6]
    for j in o: print('   ',sel[j],old[j],new[j])
