"""A run in space and time with the tensor-free operator (tensor_free.py), checked against a run with the tensor.
The wave of transport_vary_beta.py (beta = 0.9), but along x_1 and not along the polar axis: the same physics, with all m active. The density must be the same.
python transport_tensor_free.py [K L q]   (default: 12 12 at q = 1/2 and q = 0, against data/transport_vary_beta.npz)"""
import os,sys,time
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import numpy as np
from pathlib import Path
from multiprocessing.pool import ThreadPool
from tensor_free import TensorFree
from fast_q import te
from transport_vary_q import tt
NX=32; XG=2*np.pi*np.arange(NX)/NX; KAP=np.fft.rfftfreq(NX,1/NX); KAP[-1]=0
def run(K,L,q,beta=.9,D=18.,h=.02,pool=None):
    """states g[x, l, m+l, k]; harmonics 1-3 of the density over its mean, largest |m| content, change of the conserved quantities"""
    T=TensorFree(K,L); g=np.zeros((NX,L,2*L-1,K)); g[:,0,0,0]=(1+beta*np.cos(XG))*te(0,0,0.)/np.sqrt(4*np.pi); m0=g.mean(0); H=[]; big=0.
    def f(d,g):
        x=np.fft.irfft(1j*KAP[:,None,None,None]*np.fft.rfft(g,axis=0),n=NX,axis=0); o=np.zeros_like(g)
        for l in range(L-1):
            A=T.X[l][0]; o[:,l,:2*l+1]-=A@(x[:,l+1,:2*l+3]@T.R[l].T); o[:,l+1,:2*l+3]-=A.T@(x[:,l,:2*l+1]@T.R[l])
        return o+tt(d,q)**(-2*q)*np.array(pool.map(T,list(g),chunksize=2))
    def rec(): H.append((np.fft.rfft(g[:,0,0,0])*2/NX/m0[0,0,0]).real[1:4])
    rec()
    for j in range(int(round(D/h))):
        d=j*h; a=f(d,g); b=f(d+h/2,g+h/2*a); c=f(d+h/2,g+h/2*b); e=f(d+h,g+h*c); g=g+h/6*(a+2*b+2*c+e); rec()
        if j%50==0: big=max(big,max(np.abs(g[:,l,[0,2*l]]).max() for l in range(2,L))/np.abs(g).max())
    m=g.mean(0); cons=max(np.abs((m-m0)[0,0,:2]).max(),np.abs((m-m0)[1,:3,0]).max())/m0[0,0,0]
    return np.array(H),big,cons
if __name__=='__main__':
    here=Path(__file__).resolve().parent; old=np.load(here/'data/transport_vary_beta.npz'); P=ThreadPool(4); d=old['d']
    cases=[(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))] if len(sys.argv)>3 else [(12,12,.5),(12,12,0.)]
    for K,L,q in cases:
        t=time.time(); H,big,cons=run(K,L,q,pool=P); ref=old[f'{q}_0.9_harmonics']; e=np.abs(H-ref).max(0)/.9
        print(f'K={K} L={L} q={q}: {time.time()-t:.0f} s; against the 12 x 12 tensor run, over beta: first harmonic {e[0]:.1e}, second {e[1]:.1e}, third {e[2]:.1e}; largest coefficient with |m| = l > 1: {big:.1e}; conservation {cons:.0e}',flush=True)
        np.savez_compressed(here/f'data/transport_tensor_free_K{K}_L{L}_q{q}.npz',d=d,harmonics=H)
