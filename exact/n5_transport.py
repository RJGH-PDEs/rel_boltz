"""The n = 5 collisional curve of the manuscript's transport amplitude figure, with the saved and the exact tensor.
Uses the manuscript's own scripts/run_transport.py and data/ (read only) and rel_transport. Takes about 4 minutes."""
import sys,numpy as np,time
from pathlib import Path
sys.dont_write_bytecode=True   # the manuscript repo is only read
R=str(Path(__file__).resolve().parents[1])+'/'; P=str(Path.home()/'Documents/Research/Latex/relativistic_boltzmann_manuscript')+'/'
sys.path.insert(0,P+'scripts'); sys.path.append(R+'exact')
import operators as op, run_transport as rt
from sources import ind
from exact_tensor import factor
n=5;beta=.1
def entries_exact():
    A,G=factor(n,n); I=[]
    mx=max(np.abs(a).max() for a in A.values())
    for (i,s,u),a in A.items():
        g=G[i,s,u]
        for mi,ms,mu in np.argwhere(np.abs(g)>1e-13):
            for ki,ks,ku in np.argwhere(np.abs(a)>1e-14*mx):
                I.append((ind(ki,i,mi-i,n),ind(ks,s,ms-s,n),ind(ku,u,mu-u,n),a[ki,ks,ku]*g[mi,ms,mu]))
    a=np.array(I); return a[:,0].astype(int),a[:,1].astype(int),a[:,2].astype(int),a[:,3]
def run(ent):
    sy=rt.System(n,False); sy.entries=ent
    i0=ind(0,0,0,n); g=np.zeros((rt.N_X,n**3)); g[:,i0]=(1+beta*np.cos(rt.X))/(op.SQRT4PI*sy.M[i0,i0])
    def amp(g):
        r=sy.density(g); return 2*np.mean(r*np.cos(rt.X))/np.mean(r)
    t,c=rt.evolve(sy,g,.05,50.,amp); return t,np.array(c)
t0=time.time(); so=op.collision_entries(n); ex=entries_exact(); print('nnz',len(so[0]),len(ex[0]),flush=True)
t,cs=run(so); print(time.time()-t0,flush=True); t,ce=run(ex); print(time.time()-t0)
st=np.load(P+'data/transport_amplitude.npz')['collisional_n5'][:len(t)]
print('saved tensor rerun vs stored data, |dc|/beta %.1e'%(np.abs(cs-st).max()/beta))
print('exact vs stored data,            |dc|/beta %.1e at t=%.1f'%(np.abs(ce-st).max()/beta,t[np.abs(ce-st).argmax()]))
j=ce.argmin(); print('first min c/beta',cs.min()/beta,ce.min()/beta,'t',t[j])
