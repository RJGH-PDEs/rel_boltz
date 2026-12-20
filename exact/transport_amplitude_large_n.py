"""The amplitude plot of the wave with collisions for several n, against free streaming, now with larger n (beta = 0.1, q = 1/2, to t = 200).
Data: python transport_amplitude_large_n.py run     Figure: python transport_amplitude_large_n.py"""
import sys,time,numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent; F=HERE/'data/transport_amplitude_large_n.npz'; SIZES=[(3,3),(4,4),(5,5),(6,6),(8,8),(10,10),(12,12),(14,14),(12,16),(16,12)]
def data():
    from transport_large_n import Run,factor,te
    out={}
    for K,L in SIZES:
        t0=time.time(); t,c=Run(K,L,1.,factor(K,L,te,te)).amplitude(200.); out[f'K{K}_L{L}']=c; print(f'{K} x {L}: {time.time()-t0:.0f} s',flush=True)
    np.savez_compressed(F,t=t,beta=.1,exact=np.sinc(2*(np.sqrt(t)-1)/np.pi),**out)
if __name__=='__main__':
    if 'run' in sys.argv: data()
    z=np.load(F); t=z['t']; ref=z['K14_L14']
    for k in z.files:
        if k[0]=='K':
            e=np.abs(z[k]-ref); print(f'{k}: largest difference from 14 x 14: to t=50 {e[t<=50].max():.1e}, to t=100 {e[t<=100].max():.1e}, to t=200 {e.max():.1e}; within 0.01 until t = {t[np.argmax(e>.01)] if (e>.01).any() else np.inf:.0f}')
    print('size of the signal: max |c/beta| after t=50 %.3f, after t=100 %.3f'%(np.abs(ref[t>=50]).max(),np.abs(ref[t>=100]).max()))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    INK,SOFT='#191919','#666666'; plt.rcParams.update({'font.size':10.5,'text.color':INK,'axes.labelcolor':INK,'xtick.color':SOFT,'ytick.color':SOFT,'axes.edgecolor':'#bbbbbb'})
    w=t<=100; f,a=plt.subplots(1,2,figsize=(13,5),sharey=True)
    for x,title,S in ((a[0],'Before: n = 3, 4, 5',[('K3_L3','n = 3','#257de0',2),('K4_L4','n = 4','#f47230',2),('K5_L5','n = 5','#00b894',2)]),
                      (a[1],'Now: n = 8, 10, 12',[('K8_L8','n = 8','#257de0',2),('K10_L10','n = 10','#f47230',3.6),('K12_L12','n = 12','#191919',1.1)])):
        x.plot(t[w],np.abs(z['exact'][w]),'--',color='#8a8a8a',lw=1.4,label='free streaming, exact'); x.grid(color='#eeeeee',lw=.8); x.set_axisbelow(True)
        for k,l,c,lw in S: x.plot(t[w],np.abs(z[k][w]),color=c,lw=lw,label=l+', with collisions')
        x.set_title(title,loc='left',fontsize=12); x.set_xlabel('t'); x.set_xlim(1,100); x.set_ylim(0,.42); x.spines[['top','right']].set_visible(False); x.legend(frameon=False,loc='upper right')
    a[0].set_ylabel(r'amplitude of the density wave, $|c(t)|/\beta$'); f.tight_layout(); f.savefig(HERE/'figures/transport_amplitude_large_n.png',dpi=150)
