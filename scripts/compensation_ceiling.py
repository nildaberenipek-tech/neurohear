"""Best case for spread compensation: gains fitted per clip on clean training speech.

    python -m scripts.compensation_ceiling
"""
from multiprocessing import get_context
from itertools import islice
import numpy as np
def start():
    global L,torch
    import torch; torch.set_num_threads(1)
    from neurohear.asr import Listener; L=Listener()
def job(c):
    x,text=c
    from neurohear.enhance import NerveLoss,Enhancer,N_FFT,HOP
    from neurohear.vocoder import CIVocoder
    x=x/np.sqrt(np.mean(x**2)); w=torch.hann_window(N_FFT).sqrt()
    S=torch.stft(torch.tensor(x,dtype=torch.float32)[None],N_FFT,HOP,window=w,return_complex=True)
    voc=CIVocoder(16,4.0); out=[L.errors(voc(x),text)]
    nl=NerveLoss(16,spread_db_per_mm=4.0); sharp=NerveLoss(16,spread_db_per_mm=None)
    W=torch.tensor(voc.spread**2,dtype=torch.float32); P=S.abs()**2
    e=sharp.to_nerve@P
    share=sharp.to_nerve/(sharp.to_nerve.sum(0,keepdim=True)+1e-3)
    target=(e*W.sum(1)[:,None]+1e-6)**.15
    # a) optimised gains
    g=torch.zeros(1,16,S.shape[-1],requires_grad=True); o=torch.optim.Adam([g],lr=.15)
    for _ in range(150):
        G=(share.T@(torch.exp(g.clamp(-5,1.5))))
        l=((nl.to_nerve@(P*G**2)+1e-6)**.15-target).square().mean(); o.zero_grad(); l.backward(); o.step()
    def play(G):
        y=torch.istft(S*G,N_FFT,HOP,window=w,length=len(x))[0].numpy(); return L.errors(voc(y),text)
    out.append(play((share.T@torch.exp(g.detach().clamp(-5,1.5)))))
    # b,c) lateral inhibition: subtract a share of what neighbours leak in
    leak=(W-torch.eye(16))@e
    for k in (.5,1.0):
        G=torch.clamp((e-k*leak*0.5)/(e+1e-9),min=0.03)**.5
        out.append(play(share.T@G))
    # d) keep the n strongest of 16 electrodes in each frame (as ACE does)
    for n in (8,6):
        th=e.topk(n,dim=1).values[:,-1:]
        out.append(play(share.T@torch.where(e>=th,1.,.05)))
    return out
if __name__=='__main__':
    from neurohear.data import read_clips
    clips=list(islice(((x,t) for x,t,_ in read_clips('data/train.clean.100_0007.parquet') if 3<len(x)/16000<8),40,76))
    with get_context('spawn').Pool(4,start) as p: r=np.array(p.map(job,clips,chunksize=1))
    rng=np.random.default_rng(0); d=rng.integers(len(r),size=(3000,len(r)))
    for i,n in enumerate(['no compensation','optimised','inhibit .5','inhibit 1','best 8 of 16','best 6 of 16']):
        diff=(r[:,i,0]-r[:,0,0])[d].sum(1)/r[:,0,1][d].sum(1)
        print(f"{n:16s} WER {r[:,i,0].sum()/r[:,i,1].sum():.3f}  change [{np.percentile(diff,2.5):+.3f}, {np.percentile(diff,97.5):+.3f}]")
