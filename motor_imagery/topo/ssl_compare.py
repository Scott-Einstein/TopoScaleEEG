import os, csv, json, copy, random, hashlib
from pathlib import Path
import torch, numpy as np
from torch import nn
from model import Encoder
from eeg_data import read_eeg

root=Path(os.environ['HOME'])
out=root/'topo_v1'
out.mkdir(exist_ok=True)
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
base=load('backbone/best_encoder.pt')
stats=base['domains']['motor']
names=stats['channels']
d=np.load(root/'mi.npz')
xyz=torch.tensor(d['coords'],device='cuda')
def encoder():
    e=Encoder(**base['model_args'])
    e.load_state_dict(base['encoder'])
    return e.cuda()
def coord(mode,seed):
    if mode=='off':return None
    if mode=='shuffle':return xyz[torch.randperm(64,generator=torch.Generator().manual_seed(seed))]
    return xyz
seeds=[2026,2027,2028]
modes=['off','on','shuffle']
def prepare():
    import mne
    info=mne.create_info(names,100,'eeg')
    info.set_montage(mne.channels.make_standard_montage('standard_1020'),match_case=False)
    assert np.allclose(xyz.cpu().numpy(),[c['loc'][:3] for c in info['chs']])
    assert xyz[names.index('C3'),0]<0<xyz[names.index('C4'),0]
    groups={r['subject']:r['split'] for r in csv.DictReader(open('split/motor_split.csv'))}
    hashes={Path(p).name:h for h,p in map(str.split,open(root/'raw/checksums'))}
    sets={'ssl_train':{},'ssl_val':{}}
    for subject,role in groups.items():
        if role not in sets:continue
        a=[]
        for run in (4,8,12):
            p=root/'raw'/f'{subject}R{run:02}.edf'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.name]
            ch,_,n,x=read_eeg(p)
            a.append(x[[ch.index(c) for c in names]].reshape(64,n,400).transpose(1,0,2))
        sets[role][subject]=torch.tensor((np.concatenate(a)-stats['median_uV'])/stats['iqr_uV'],device='cuda')
    assert [len(z) for z in sets.values()]==[68,8]
    print('windows',[(k,sum(map(len,z.values()))) for k,z in sets.items()])
    return sets.values()

def ssl():
    train,val=prepare()
    rng=random.Random(42)
    valid=torch.cat([a[rng.sample(range(len(a)),32)] for a in val.values()])
    def masks(n,gen):
        offsets=torch.arange(8)-torch.randint(5,(n,64,1),generator=gen)
        return ((offsets>=0)&(offsets<4)).cuda()
    vm=masks(len(valid),torch.Generator().manual_seed(42))
    taper=torch.hann_window(200,device='cuda')
    def measure(e,h,x,m,c):
        y=h(e(x,masked=m,coords=c))[m].reshape(-1,200)
        t=x.unfold(-1,50,50)[m].reshape(-1,200)
        def spec(z):return torch.log1p(torch.fft.rfft(z*taper).abs().square())
        w=(y-t).abs().mean()
        f=(spec(y)-spec(t)).abs().mean()
        return w+.1*f,w*stats['iqr_uV'],f
    @torch.no_grad()
    def evaluate(e,h,c):
        return torch.stack([torch.stack(measure(e,h,x,m,c)) for x,m in zip(valid.split(16),vm.split(16))]).mean(0).tolist()
    for seed in seeds:
        torch.manual_seed(seed)
        e=encoder().requires_grad_(False)
        h=nn.Linear(128,50).cuda()
        opt=torch.optim.AdamW(h.parameters(),lr=.002)
        def stream(k):
            rr=random.Random(k)
            gen=torch.Generator().manual_seed(k)
            while True:
                yield torch.stack([a[rr.randrange(len(a))] for a in rr.choices(list(train.values()),k=8)]),masks(8,gen)
        warm=stream(seed+100)
        for _ in range(300):
            loss=measure(e,h,*next(warm),None)[0]
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(seed,'original refit',evaluate(e,h,None))
        torch.save(h.state_dict(),out/f'head-{seed}.pt')
        for mode in modes:
            net=encoder()
            head=copy.deepcopy(h)
            c=coord(mode,seed)
            stream_train=stream(seed)
            opt=torch.optim.AdamW([dict(params=net.parameters(),lr=3e-5),dict(params=head.parameters(),lr=3e-4)])
            best=float('inf')
            tag=f'{mode}-{seed}'
            with open(out/(tag+'.jsonl'),'w') as log:
                for epoch in range(1,13):
                    losses=[]
                    for step in range(50):
                        loss=measure(net,head,*next(stream_train),c)[0]
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(list(net.parameters())+list(head.parameters()),1.,error_if_nonfinite=True)
                        opt.step()
                        losses.append(loss.detach())
                    scores=evaluate(net,head,c)
                    row=dict(epoch=epoch,train=torch.stack(losses).mean().item(),loss=scores[0],mae=scores[1],spec=scores[2])
                    print(json.dumps(row),file=log,flush=True)
                    if scores[0]<best:
                        best=scores[0]
                        torch.save(dict(encoder=net.state_dict(),head=head.state_dict(),model_args=base['model_args'],domains=base['domains'],coords=c,epoch=epoch,score=best,sample_rate=100,seed=seed,mode=mode),out/(tag+'.pt'))
            print(tag,best,'distance',net.blocks[0].distance_weight.detach().tolist())
if __name__=='__main__':ssl()

