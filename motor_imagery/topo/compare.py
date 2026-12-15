from ssl_compare import *
from mi_model import MIClassifier
from mi_evaluate import predict,metrics
from scipy.stats import rankdata
import time
import torch.nn.functional as F

x,y,s,g=(d[k] for k in ('x','y','s','g'))
tr,va,te=[g==k for k in ('train','val','test')]
assert [len(set(s[m])) for m in (tr,va,te)]==[76,16,17] and len(set(s))==109
xt,xv,yt,yv=[torch.tensor(a,device='cuda') for a in (x[tr],x[va],y[tr],y[va])]
def metric(mask,score):
    a=y[mask]
    p=score.detach().cpu().numpy()
    n=a.sum()
    return dict(**metrics(a,(p>0).astype(int),s[mask]),auc=float((rankdata(p)[a==1].sum()-n*(n+1)/2)/(n*(len(a)-n))),right=float((p>0).mean()))
def features(model,a):
    with torch.no_grad():
        return torch.cat([model.features(z) for z in a.split(64)]).double()
def fit(mode,seed,ck):
    tag=f'{mode}-{seed}'
    torch.manual_seed(seed)
    model=MIClassifier(6,ck,xyz).cuda()
    # Frozen probe uses the native pretraining coordinate convention.
    model.coords=None if mode=='original' else coord(mode,seed)
    model.eval()
    z=features(model,xt)
    mu=z.mean(0)
    sd=z.std(0).clamp_min(1e-6)
    z=(z-mu)/sd
    w=torch.linalg.solve(z.T@z+100*torch.eye(384,device='cuda',dtype=z.dtype),z.T@(2*yt-1).double())
    probe=metric(va,((features(model,xv)-mu)/sd)@w)
    torch.save((mu,sd,w),out/(tag+'.ridge'))
    model.coords=xyz
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=1e-5),dict(params=model.head.parameters(),lr=1e-3)],weight_decay=.01)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    best=(-1.,-float('inf'))
    with open(out/(tag+'.ft.jsonl'),'w') as log:
        for epoch in range(1,13):
            model.train()
            for ids in torch.randperm(len(yt),generator=gen,device='cuda').split(64):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=F.cross_entropy(model(xt[ids]),yt[ids])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            logits=predict(model,xv,64)
            row=dict(epoch=epoch,loss=F.cross_entropy(logits,yv).item(),**metric(va,logits[:,1]-logits[:,0]))
            print(json.dumps(row),file=log,flush=True)
            key=(row['ba'],-row['loss'])
            if key>best:
                best=key
                chosen=row
                torch.save(model.state_dict(),out/(tag+'.ft.pt'))
            if epoch>=6 and epoch-chosen['epoch']>=4:break
    print(tag,'val',probe['ba'],chosen['ba'],chosen['right'])
    return dict(tag=tag,probe_val=probe,ft_val=chosen)
rows=[]
for seed in seeds:
    for mode in ['original']+modes:
        tag=f'{mode}-{seed}'
        if mode!='original':
            for attempt in range(300):
                if tag+' ' in (out/'ssl.log').read_text():break
                time.sleep(3)
            else:raise TimeoutError(tag)
        ck=base if mode=='original' else load(out/(tag+'.pt'))
        path=out/(tag+'.val.json')
        if not path.exists():path.write_text(json.dumps(fit(mode,seed,ck)))
        rows.append(json.loads(path.read_text()))
test=torch.tensor(x[te],device='cuda')
predictions=dict(subject=s[te],label=y[te])
for row in rows:
    tag=row['tag']
    ck=base if tag.startswith('original') else load(out/(tag+'.pt'))
    model=MIClassifier(6,ck,ck['coords']).cuda().eval()
    mu,sd,w=[q.cuda() for q in load(out/(tag+'.ridge'))]
    prob=((features(model,test)-mu)/sd)@w
    row['probe']=metric(te,prob)
    model.coords=xyz
    model.load_state_dict(load(out/(tag+'.ft.pt')))
    logits=predict(model,test,64)
    score=logits[:,1]-logits[:,0]
    row['ft']=metric(te,score)
    predictions[tag+'_ft']=score.cpu().numpy()
    predictions[tag+'_probe']=prob.cpu().numpy()
    print(tag,row['probe']['ba'],row['ft']['ba'],row['ft']['right'])
np.savez(out/'test.npz',**predictions)
(out/'down.json').write_text(json.dumps(rows,indent=2))

