import csv, json, os, time
from pathlib import Path
from mi_model import MIClassifier
from mi_evaluate import predict, metrics
import numpy as np
import torch
import torch.nn.functional as F

root=Path(os.environ['HOME'])
out=root/'results'
out.mkdir(exist_ok=True)
batch=64
ckpt=torch.load('backbone/best_encoder.pt',map_location='cpu',weights_only=True)
data=np.load(root/'mi.npz')
x,y,s,g,r=(data[k] for k in ['x','y','s','g','r'])
coords=torch.from_numpy(data['coords'])
tr,va,te=[g==k for k in ['train','val','test']]
assert [len(set(s[a])) for a in (tr,va,te)]==[76,16,17] and len(set(s))==109
assert len(set(r))==327 and x.shape==(len(y),64,200)
print('Trials',len(y),'encoder epoch',ckpt['epoch'],'device',torch.cuda.get_device_name())
xt,yt,xv,yv=[torch.from_numpy(a).cuda() for a in (x[tr],y[tr],x[va],y[va])]
def fit(i):
    torch.manual_seed(2026)
    model=MIClassifier(i,ckpt,coords).cuda()
    lr=3e-4 if i==1 else 1e-5
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=lr),
                           dict(params=model.head.parameters(),lr=1e-3)],weight_decay=.01)
    train,val,net=xt,xv,model
    if i==2:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            train,val=[torch.cat([model.features(z).float() for z in a.split(batch)]) for a in (xt,xv)]
        net=model.head
    best=(-1.,-float('inf'))
    gen=torch.Generator(device='cuda').manual_seed(2026)
    with open(out/f'MI-0{i}.jsonl','w') as log:
        for epoch in range(1,13):
            start=time.time()
            net.train()
            total=torch.zeros((),device='cuda')
            for ids in torch.randperm(len(yt),generator=gen,device='cuda').split(batch):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=F.cross_entropy(net(train[ids]),yt[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                total+=loss.detach()*len(ids)
            logits=predict(net,val,batch)
            vloss=F.cross_entropy(logits,yv).item()
            val_metrics=metrics(y[va],logits.argmax(1).cpu().numpy(),s[va])
            row=dict(mode=i,epoch=epoch,loss=total.item()/len(yt),val_loss=vloss,**val_metrics)
            print(json.dumps(row),file=log,flush=True)
            print(i,epoch,round(row['loss'],5),round(vloss,5),round(row['ba'],5),round(time.time()-start,2))
            key=(row['ba'],-vloss)
            if key>best:
                best=key
                chosen=row
                torch.save(dict(model=model.state_dict(),mode=i,model_args=ckpt['model_args'],
                    domains=ckpt['domains'],validation=row),out/f'MI-0{i}.pt')
            if epoch>=6 and epoch-chosen['epoch']>=4: break
    return chosen

rows=[]
for i in range(1,7):
    path=out/f'MI-0{i}.done.json'
    if not path.exists():
        row=fit(i)
        path.write_text(json.dumps(row))
    rows.append(json.loads(path.read_text()))
winner=max(rows,key=lambda a:(a['ba'],-a['val_loss']))['mode']
print('Validation winner',winner)
test=torch.from_numpy(x[te]).cuda()
for row in rows:
    i=row['mode']
    model=MIClassifier(i,ckpt,coords)
    model.load_state_dict(torch.load(out/f'MI-0{i}.pt',map_location='cpu',weights_only=True)['model'])
    logits=predict(model.cuda(),test,batch).cpu()
    pred=logits.argmax(1).numpy()
    row['test']=metrics(y[te],pred,s[te])
    print(i,row['test'])
    with open(out/f'MI-0{i}-test.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['record','label','prediction','p_right'])
        writer.writerows(zip(r[te],y[te],pred,logits.softmax(1)[:,1].numpy()))
(out/'summary.json').write_text(json.dumps(dict(winner=winner,results=rows),indent=2))

