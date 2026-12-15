"""Independent signal check. Fixed feature set, no tuning on test."""
import os,json,csv
from pathlib import Path
import torch
import numpy as np
from mi_evaluate import metrics

root=Path(os.environ['HOME'])
out=root/'results'
d=np.load(root/'mi.npz')
x,y,s,g,r=[d[k] for k in 'xysgr']
names=torch.load('backbone/best_encoder.pt',map_location='cpu',weights_only=True)['domains']['motor']['channels']
pairs=[('FC3','F3 FC1 FC5 C3'),('C3','FC3 CP3 C1 C5'),('CP3','C3 P3 CP1 CP5'),('C1','C3 CZ FC1 CP1'),('C5','C3 T7 FC5 CP5')]
def power(ch,near):
    sig=x[:,names.index(ch)]-x[:,[names.index(c) for c in near.split()]].mean(1)
    psd=abs(np.fft.rfft(sig*np.hanning(200)))**2
    return np.stack([np.log(psd[:,2*a:2*b].sum(1)+1e-10) for a,b in [(8,13),(13,20),(20,30),(8,30)]],1)
mirror=str.maketrans('1357','2468')
z=np.concatenate([power(a,b)-power(a.translate(mirror),b.translate(mirror)) for a,b in pairs],1)
tr=g=='train'
mu=z[tr].mean(0)
sd=z[tr].std(0)
z=(z-mu)/sd
w=np.linalg.solve(z[tr].T@z[tr]+100*np.eye(z.shape[1]),z[tr].T@(2*y[tr]-1))
pred=(z@w>0).astype(int)
np.savez(out/'power.npz',mu=mu,sd=sd,w=w)
res={}
for key in ('val','test'):
    m=g==key
    res[key]=metrics(y[m],pred[m],s[m])
    print(key,res[key])
with open(out/'power-test.csv','w') as f:
    writer=csv.writer(f)
    writer.writerow(['record','label','prediction'])
    writer.writerows(zip(r[m],y[m],pred[m]))
(out/'power.json').write_text(json.dumps(res,indent=2))

