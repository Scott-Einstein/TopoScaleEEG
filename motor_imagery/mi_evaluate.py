import torch
import numpy as np

def metrics(y,p,s):
    cm=np.bincount(2*y+p,minlength=4).reshape(2,2)
    correct=y==p
    subjects={str(i):float(correct[s==i].mean()) for i in np.unique(s)}
    return dict(acc=float(correct.mean()),ba=float((cm.diagonal()/cm.sum(1)).mean()),
        f1=float((2*cm.diagonal()/(cm.sum(1)+cm.sum(0))).mean()),
        subject_acc=float(np.mean(list(subjects.values()))),cm=cm.tolist())

@torch.no_grad()
def predict(net,x,batch):
    net.eval()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([net(a).float() for a in x.split(batch)])

