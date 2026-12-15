import torch
from torch import nn
from model import Encoder

class MIClassifier(nn.Module):
    def __init__(self, mode, ckpt, coords):
        super().__init__()
        self.mode=mode
        self.encoder=Encoder(**ckpt['model_args'])
        if mode!=1:
            self.encoder.load_state_dict(ckpt['encoder'])
        if mode==2:
            self.encoder.requires_grad_(False)
        self.register_buffer('coords',coords if mode==6 else None)
        names=ckpt['domains']['motor']['channels']
        self.left=[names.index(n) for n in ['C3','FC3','CP3']]
        self.right=[names.index(n) for n in ['C4','FC4','CP4']]
        if mode==4:
            self.head=nn.Sequential(nn.Linear(8192,256),nn.GELU(),nn.Dropout(.5),nn.Linear(256,2))
        elif mode>=5:
            self.head=nn.Sequential(nn.LayerNorm(384),nn.Linear(384,128),nn.GELU(),nn.Dropout(.3),nn.Linear(128,2))
        else:
            self.head=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.3),nn.Linear(128,2))

    def features(self,x):
        z=self.encoder(x,coords=self.coords).mean(2)
        if self.mode==4:
            return z.flatten(1)
        if self.mode>=5:
            l,r=z[:,self.left].mean(1),z[:,self.right].mean(1)
            return torch.cat([l,r,l-r],1)
        return z.mean(1)

    def forward(self,x):
        return self.head(self.features(x))

