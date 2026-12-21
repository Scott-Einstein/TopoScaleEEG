"""Check training and checkpoint recovery on artificial data. No held-out trials."""
import matrix as m
import tempfile
import torch
from types import SimpleNamespace as NS
from pathlib import Path
import numpy as np
device=torch.device('cuda:0')
x=torch.randn(4,64,400,device=device)
y=torch.tensor([0,1,1,0],device=device)
import sys
for group in sys.argv[1:] or ['motor','scratch','mixed']:
 src='motor' if group=='scratch' else group
 path=Path(f'runs/ssl_{src}/{src}/best_encoder.pt')
 c=m.load_pretrained(path)
 assert c['model_args']==m.arch
 if group=='scratch':del c['encoder']
 for mode in m.modes:
  with tempfile.TemporaryDirectory() as d:
   a=NS(seed=2026,device=device,batch_size=4,strategy='full',head_lr=.001,l2sp=0,scratch_lr=.0003,encoder_lr=.0003,weight_decay=.01,epochs=1,out_dir=Path(d),label_smoothing=0,mirror_weight=.1,ea=True,pretrained=path,patience=4)
   v=m.fit(mode,c,x,y,x,y,np.array(['u','u','v','v']),a,{'preprocess':{'window_samples':400}},control=group=='scratch')
   state=torch.load(next(Path(d).glob('*.pt')),weights_only=True,map_location='cpu')
   assert state['validation']==v
   model=m.restore_model(state).to(device)
   with torch.no_grad():assert torch.isfinite(model(x)).all()
   print('PASS',group,mode)
