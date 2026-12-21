"""Run one encoder row, then test each validation-selected model once."""
import sys, json, csv, fcntl
from pathlib import Path as P
import numpy as np
import torch
sys.path.insert(0,str(P('motor_imagery').resolve()))
from mi_train import parse_args,fit,load_trials,align_records,load_pretrained,restore_model,evaluate_test
from mi_dataset import cache_for_mode,resolve_preprocessing
modes=[6,8,11,13,15,17]
arch=dict(dim=128, depth=4, heads=4, single=False, spectral=True, symmetry=True, adapter_dim=32)
def summary(root):
 with (root/'matrix.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  with (root/'results.tmp').open('w') as f:
   w=csv.writer(f)
   w.writerow(['init','mode','seed','epoch','strategy','val_ba','test_ba','test_acc','macro_f1','left_recall','right_recall','subject_acc'])
   for p in sorted(root.glob('*/MI-*/result.json')):
    row=json.loads(p.read_text())
    v,t=row['validation'],row['test']
    w.writerow([p.parent.parent.name,v['mode'],row['seed'],v['epoch'],v['strategy'],v['ba']]+[t[k] for k in ['ba','acc','f1','left_recall','right_recall','subject_acc']])
  (root/'results.tmp').replace(root/'results.csv')
def main():
 init=sys.argv.pop(1)
 assert init in ['scratch','motor','mixed']
 a=parse_args()
 root=P('runs')/f'mi_{a.seed}'
 base=root/init
 base.mkdir(parents=True,exist_ok=True)
 scratch=init=='scratch'
 stats=torch.load('runs/ssl_motor/data/motor/prepared.pt',map_location='cpu',weights_only=True)['stats']
 if scratch:
  ck=dict(model_args=arch,domains={'motor':stats})
 else:
  a.pretrained=P(f'runs/ssl_{init}/{init}/best_encoder.pt')
  ck=load_pretrained(a.pretrained)
  assert ck['dataset']==init and ck['model_args']==arch
  for k in ['channels','median_uV','iqr_uV','window_samples','band_hz','car','demean']:
   assert stats[k]==ck['domains']['motor'][k],k
 with P('data/cache.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  x,y,s,g,r,meta=load_trials(P('data/motor'),None,stats,'auto')
 for group,n,count in [('train',76,3420),('val',16,732),('test',17,765)]:
  assert len(set(s[g==group]))==n and sum(g==group)==count
 assert len(set(s))==109 and a.ea
 x=align_records(x,r)
 tr,va=g=='train',g=='val'
 tensors=[torch.from_numpy(v).to(a.device) for v in (x[tr],y[tr],x[va],y[va])]
 selected={}
 for mode in modes:
  a.out_dir=base/f'MI-{mode:02d}'
  a.out_dir.mkdir(exist_ok=True)
  v=a.out_dir/'validation.json'
  if not v.exists():
   best=fit(mode,ck,*tensors,s[va],a,meta,control=scratch)
   assert best['scratch']==scratch
   v.write_text(json.dumps(best,indent=2))
  selected[mode]=json.loads(v.read_text())
 del tensors
 for mode,v in selected.items():
  folder=base/f'MI-{mode:02d}'
  out=folder/'result.json'
  if out.exists():continue
  path=folder/(folder.name+('-scratch' if scratch else '')+'.pt')
  saved=torch.load(path,weights_only=True,map_location='cpu')
  assert saved['validation']==v and saved['mode']==mode
  model=restore_model(saved).to(a.device)
  test=evaluate_test(model,(x,y,s,g,r,meta),a.device,a.batch_size,folder/'test')
  assert np.sum(test['cm'])==765
  temp=out.with_suffix('.tmp')
  temp.write_text(json.dumps(dict(init=init,seed=a.seed,validation=v,test=test,preprocessing=meta,ea=True,checkpoint=saved['pretrained']),indent=2))
  temp.replace(out)
  summary(root)
 summary(root)
 (base/'finished').touch()
if __name__=='__main__':main()
