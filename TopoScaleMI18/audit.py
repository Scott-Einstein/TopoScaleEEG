"""Verify all 18 independent EEGMMIDB test evaluations and generate 3x6 tables."""
import csv,json,sys
from pathlib import Path
import numpy as np
seed=int(sys.argv[1]) if len(sys.argv)>1 else 2026
base=Path('runs')/f'mi_{seed}'
modes=[6,8,11,13,15,17]
groups=['scratch','motor','mixed']
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
subjects={r['subject'] for r in read(Path('split/motor_split.csv')) if r['split']=='test'}
assert len(subjects)==17
results=read(base/'results.csv')
assert len(results)==18
data={(r['init'],int(r['mode'])):r for r in results}
reference=None
for group in groups:
 for m in modes:
  item=data[group,m]
  d=base/group/f'MI-{m:02d}'
  logs=[json.loads(l) for l in next(d.glob('*.jsonl')).read_text().splitlines()]
  best=max(logs,key=lambda v:(v['ba'],-v['val_loss']))
  assert best['epoch']==int(item['epoch']) and best['ba']==float(item['val_ba'])
  assert best['ea'] and best['scratch']==(group=='scratch')
  rows=read(d/'test/predictions.csv')
  assert len(rows)==765 and {r['subject'] for r in rows}==subjects
  ids=[(r['record'],r['trial_index'],r['label']) for r in rows]
  if reference is None:reference=ids
  assert reference==ids and len(set(ids))==765
  cm=np.zeros((2,2),int)
  for r in rows:cm[int(r['label']),int(r['prediction'])]+=1
  assert np.all(cm.sum(1)==[381,384])
  assert abs(float(item['test_ba'])-np.mean(cm.diagonal()/cm.sum(1)))<1e-10
for metric in ['val_ba','test_ba','test_acc','macro_f1']:
 with (base/(metric+'.csv')).open('w') as f:
  w=csv.writer(f)
  w.writerow(['init']+[f'MI-{m:02d}' for m in modes])
  for group in groups:w.writerow([group]+[data[group,m][metric] for m in modes])
print('PASS: 18 models, identical held-out trials, validation selection and test BA verified.')
