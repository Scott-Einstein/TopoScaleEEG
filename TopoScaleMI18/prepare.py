import hashlib, shutil, subprocess
from pathlib import Path as P
old=P('/data/qia/TopoScaleEEG/experiments')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
motor=dict(x.split() for x in P('lib/mne/data/eegbci_checksums.txt').read_text().splitlines() if x.strip())
sleep={P(p).name:h for h,p in [x.split() for x in (old/'v2/raw/SHA256SUMS.txt').read_text().splitlines() if x.strip()] if P(p).name.startswith('SC') and p.endswith('-PSG.edf')}
assert len(sleep)==153,len(sleep)
def stage(d,src,items,url):
 with open('data/'+d+'.sha256','w') as f:
  for i,(rel,h) in enumerate(items.items(),1):
   dest=P('data')/d/rel
   dest.parent.mkdir(parents=True,exist_ok=True)
   if not dest.exists() or sha(dest)!=h:
    tmp=dest.with_suffix('.part')
    cache=src/dest.name
    if cache.exists() and sha(cache)==h:shutil.copyfile(cache,tmp)
    else:subprocess.run(['curl','-fsSL','--retry','4','-o',str(tmp),url+rel],check=True)
    if sha(tmp)!=h:raise RuntimeError(rel)
    tmp.replace(dest)
   print(h,str(dest),sep='  ',file=f)
   if i%25==0:print(d,i)
 print(d,len(items),'OK')
stage('motor',old/'mi/raw',{r:motor[r] for i in range(1,110) for j in (4,8,12) for r in [f'S{i:03}/S{i:03}R{j:02}.edf']},'https://physionet.org/files/eegmmidb/1.0.0/')
stage('sleep',old/'v2/raw',sleep,'https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/')
