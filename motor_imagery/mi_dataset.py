from pathlib import Path
import csv, hashlib, os, time
import mne
import numpy as np
import torch

root = Path(os.environ['HOME'])
raw = root/'raw'
mne.set_log_level('ERROR')
stats = torch.load('backbone/best_encoder.pt',map_location='cpu',weights_only=True)['domains']['motor']
names = stats['channels']
assert len(set(names)) == 64
montage = mne.channels.make_standard_montage('standard_1020')
info = mne.create_info(names,100,'eeg')
info.set_montage(montage,match_case=False)
coords = np.array([c['loc'][:3] for c in info['chs']],dtype='float32')
assert np.isfinite(coords).all()
groups = {r['subject']:r['split'] for r in csv.DictReader(open('split/motor_split.csv'))}
assert len(groups)==109
hashes = {Path(p).name:h for h,p in map(str.split,open(raw/'checksums'))}
X,Y,S,G,R = [],[],[],[],[]
pending = [dict(record=f'{s}R{j:02}') for s in groups for j in (4,8,12)]
assert len(pending)==327
deadline=time.time()+1800
while pending:
    for row in pending.copy():
        rec=row['record']
        path=raw/(rec+'.edf')
        if not path.exists(): continue
        assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name],rec
        data=mne.io.read_raw_edf(path,preload=True)
        data.rename_channels(lambda s:s.strip('. ').upper())
        data.pick(names)
        assert data.ch_names==names and data.info['sfreq']in (128,160)
        data.resample(100)
        data.filter(8.,30.)
        events,_=mne.events_from_annotations(data,event_id={'T1':1,'T2':2})
        assert set(events[:,2])=={1,2},rec
        uv=data.get_data(units='uV')
        for start,_,label in events:
            w=uv[:,start+100:start+300]
            assert w.shape==(64,200) and np.isfinite(w).all(),(rec,start,w.shape)
            X.append(((w-stats['median_uV'])/stats['iqr_uV']).astype('float32'))
            Y.append(label-1)
            S.append(rec[:4])
            R.append(rec)
            role=groups[rec[:4]]
            G.append('train' if role.startswith('ssl_') else role)
        pending.remove(row)
        if len(pending)%25==0: print(len(pending),'remaining')
    if pending:
        if time.time()>deadline: raise TimeoutError([r['record'] for r in pending])
        time.sleep(3)
idx=np.argsort(R,kind='stable')
np.savez(root/'mi.npz',x=np.asarray(X)[idx],y=np.array(Y)[idx],s=np.array(S)[idx],g=np.array(G)[idx],r=np.array(R)[idx],coords=coords)
for role in ['train','val','test']:
    mask=np.array(G)==role
    print(role,len(set(np.array(S)[mask])),np.bincount(np.array(Y)[mask]))

