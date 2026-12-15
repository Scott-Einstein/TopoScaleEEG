from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, hashlib, threading, http.client
d=Path(os.environ['HOME'])/'raw'
expected={Path(p).name:h for h,p in map(str.split,open(d/'checksums'))}
local=threading.local()
def get(f):
    path=d/f
    if path.exists() or (d/(f+'.part')).exists():return
    try:
        if not hasattr(local,'conn'):
            local.conn=http.client.HTTPSConnection('physionet-open.s3.amazonaws.com',timeout=45)
        c=local.conn
        c.request('GET','/eegmmidb/1.0.0/'+f[:4]+'/'+f)
        res=c.getresponse()
        data=res.read()
        assert res.status==200 and hashlib.sha256(data).hexdigest()==expected[f]
        tmp=d/(f+'.tmp')
        tmp.write_bytes(data)
        tmp.replace(path)
    except Exception as e:
        print(f,repr(e))
        if hasattr(local,'conn'):del local.conn
with ThreadPoolExecutor(6) as pool:
    list(pool.map(get,[f'S{i:03}R{j:02}.edf' for i in range(109,0,-1) for j in (4,8,12)]))
