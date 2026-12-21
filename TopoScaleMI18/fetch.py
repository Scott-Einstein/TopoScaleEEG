"""Restore the same raw data from PhysioNet using the bundled SHA-256 manifests."""
from pathlib import Path
import subprocess,hashlib
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
for domain,n,source in [('motor',327,'eegmmidb/1.0.0/'),('sleep',153,'sleep-edfx/1.0.0/sleep-cassette/')]:
    items=Path('data',domain+'.sha256').read_text().splitlines()
    assert len(items)==n
    for line in items:
        checksum,path=line.split()
        dest=Path(path)
        rel=dest.relative_to('data',domain)
        if '..' in rel.parts or dest.suffix!='.edf':raise ValueError(path)
        if dest.exists() and sha(dest)==checksum:continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.part')
        subprocess.run(['curl','--fail','--location','--retry','5','--output',str(tmp),'https://physionet.org/files/'+source+str(rel)],check=True)
        if sha(tmp)!=checksum:raise ValueError(path)
        tmp.replace(dest)
    print(domain,n,'verified')
