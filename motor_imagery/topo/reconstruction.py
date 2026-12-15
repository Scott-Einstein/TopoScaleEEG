from ssl_compare import *
from scipy.stats import bootstrap

@torch.no_grad()
def run():
    groups={r['subject']:r['split'] for r in csv.DictReader(open('split/motor_split.csv'))}
    rng=random.Random(1215)
    def windows(role,k):
        a=[]
        for sub in sorted(groups):
            if groups[sub]!=role:continue
            rows=[]
            for j in (4,8,12):
                ch,_,n,x=read_eeg(root/'raw'/f'{sub}R{j:02}.edf')
                rows.append(x[[ch.index(c) for c in names]].reshape(64,n,400).transpose(1,0,2))
            z=np.concatenate(rows)
            a.append(z[rng.sample(range(len(z)),k)])
        x=torch.tensor((np.concatenate(a)-stats['median_uV'])/stats['iqr_uV'],device='cuda')
        offsets=torch.arange(8)-torch.randint(5,(len(x),64,1),generator=torch.Generator().manual_seed(1215+k))
        return x,((offsets>=0)&(offsets<4)).cuda()
    tr=windows('ssl_train',12)
    val=windows('val',32)
    def batches(e,c,pair):
        for x,m in zip(pair[0].split(16),pair[1].split(16)):
            f=e(x,masked=m,coords=c)[m]
            t=x.unfold(-1,50,50)[m]
            yield torch.cat([f,torch.ones_like(f[:,:1])],1),t
    res={}
    for tag in ['original']+[f'{mode}-{seed}' for seed in seeds for mode in modes]:
        ck=base if tag=='original' else load(out/(tag+'.pt'))
        e=encoder().eval()
        e.load_state_dict(ck['encoder'])
        c=ck['coords']
        if c is not None:c=c.cuda()
        A=torch.eye(129,device='cuda',dtype=torch.double)
        B=torch.zeros(129,50,device='cuda',dtype=torch.double)
        for f,t in batches(e,c,tr):
            A+=f.double().T@f.double()
            B+=f.double().T@t.double()
        w=torch.linalg.solve(A,B).float()
        errors=[]
        for f,t in batches(e,c,val):
            errors.append((f@w-t).abs().mean()*stats['iqr_uV'])
        res[tag]=torch.stack(errors).view(16,2).mean(1).tolist()
        print(tag,np.mean(res[tag]))
    (out/'matched_mae.json').write_text(json.dumps(res))
if __name__=='__main__':run()

