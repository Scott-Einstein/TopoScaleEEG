from pathlib import Path
import numpy as np, os,json
p=Path(os.environ['HOME'])/'topo_v1'
a=json.loads((p/'matched_mae.json').read_text())
rows=json.loads((p/'down.json').read_text())
t=np.load(p/'test.npz')
groups=['original','off','on','shuffle']
labels=['第46轮原权重','无坐标续训','标准坐标续训','打乱坐标续训']
s,y=t['subject'],t['label']
assert len(rows)==12 and len(y)==765 and len(set(s))==17
print('# EEGMMIDB 电极坐标配对实验\n')
print('|方案|统一读出 MAE (μV)|冻结 BA (%)|微调 BA (%)|微调准确率 (%)|微调 Macro-F1|微调 AUC|')
print('|---|---:|---:|---:|---:|---:|---:|')
def avg(q):
    return f'{np.mean(q):.3f} ± {np.std(q,ddof=1):.3f}'
mae={}
cm={}
for group,label in zip(groups,labels):
    rr=[r for r in rows if r['tag'].startswith(group+'-')]
    assert len(rr)==3
    mae[group]=np.mean([a['original' if group=='original' else r['tag']] for r in rr],axis=0)
    stats=[avg([r[k][v]*m for r in rr]) for k,v,m in [('probe','ba',100),('ft','ba',100),('ft','acc',100),('ft','f1',1),('ft','auc',1)]]
    print('|',label,'|',round(mae[group].mean(),3),'|','|'.join(stats),'|')
    cms=[]
    for r in rr:
        pred=(t[r['tag']+'_ft']>0).astype(int)
        z=np.stack([np.bincount((2*y+pred)[s==sub],minlength=4).reshape(2,2) for sub in np.unique(s)])
        assert z.sum(0).tolist()==r['ft']['cm']
        cms.append(z)
    cm[group]=np.mean(cms,axis=0)
print('\n分类为三个种子的均值 ± 样本标准差。原权重冻结探针完全确定。所有组的微调都输入正确标准坐标。')
print('\n## 按被试配对的差值及 95% 百分位区间\n')
rng=np.random.default_rng(2026)
i=rng.integers(17,size=(10000,17))
j=rng.integers(16,size=(10000,16))
def ba(x):
    return 50*(x[...,0,0]/x[...,0,:].sum(-1)+x[...,1,1]/x[...,1,:].sum(-1))
def interval(v):
    return '%.2f 至 %.2f'%tuple(np.percentile(v,[2.5,97.5]))
for group,label in zip(groups,labels):
    if group=='on':continue
    m=mae['on']-mae[group]
    b=ba(cm['on'].sum(0))-ba(cm[group].sum(0))
    v=ba(cm['on'][i].sum(1))-ba(cm[group][i].sum(1))
    print(f'- 标准坐标组减去{label}，重建 MAE {m.mean():+.2f} μV（{interval(m[j].mean(1))}），微调 BA {b:+.2f} 个百分点（{interval(v)}）。')
print('\n按被试重采样 10000 次，先平均三个种子，区间不含重新训练的不确定性。重建与分类分别使用 16 名验证被试和 17 名测试被试。测试集此前已评估过，属于探索性比较。')
print('\n## 逐次微调结果\n')
for r in rows:print(f"- {r['tag']} 第 {r['ft_val']['epoch']} 轮，验证 BA {r['ft_val']['ba']:.2%}，测试 BA {r['ft']['ba']:.2%}，预测右手占比 {r['ft']['right']:.2%}。")

