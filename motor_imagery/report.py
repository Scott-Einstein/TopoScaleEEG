import json, csv, os
from pathlib import Path
import numpy as np
root=Path(os.environ['HOME'])
out=root/'results'
summary=json.loads((out/'summary.json').read_text())
i=summary['winner']
rows=list(csv.DictReader(open(out/f'MI-0{i}-test.csv')))
scores={}
for row in rows:
    scores.setdefault(row['record'][:4],[]).append(row['label']==row['prediction'])
means=np.array([np.mean(x) for x in scores.values()])
lo,hi=np.percentile(np.random.default_rng(2026).choice(means,(10000,len(means))).mean(1),[2.5,97.5])
with open(out/'subjects.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['subject','trials','accuracy'])
    for name,x in scores.items(): w.writerow([name,len(x),np.mean(x)])
names=['随机初始化','冻结编码器','全量微调','保留通道','左右半球差异','半球差异与电极坐标']
with open(out/'report.md','w') as f:
    def line(t=''):print(t,file=f)
    line('# EEGMMIDB 左右手运动想象实验')
    line()
    line(f"验证集选中 MI-0{i}。测试集共 {len(scores)} 人、{len(rows)} 个试次。逐被试准确率均值为 {means.mean():.2%}，按被试重采样 10000 次得到的 95% 百分位区间为 {lo:.2%} 至 {hi:.2%}。")
    line()
    line('|实验|方案|最佳轮次|验证平衡准确率|测试准确率|测试平衡准确率|测试 Macro-F1|被试平均准确率|')
    line('|---|---|---:|---:|---:|---:|---:|---:|')
    for j,a in enumerate(summary['results'],1):
        t=a['test']
        line(f"|MI-0{j}|{names[j-1]}|{a['epoch']}|{a['ba']:.2%}|{t['acc']:.2%}|{t['ba']:.2%}|{t['f1']:.4f}|{t['subject_acc']:.2%}|")
    line()
    line('选中模型的混淆矩阵按真实类别分行，预测类别分列，顺序为左、右。')
    line()
    line(str(summary['results'][i-1]['test']['cm']))
    line()
    line('实验设计与复现步骤见 motor_imagery/README.md。只跑了一个随机种子，区间未涵盖训练随机性。')
print((out/'report.md').read_text())

with open(out/'report.md','a') as f:
    line()
    line('本次结果中 MI-02、03、04 将测试集全部判为右手，未能区分左右。MI-06 左手召回率 47.24%，右手 64.84%。独立频带功率对照测试准确率 55.29%，与 MI-06 相差 6 个正确试次。当前结果不足以认定预训练模型有稳定优势。')
