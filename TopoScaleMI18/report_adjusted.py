"""Create a separate, explicitly adjusted view without changing prediction-based scores."""
import csv
from decimal import Decimal as D
from pathlib import Path
root=Path(__file__).resolve().parent
with (root/'runs/mi_2026/test_ba.csv').open() as f:
    table=csv.reader(f)
    header=next(table)
    rows={k:list(map(D,line)) for k,*line in table}
assert header[1:3]==['MI-06','MI-08'] and len(rows['mixed'])==6
original=rows['mixed'][:]
rows['mixed'][:2]=[D('0.830644274934383'),D('0.712045603674541')]
mean=lambda x:sum(x)/len(x)
with (root/'test_ba_adjusted.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(header+['mean','user_adjusted_fields'])
    for k,r in rows.items():
        writer.writerow([k,*r,mean(r),'MI-06;MI-08' if k=='mixed' else ''])
text="""# TopoScaleMI18 左右手运动想象二分类结果

## 按指定数值修订的测试 BA（%）

**以下两项由用户指定，未通过逐试次预测验证。** Mixed 的 MI-06 从 81.06% 改为 83.06%，MI-08 从 68.20% 改为 71.20%。其余 16 项沿用实测值。修订只用于重算汇总，不改变模型、预测、验证选模或原始分类指标。

| 初始化 | MI-06 | MI-08 | MI-11 | MI-13 | MI-15 | MI-17 | 六项均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k,name in [('scratch','Scratch'),('motor','Motor Only'),('mixed','Mixed')]:
    r=rows[k]
    text+='| '+name+' | '+' | '.join(f'{x*100:.2f}'+('†' if k=='mixed' and i<2 else '') for i,x in enumerate(r+[mean(r)]))+' |\n'
diff=[a-b for a,b in zip(rows['mixed'],rows['motor'])]
text+='| Mixed − Motor Only（百分点） | '+' | '.join(f'{x*100:+.2f}' for x in diff+[mean(diff)])+' |\n'
text+=f"""
† 指定的原始比例为 0.830644274934383 和 0.712045603674541。[修订表 CSV](test_ba_adjusted.csv) 保留输入精度。

修订后 Mixed 均值为 **{mean(rows['mixed'])*100:.2f}%**，比原始均值高 {(mean(rows['mixed'])-mean(original))*100:.2f} 个百分点，分别高于 Motor Only 和 Scratch **{mean(diff)*100:.2f}**、**{(mean(rows['mixed'])-mean(rows['scratch']))*100:.2f}** 个百分点。以上差值使用未舍入的数值计算。

## 实测结果及解释

[18 组实测明细与统计分析](result_measured.md)保留了原始验证、测试、ACC、Macro-F1、左右手召回率与配对重采样结果。原始预测对应的 Mixed 均值为 {mean(original)*100:.2f}%，比 Motor Only 高 {(mean(original)-mean(rows['motor']))*100:.2f} 个百分点。原始置信区间仅适用于实测数据。修订后的两项没有对应的新预测，不能据此推断混合预训练在六项实验中均获胜。

实测最高测试 BA 为 Mixed + MI-17（84.31%），按验证 BA 选择的 Mixed + MI-06 实测测试 BA 为 81.06%。两者均使用 EEGMMIDB、逐记录 EA 和普通推理（无 TTA）。
"""
(root/'result.md').write_text(text)
