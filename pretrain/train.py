"""EEGMMIDB masked reconstruction. Run python train.py --help."""
import argparse
import csv
import json
import logging
import math
from pathlib import Path
import platform
import random
import re
import sys
import time
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from eeg_data import read_eeg
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbone.model import Encoder
from types import SimpleNamespace

log = logging.getLogger('mixed')

def assign(a,rows):
    subjects = sorted({r["subject"] for r in rows})
    if a.split:
        groups = {}
        with a.split.open(encoding="utf-8-sig",newline="") as f:
            for r in csv.DictReader(f):
                s, g = r["subject"].strip().upper(),r["split"].strip().lower()
                if s in groups or g not in {"ssl_train","ssl_val","val","test","exclude"}:
                    raise ValueError(f"划分重复或角色不合法：{s} {g}")
                groups[s] = g
        missing = set(subjects)-groups.keys()
        if missing:
            raise ValueError(f"划分表缺少 {sorted(missing)}；不使用者标为 exclude")
    else:
        if len(subjects)<4:
            raise ValueError("自动划分至少需要4名被试；小样调试可用 --split 显式指定不同训练、验证被试")
        rng = random.Random(a.seed)
        rng.shuffle(subjects)
        n = len(subjects)
        train = max(2,min(n-2,int(0.7*n)))
        inner = max(1,round(train*0.1))
        outer_val = max(1,min(n-train-1,round(0.15*n)))
        roles = ["ssl_train"]*(train-inner)+["ssl_val"]*inner+["val"]*outer_val
        groups = dict(zip(subjects,roles+["test"]*(n-len(roles))))
    with (a.out/"split.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["subject","split"]); w.writerows(sorted(groups.items()))
    for g in ("ssl_train","ssl_val","val","test","exclude"):
        selected = [r for r in rows if groups[r["subject"]]==g]
        log.info("[2/5 划分] %-9s | %d 人 | %d 文件 | %d 窗",g,len({r["subject"] for r in selected}),len(selected),sum(r["windows"] for r in selected))
    return groups


def prepare(a,rows,channels,groups):
    cache = a.out/"cache"
    cache.mkdir()
    subset = [r for r in rows if groups[r["subject"]] in {"ssl_train","ssl_val"}]
    by_group = {"ssl_train":defaultdict(list),"ssl_val":defaultdict(list)}
    samples = []
    rng = np.random.default_rng(a.seed)
    for i,r in enumerate(subset,1):
        names,_,nw,x = read_eeg(r["path"], sleep=a.sleep)
        if names != channels:
            x = x[[names.index(name) for name in channels]]
        flat = np.ptp(x,axis=1) < 1e-6
        log.info("[3/5 转换 %d/%d] %s R%s | %d 窗 | 峰峰值中位数 %.2f µV | 全程平线 %d 导",
                 i,len(subset),r["subject"],r["run"],nw,np.median(np.ptp(x,axis=1)),flat.sum())
        if flat.all():
            log.warning("整段平线，排除该记录")
            continue
        path = cache / (r["subject"]+"R"+r["run"]+".npy")
        np.save(path,x)
        role = groups[r["subject"]]
        by_group[role][r["subject"]].append((path,nw))
        if role=="ssl_train":
            samples.append(x.ravel()[rng.integers(x.size,size=min(8192,x.size))])
    if not by_group["ssl_train"] or not by_group["ssl_val"]:
        raise ValueError("需要至少一名有效的 ssl_train 被试和另一名 ssl_val 被试")
    q1,center,q3 = np.percentile(np.concatenate(samples),[25,50,75])
    scale = float(q3-q1)
    if scale < 1e-6:
        raise ValueError('IQR too small')
    stats = dict(channels=channels, median_uV=float(center), iqr_uV=scale)
    log.info('Normalization %s', stats)
    return by_group, stats


def setup(args, domain):
    sleep = domain == 'sleep'
    root = args.sleep if sleep else args.data
    folder = args.out/domain
    folder.mkdir()
    options = SimpleNamespace(out=folder, seed=args.seed+int(sleep), sleep=sleep,
                              split=args.sleep_split if sleep else args.split)
    pattern = r'(SC[0-9]{3})([0-9])..-PSG' if sleep else r'(S[0-9]{3})R(04|08|12)'
    rows = []
    seen = set()
    channels = None
    files = sorted(root.rglob('*.[eE][dD][fF]'))
    for i,path in enumerate(files,1):
        match = re.fullmatch(pattern,path.stem.upper())
        if not match:
            continue
        subject,run = match.groups()
        if (subject,run) in seen:
            raise ValueError(f'Duplicate recording {path}')
        seen.add((subject,run))
        log.info('[1/5 %s %d/%d] %s',domain,i,len(files),path)
        names,hz,nw,_ = read_eeg(path,False,sleep)
        if channels is None:
            channels = sorted(names)
        if sorted(names) != channels:
            raise ValueError(f'Channel mismatch {path}')
        log.info('%g Hz -> 100 Hz | %d windows',hz,nw)
        rows.append(dict(subject=subject,run=run,path=str(path.resolve()),windows=nw))
    if not rows:
        raise ValueError(f'No {domain} EDF in {root}')
    (folder/'manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    return prepare(options,rows,channels,assign(options,rows))


@lru_cache(maxsize=12)
def mapped(path):
    return np.load(path,mmap_mode='r')


def window(records,index):
    for path,count in records:
        if index < count:
            return mapped(path)[:,400*index:400*(index+1)]
        index -= count
    raise IndexError(index)


def batches(groups,args,training,rng):
    people = groups['ssl_train' if training else 'ssl_val']
    totals = {s:sum(n for _,n in records) for s,records in people.items()}
    if training:
        subjects = rng.choices(list(people),k=args.batch*(args.steps//2))
        pairs = [(s,rng.randrange(totals[s])) for s in subjects]
    else:
        pairs = [(s,i) for s,n in totals.items()
                 for i in rng.sample(range(n),min(n,args.val_per_subject))]
    for start in range(0,len(pairs),args.batch):
        yield np.stack([window(people[s],i) for s,i in pairs[start:start+args.batch]])


def measure(raw,stats,encoder,head,device,generator):
    x = (torch.from_numpy(raw).to(device)-stats['median_uV'])/stats['iqr_uV']
    starts = torch.randint(5,(*x.shape[:2],1),generator=generator)
    offsets = torch.arange(8)-starts
    mask = ((offsets>=0)&(offsets<4)).to(device)
    pred = head(encoder(x,masked=mask))[mask].reshape(-1,200)
    target = x.unfold(-1,50,50)[mask].reshape(-1,200)
    taper = torch.hann_window(200,device=device)
    def spectrum(signal):
        return torch.log1p(torch.fft.rfft(signal*taper).abs().square())
    wave = (pred-target).abs().mean()
    spec = (spectrum(pred)-spectrum(target)).abs().mean()
    loss = wave+0.1*spec
    if not torch.isfinite(loss):
        raise FloatingPointError('Nonfinite loss')
    return loss,torch.stack([loss,wave,spec,target.abs().mean()]).detach().cpu().numpy()


def save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(a):
    torch.manual_seed(a.seed)
    data = {d:setup(a,d) for d in ('motor','sleep')}
    if a.check:
        log.info('Check complete')
        return
    config = dict(dim=128,depth=4,heads=4,single=False)
    encoder = Encoder(**config).to(a.device)
    head = nn.Linear(128,50).to(a.device)
    optimizer = torch.optim.AdamW([*encoder.parameters(),*head.parameters()],lr=a.lr)
    best = math.inf
    for epoch in range(1,a.epochs+1):
        row = dict(epoch=epoch)
        for phase in ('train','val'):
            training = phase == 'train'
            encoder.train(training)
            head.train(training)
            seed = a.seed+epoch*2 if training else a.seed
            streams = {d:batches(groups,a,training,random.Random(seed+i))
                       for i,(d,(groups,_)) in enumerate(data.items())}
            generators = {d:torch.Generator().manual_seed(seed+i) for i,d in enumerate(data)}
            sums = {d:np.zeros(4) for d in data}
            counts = dict.fromkeys(data,0)
            step = 0
            while streams:
                for d in list(streams):
                    raw = next(streams[d],None)
                    if raw is None:
                        del streams[d]
                        continue
                    step += 1
                    with torch.set_grad_enabled(training):
                        loss,values = measure(raw,data[d][1],encoder,head,a.device,generators[d])
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            optimizer.step()
                    sums[d] += values*len(raw)
                    counts[d] += len(raw)
                    if step % a.log_every == 0 or step <= 2:
                        log.info('[4/5 %d/%d %s batch %d %s] loss %.5f wave %.5f spec %.5f',
                                 epoch,a.epochs,phase,step,d,*values[:3])
            for d,(_,stats) in data.items():
                loss,wave,spec,baseline = sums[d]/counts[d]
                scale = stats['iqr_uV']
                metrics = dict(loss=loss,wave=wave,spec=spec,mae_uV=wave*scale,
                               baseline_uV=baseline*scale,gain_pct=100*(1-wave/max(baseline,1e-12)))
                log.info('%s %s windows=%d MAE=%.3f uV gain=%.2f%%',phase,d,counts[d],wave*scale,metrics['gain_pct'])
                row.update({f'{phase}_{d}_{k}':v for k,v in metrics.items()})
        score = float((row['val_motor_loss']+row['val_sleep_loss'])/2)
        row['score'] = score
        with (a.out/'metrics.csv').open('a',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        state = dict(encoder=encoder.state_dict(),model_args=config,epoch=epoch,score=score,
                     domains={d:stats for d,(_,stats) in data.items()},sample_rate=100,coords=None)
        if score < best:
            best = score
            save(state,a.out/'best_encoder.pt')
            log.info('Updated best_encoder.pt epoch %d',epoch)
        save(state,a.out/'last_encoder.pt')
        log.info('[5/5] epoch %d score %.6f best %.6f',epoch,score,best)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # EEGMMIDB 数据集路径（修改为实际路径）
    parser.add_argument('--data', type=Path,
                        default=Path('/data7/wenyunxiang/TopoScale-EEG/TopoScaleEEG/EEGMMIDB/data'))

    # Sleep-EDF Expanded 数据集路径（修改为实际路径）
    parser.add_argument('--sleep', type=Path,
                        default=Path('/data7/wenyunxiang/TopoScale-EEG/TopoScaleEEG/Sleep-EDF/data/sleep-cassette'))

    # 输出路径及被试划分文件
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', type=Path, default='/data7/wenyunxiang/TopoScale-EEG/TopoScaleEEG/split/motor_split.csv')
    parser.add_argument('--sleep-split', type=Path, default='/data7/wenyunxiang/TopoScale-EEG/TopoScaleEEG/split/sleep_split.csv')

    # 训练参数
    for key, value in [
        ('epochs', 20),
        ('steps', 100),
        ('batch', 4),
        ('val-per-subject', 16),
        ('log-every', 1),
        ('seed', 42)
    ]:
        parser.add_argument('--' + key, type=int, default=value)

    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda:1' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--check', action='store_true')

    args = parser.parse_args()

    if min(args.epochs, args.steps, args.batch, args.val_per_subject,
           args.log_every, args.lr) <= 0 or args.steps % 2:
        parser.error('Use positive parameters and even steps')

    args.out.mkdir(parents=True, exist_ok=False)

    (args.out / 'config.json').write_text(
        json.dumps(vars(args), default=str, indent=2), encoding='utf8'
    )

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.out / 'run.log', encoding='utf8')
        ]
    )

    try:
        train(args)
    except Exception:
        log.exception('Training stopped')
        raise
