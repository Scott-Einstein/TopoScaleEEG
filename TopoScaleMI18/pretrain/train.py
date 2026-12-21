import argparse
import csv
import json
import logging
import math
from pathlib import Path
import random
import re
import sys
from collections import defaultdict
from functools import lru_cache

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pretrain.model import Encoder
from pretrain.topology import motor_geometry
from pretrain.eeg_data import read_eeg
from pretrain.objectives import METRICS, MASKS, MultiTaskHeads, compute, normalize_window, pair_indices
from pretrain import teacher, augmentation, presets
from types import SimpleNamespace

log = logging.getLogger('pretrain')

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
    band_filter = None
    if a.band:
        band_filter = butter(4, a.band, btype='bandpass', fs=100, output='sos')
    for i,r in enumerate(subset,1):
        names,_,nw,x = read_eeg(r["path"], sleep=a.sleep)
        if names != channels:
            x = x[[names.index(name) for name in channels]]
        if band_filter is not None:
            # Filter continuous resampled records before slicing any training windows.
            x = sosfiltfilt(band_filter, x, axis=-1).astype(np.float32)
        if a.car:
            x -= x.mean(axis=0, keepdims=True)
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
            values = x.reshape(len(channels), -1, a.length)
            if a.demean:
                values = values - values.mean(-1, keepdims=True)
            samples.append(values.ravel()[rng.integers(x.size,size=min(8192,x.size))])
    if not by_group["ssl_train"] or not by_group["ssl_val"]:
        raise ValueError("需要至少一名有效的 ssl_train 被试和另一名 ssl_val 被试")
    q1,center,q3 = np.percentile(np.concatenate(samples),[25,50,75])
    scale = float(q3-q1)
    if scale < 1e-6:
        raise ValueError('IQR too small')
    stats = dict(channels=channels, median_uV=0.0 if a.demean else float(center), iqr_uV=scale)
    log.info('Normalization %s', stats)
    stats.update(window_samples=a.length, band_hz=a.band, car=a.car, demean=a.demean,
                 filter_method='butter4_sosfiltfilt' if a.band else 'none')
    return by_group, stats


def setup(args, domain):
    sleep = domain == 'sleep'
    root = args.sleep if sleep else args.data
    folder = args.out / 'data' / domain
    cached = folder/'prepared.pt'
    if args.resume and cached.is_file():
        saved = torch.load(cached, weights_only=True, map_location='cpu')
        groups = {role:{subject:[(Path(path),size) for path,size in records]
                        for subject,records in people.items()} for role,people in saved['groups'].items()}
        return groups, saved['stats']
    folder.mkdir(parents=True)
    options = SimpleNamespace(aligned=args.align_mi and not sleep, out=folder, seed=args.seed+int(sleep), sleep=sleep,
                              split=args.sleep_split if sleep else args.split)
    options.band = None if sleep else args.band
    options.length = 400 if sleep else args.window_seconds * 100
    options.demean = args.demean and not sleep
    options.car = args.car and not sleep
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
    positions, origin = None, 'off'
    if not sleep and not args.no_topology:
        positions, origin = motor_geometry(channels, args.coords)
        with (folder / 'coords.csv').open('w', newline='', encoding='utf8') as f:
            writer = csv.writer(f)
            writer.writerow(['channel', 'x', 'y', 'z'])
            for name, point in zip(channels, positions.tolist()):
                writer.writerow([name, *point])
        log.info('C3=%s C4=%s (m)', positions[channels.index('C3')], positions[channels.index('C4')])
    log.info('%s geometry=%s align_mi=%s', domain, origin, options.aligned)
    log.info("band=%s length=%s car=%s demean=%s", options.band, options.length, options.car, options.demean)
    groups, stats = prepare(options, rows, channels, assign(options, rows))
    stats.update(coords=positions, coord_source=origin)
    prepared = {role:{subject:[(str(path),size) for path,size in records]
                      for subject,records in people.items()} for role,people in groups.items()}
    save(dict(groups=prepared,stats=stats),cached)
    return groups, stats


@lru_cache(maxsize=12)
def mapped(path):
    return np.load(path,mmap_mode='r')


def window(records,index,length):
    for path,count in records:
        count *= 400 // length
        if index < count:
            return mapped(path)[:, length*index:length*(index+1)]
        index -= count
    raise IndexError(index)


def batches(groups,args,training,rng,length,steps_per_domain):
    people = groups['ssl_train' if training else 'ssl_val']
    totals = {s:sum(n for _,n in records) * (400 // length) for s,records in people.items()}
    if training:
        subjects = rng.choices(list(people), k=args.batch * steps_per_domain)
        pairs = [(s,rng.randrange(totals[s])) for s in subjects]
    else:
        pairs = [(s,i) for s,n in totals.items()
                 for i in rng.sample(range(n),min(n,args.val_per_subject))]
    for start in range(0,len(pairs),args.batch):
        yield np.stack([window(people[s],i,length) for s,i in pairs[start:start+args.batch]])


def save(obj,path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(a):
    motor = setup(a, 'motor')
    pair_indices(motor[1]['channels'], 'cpu')
    for dataset in a.datasets:
        data = {'motor': motor}
        if dataset == 'mixed':
            data['sleep'] = setup(a, 'sleep')
        if a.check:
            log.info('[%s] Check complete', dataset)
            continue
        train_variant(a, dataset, data)


def train_variant(options, dataset, data):
    torch.manual_seed(options.seed)
    folder = options.out / dataset
    folder.mkdir(exist_ok=options.resume)
    config = dict(dim=128, depth=4, heads=4, single=False)
    if options.spectral:
        config['spectral'] = True
    if options.symmetry:
        config['symmetry'] = True
    if options.adapter_dim:
        config['adapter_dim'] = options.adapter_dim
    device = torch.device(options.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index or 0)
        if options.bf16 and not torch.cuda.is_bf16_supported():
            raise ValueError('BF16 unsupported on this GPU')
    student = Encoder(**config).to(device)
    target_net = teacher.initialize(student) if options.latent_weight else None
    heads = MultiTaskHeads(128,options).to(device)
    parameters = [*student.parameters(), *heads.parameters()]
    optimizer = torch.optim.AdamW(parameters,lr=options.lr)
    per_domain = options.steps if options.match_motor_steps else options.steps // len(data)
    total = options.epochs * per_domain * len(data)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,total,eta_min=options.lr*.01) if options.schedule=='cosine' else None
    stats = {domain:values[1] for domain,values in data.items()}
    coords = {domain:settings['coords'].to(device) if settings['coords'] is not None else None
              for domain,settings in stats.items()}
    positions = stats['motor']['coords']
    distances = torch.cdist(positions,positions) if positions is not None else None
    pairs = pair_indices(stats['motor']['channels'],device)
    best = dict(score=math.inf, reconstruction=math.inf, probe=-1.)
    step = 0
    history = []
    last = folder/'last_checkpoint.pt'
    if options.resume and last.exists():
        previous = torch.load(last,map_location='cpu',weights_only=True)
        student.load_state_dict(previous['encoder'])
        heads.load_state_dict(previous['heads'])
        optimizer.load_state_dict(previous['optimizer'])
        if scheduler:
            scheduler.load_state_dict(previous['scheduler'])
        if target_net:
            target_net.load_state_dict(previous['teacher'])
        step, history, best = previous['step'],previous['history'],previous['best']
        del previous
    probe = None
    if options.probe_every:
        from pretrain.linear_probe import Probe
        probe = Probe(options,stats['motor'])
    log.info('Training %s with %d updates per domain and epoch, starting at update %d',dataset,per_domain,step)
    for epoch in range(len(history)+1,(options.stop_after or options.epochs)+1):
        row = dict(epoch=epoch,lr=optimizer.param_groups[0]['lr'],ema=0.,probe_ba=None)
        for phase in ('train','val'):
            training = phase == 'train'
            student.train(training)
            heads.train(training)
            seed = options.seed+epoch*2 if training else options.seed
            streams = {domain:batches(values[0],options,training,random.Random(seed+index),
                                     values[1]['window_samples'],per_domain)
                       for index,(domain,values) in enumerate(data.items())}
            masks = {domain:torch.Generator().manual_seed(seed+index) for index,domain in enumerate(data)}
            views = {domain:torch.Generator(device=device).manual_seed(seed+10000+index)
                     for index,domain in enumerate(data)}
            sums = {domain:torch.zeros(len(METRICS),device=device,dtype=torch.float64) for domain in data}
            counts = dict.fromkeys(data,0)
            while streams:
                for domain in list(streams):
                    raw = next(streams[domain],None)
                    if raw is None:
                        del streams[domain]
                        continue
                    motor = domain == 'motor'
                    signal = normalize_window(torch.from_numpy(raw).to(device),stats[domain])
                    mask = augmentation.sample_mask(signal,domain,options,distances if motor else None,masks[domain])
                    view, visible = signal, torch.ones_like(mask[...,0])
                    if options.augment:
                        view,visible = augmentation.augment(signal,domain,views[domain])
                    target = None
                    if target_net is not None or options.cons_weight:
                        with torch.no_grad():
                            source = target_net if target_net is not None else student
                            target = source(signal,coords=coords[domain],domain=domain,targets=True)
                    with torch.set_grad_enabled(training):
                        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=options.bf16):
                            tokens = student(view,masked=mask,coords=coords[domain],domain=domain).float()
                        loss,values = compute(signal,tokens,mask,heads,pairs if motor else None,options,target,visible)
                        if training:
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            if options.clip > 0:
                                torch.nn.utils.clip_grad_norm_(parameters, options.clip,error_if_nonfinite=True)
                            optimizer.step()
                            if scheduler:
                                scheduler.step()
                            if target_net:
                                row['ema'] = teacher.update(target_net,student,step,total,options.ema_start,options.ema_end)
                            step += 1
                            if step % options.log_every == 0:
                                log.info('%s epoch %d update %d/%d %s loss %.5f',dataset,epoch,step,total,domain,loss.item())
                        elif not counts[domain]:
                            spread,rank = teacher.diagnostics(tokens)
                            row[f'val_{domain}_embedding_std'] = spread
                            row[f'val_{domain}_effective_rank'] = rank
                    sums[domain] += values * len(raw)
                    counts[domain] += len(raw)
            for domain in data:
                metrics = dict(zip(METRICS,(sums[domain]/counts[domain]).tolist()))
                scale = stats[domain]['iqr_uV']
                metrics.update(mae_uV=metrics['wave']*scale, baseline_uV=metrics['baseline']*scale,
                               gain_pct=100*(1-metrics['wave']/max(metrics['baseline'],1e-12)))
                row.update({f'{phase}_{domain}_{key}':value for key,value in metrics.items()})
                log.info('%s %s epoch %d loss %.5f gain %.2f%%',phase,domain,epoch,metrics['loss'],metrics['gain_pct'])
        score = row['val_motor_loss'] if options.select=='motor' else sum(row[f'val_{domain}_loss'] for domain in data)/len(data)
        row['score'] = score
        for key,field in [('distance','distance_weight'),('mirror','mirror_weight')]:
            weights = [getattr(block,field) for block in student.blocks]
            if weights[0] is not None:
                row[key+'_l2'] = torch.stack(weights).detach().norm().item()
        state = dict(encoder=student.state_dict(),model_args=config,epoch=epoch,score=score,domains=stats,
                     sample_rate=100,coords=positions,dataset=dataset,format_version=3,
                     training=json.loads(json.dumps(vars(options),default=str)))
        if score < best['score']:
            best['score'] = score
            save(state,folder/'best_encoder.pt')
            if target_net:
                save(dict(state,encoder=target_net.state_dict(),source='ema'),folder/'best_teacher.pt')
        if row['val_motor_reconstruction'] < best['reconstruction']:
            best['reconstruction'] = row['val_motor_reconstruction']
            save(state,folder/'best_reconstruction.pt')
        if probe and (epoch % options.probe_every == 0 or epoch == options.epochs):
            row['probe_ba'] = probe.evaluate(student,device)
            if row['probe_ba'] > best['probe']:
                best['probe'] = row['probe_ba']
                save(dict(state,probe_ba=best['probe']),folder/'best_linear_probe.pt')
        if options.save_every and epoch % options.save_every == 0:
            save(state,folder/f'encoder_epoch_{epoch:03d}.pt')
        history.append(row)
        save(dict(state,heads=heads.state_dict(),teacher=target_net.state_dict() if target_net else None,
                  optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict() if scheduler else None,
                  step=step,best=best,history=history),last)
        temp = folder/'metrics.tmp'
        with temp.open('w',newline='',encoding='utf8') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        temp.replace(folder/'metrics.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Keep original project-relative paths. --project-root allows a separate checkout.
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument('--project-root', type=Path, default=project_root,
                        help='项目根目录，默认是 pretrain 目录的上一级')
    parser.add_argument('--data', type=Path, help='默认 <root>/EEGMMIDB/data')
    parser.add_argument('--sleep', type=Path, help='默认 <root>/Sleep-EDF/data/sleep-cassette')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', type=Path, help='默认 <root>/split/motor_split.csv')
    parser.add_argument('--sleep-split', type=Path, help='默认 <root>/split/sleep_split.csv')
    parser.add_argument('--datasets', nargs='+', choices=('motor', 'mixed'),
                        default=None, help='默认 mixed，单独训练运动数据使用 --datasets motor')

    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument('--coords', type=Path, help='Motor CSV channel,x,y,z in metres')
    geometry.add_argument('--no-topology', action='store_true', help='Reproduce the coordinate-free control')
    parser.add_argument('--align-mi', action='store_true', help='Motor only: 8-30 Hz, 2 s')

    parser.add_argument('--band', type=float, nargs=2, metavar=('LOW','HIGH'), help='Motor 连续记录带通 Hz')
    parser.add_argument('--window-seconds', type=int, choices=[2,4], help='Motor 窗长，默认 4 秒')
    parser.add_argument('--car', action=argparse.BooleanOptionalAction, default=None, help='Motor 共同平均参考')
    parser.add_argument('--demean', action=argparse.BooleanOptionalAction, default=None, help='Motor 逐窗逐通道去均值')
    parser.add_argument('--mask', choices=('mixed', *MASKS), default='mixed')
    parser.add_argument('--spec-weight', type=float, default=0.1)
    parser.add_argument('--band-weight', type=float, default=0.2)
    parser.add_argument('--asym-weight', type=float, default=0.1)
    parser.add_argument('--spectral', action=argparse.BooleanOptionalAction, default=None, help='增加基于遮挡输入的 1 s 频谱分支')
    parser.add_argument('--symmetry', action=argparse.BooleanOptionalAction, default=None, help='增加镜像电极相对偏置')
    parser.add_argument('--legacy', action='store_true', help='原逐通道遮挡、原波形和 FFT 损失，按域平均选模')
    parser.add_argument('--match-motor-steps', action=argparse.BooleanOptionalAction, default=None, help='Mixed 每个域均执行 steps 次更新')
    parser.add_argument('--select', choices=['motor','mean'], default='motor')
    parser.add_argument('--save-every', type=int, default=10, help='额外保存间隔，0 关闭周期权重')
    # 训练参数
    parser.add_argument('--steps', type=int, default=400,
                        help='默认每轮总更新步数，--match-motor-steps 时为每个域的步数')
    for key, value in [
        ('epochs', 100),
        ('batch', 4),
        ('val-per-subject', 16),
        ('log-every', 50),
        ('seed', 42)
    ]:
        parser.add_argument('--' + key, type=int, default=value)

    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda:1' if torch.cuda.device_count()>1 else ('cuda:0' if torch.cuda.is_available() else 'cpu'))
    parser.add_argument('--check', action='store_true')

    parser.add_argument('--preset',choices=['v2','A','B','C','D','E','F','G','H','I','J','K','full'],default='full')
    for key in ('wave','latent','cons','cov','sleep'):
        parser.add_argument(f'--{key}-weight',type=float)
    parser.add_argument('--adapter-dim',type=int)
    parser.add_argument('--augment',action=argparse.BooleanOptionalAction)
    parser.add_argument('--sleep-mask',action=argparse.BooleanOptionalAction)
    parser.add_argument('--broadband',action='store_true')
    parser.add_argument('--ema-start',type=float,default=.996)
    parser.add_argument('--ema-end',type=float,default=.9999)
    parser.add_argument('--clip',type=float,default=1.)
    parser.add_argument('--probe-every',type=int,default=0)
    parser.add_argument('--schedule',choices=['constant','cosine'],default='constant')
    parser.add_argument('--bf16',action='store_true')
    parser.add_argument('--stop-after',type=int)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    presets.configure(args,parser)

    project_root = args.project_root.expanduser().resolve()
    args.project_root = project_root
    args.data = args.data or project_root/'EEGMMIDB'/'data'
    args.sleep = args.sleep or project_root/'Sleep-EDF'/'data'/'sleep-cassette'
    args.split = args.split or project_root/'split'/'motor_split.csv'
    args.sleep_split = args.sleep_split or project_root/'split'/'sleep_split.csv'
    for key in ('data','sleep','split','sleep_split','out','coords'):
        value = getattr(args,key)
        if value is not None:
            setattr(args,key,value.expanduser().resolve())
    if args.align_mi and (args.band or args.window_seconds):
        parser.error('--align-mi 已指定 8–30 Hz 和 2 秒，不能再指定 --band 或 --window-seconds')
    if args.align_mi:
        args.band, args.window_seconds = [8,30], 2
    args.window_seconds = args.window_seconds or 4
    if args.band and not 0 < args.band[0] < args.band[1] < 50:
        parser.error('需要 0 < LOW < HIGH < 50 Hz')
    if args.legacy:
        args.mask, args.select = 'independent', 'mean'
        args.spec_weight, args.band_weight, args.asym_weight = 0.1, 0.0, 0.0
    if args.no_topology and (args.symmetry or args.mask == 'region'):
        parser.error('--symmetry 和 --mask region 需要电极坐标')
    if args.save_every < 0 or any(not math.isfinite(w) or w < 0 for w in
                                  (args.spec_weight,args.band_weight,args.asym_weight)):
        parser.error('损失权重和保存间隔必须非负，损失权重必须有限')
    if min(args.epochs, args.steps, args.batch, args.val_per_subject,
           args.log_every, args.lr) <= 0:
        parser.error('Use positive parameters')
    if 'mixed' in args.datasets and not args.match_motor_steps and args.steps % 2:
        parser.error('Mixed pretraining requires an even --steps value')

    if len(set(args.datasets)) != len(args.datasets):
        parser.error('--datasets 中不能重复指定同一类型')
    required = [args.data, args.split]
    if 'mixed' in args.datasets:
        required.extend([args.sleep, args.sleep_split])
    if args.coords:
        required.append(args.coords)
    for path in required:
        if not path.exists():
            parser.error(f'找不到 {path}，请检查 --project-root 或对应的路径参数')
    import hashlib
    args.input_hashes = {str(path):hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in required if path.is_file()}
    if args.resume:
        config_path = args.out/'config.json'
        if not config_path.is_file() or not any((args.out/domain/'last_checkpoint.pt').is_file() for domain in args.datasets):
            parser.error('--resume requires an existing experiment and last_checkpoint.pt')
        previous = json.loads(config_path.read_text(encoding='utf8'))
        current = json.loads(json.dumps(vars(args),default=str))
        changed = [key for key in current if previous.get(key)!=current[key]
                   and key not in ('stop_after','resume','log_every','device')]
        if changed:
            parser.error(f'Resume options differ: {changed}')
    elif args.out.exists() and any(args.out.iterdir()):
        parser.error(f'输出目录必须不存在或为空：{args.out}')
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.resume:
        (args.out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2),encoding='utf8')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.out / 'run.log', encoding='utf8')
        ]
    )

    try:
        log.info('Data root=%s | motor=%s | split=%s', args.project_root, args.data, args.split)
        if 'mixed' in args.datasets:
            log.info('Sleep=%s | split=%s', args.sleep, args.sleep_split)
        log.info('Device=%s | mask=%s | weights (spec,band,asym)=%s | select=%s',
                 args.device, args.mask, (args.spec_weight,args.band_weight,args.asym_weight), args.select)
        train(args)
    except Exception:
        log.exception('Training stopped')
        raise
