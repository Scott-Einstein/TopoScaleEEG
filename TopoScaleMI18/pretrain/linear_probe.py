"""Ridge linear probe using only cached ssl_train and ssl_val subjects."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
from pretrain.objectives import normalize_window
from pretrain.topology import indices


class Probe:
    def __init__(self, options, stats):
        import mne
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'motor_imagery'))
        from mi_dataset import trial_windows, resolve_preprocessing
        folder = options.out/'data'/'motor'
        config = resolve_preprocessing('auto', stats)
        config['demean'] = False
        with (folder/'split.csv').open(encoding='utf-8-sig') as stream:
            roles = {row['subject']:row['split'] for row in csv.DictReader(stream)}
        self.samples = []
        self.stats = stats
        self.left = indices(stats['channels'], ['C3','FC3','CP3'])
        self.right = indices(stats['channels'], ['C4','FC4','CP4'])
        for row in json.loads((folder/'manifest.json').read_text(encoding='utf8')):
            role = roles[row['subject']]
            if role not in ('ssl_train','ssl_val'):
                continue
            cache = folder/'cache'/f"{row['subject']}R{row['run']}.npy"
            if not cache.exists():
                continue
            signal = np.load(cache, mmap_mode='r')
            with mne.io.read_raw_edf(row['path'], preload=False, verbose='ERROR') as raw:
                events = raw.annotations
                labels = [{'T1':0,'T2':1}.get(name) for name in events.description]
                for trial,label in trial_windows(signal, events.onset - raw.first_time, events.duration,
                                                  labels, config, row['path']):
                    self.samples.append((trial,label,role))
        for role in ('ssl_train','ssl_val'):
            if {item[1] for item in self.samples if item[2]==role} != {0,1}:
                raise ValueError(f'Probe requires left and right events in {role}')

    @torch.no_grad()
    def evaluate(self, encoder, device):
        encoder.eval()
        features = []
        for start in range(0,len(self.samples),16):
            signal = np.stack([sample[0] for sample in self.samples[start:start+16]])
            tokens = encoder(normalize_window(torch.from_numpy(signal).to(device),self.stats))
            left = tokens[:,self.left].mean((1,2))
            right = tokens[:,self.right].mean((1,2))
            features.append(torch.cat((left,right,left-right),dim=1).cpu())
        design = torch.cat(features).double()
        labels = torch.tensor([sample[1] for sample in self.samples])
        training = torch.tensor([sample[2]=='ssl_train' for sample in self.samples])
        return ridge_ba(design, labels, training)


def ridge_ba(design, labels, training):
    center = design[training].mean(0)
    scale = design[training].std(0,unbiased=False).clamp_min(1e-6)
    features = (design-center)/scale
    features = torch.cat((features, features.new_ones(len(labels),1)),dim=1)
    train = features[training]
    targets = labels[training].to(train.dtype)*2-1
    penalty = torch.eye(train.shape[1],dtype=train.dtype) * (.01*len(train))
    solution = torch.linalg.solve(train.T @ train + penalty, train.T @ targets)
    prediction = (features[~training] @ solution > 0).long()
    actual = labels[~training]
    return sum((prediction[actual==label]==label).float().mean().item() for label in (0,1))/2
