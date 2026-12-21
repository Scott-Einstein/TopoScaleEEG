"""Named motor electrodes in head coordinates (metres)."""
import csv
import torch


def key(name):
    return name.strip().rstrip('.').upper()


def indices(source, target):
    lookup = {key(name): i for i, name in enumerate(source)}
    if len(lookup) != len(source) or len({key(n) for n in target}) != len(target):
        raise ValueError('Duplicate channels after case/dot normalization')
    missing = [name for name in target if key(name) not in lookup]
    if missing:
        raise ValueError(f'Missing channels: {missing}')
    return [lookup[key(name)] for name in target]


def validate_coords(names, xyz):
    if xyz.shape != (len(names), 3) or not torch.isfinite(xyz).all():
        raise ValueError('Expected one finite xyz triple per channel')
    if len(torch.unique(xyz, dim=0)) != len(names):
        raise ValueError('Duplicate electrode positions')
    left, right = indices(names, ['C3', 'C4'])
    if not xyz[left, 0] < 0 < xyz[right, 0]:
        raise ValueError('Expected head frame +x right, C3 left of origin and C4 right')
    if not 0.04 < float(torch.dist(xyz[left], xyz[right])) < 0.25 or xyz.abs().max() > 0.30:
        raise ValueError('Check electrode scale and units (metres)')


def motor_geometry(names, csv_path=None):
    if csv_path:
        with open(csv_path, encoding='utf-8-sig', newline='') as f:
            rows = list(csv.DictReader(f))
        source = [row['channel'] for row in rows]
        values = [[float(row[k]) for k in ('x','y','z')] for row in rows]
        origin = 'CSV: ' + str(csv_path)
    else:
        try:
            import mne
        except ModuleNotFoundError as exc:
            if exc.name != 'mne':
                raise
            raise RuntimeError(
                'Default standard_1005 coordinates require MNE. Use python -m pip install mne, '
                'or pass --coords <previous motor/coords.csv> in metres.'
            ) from exc
        montage = mne.channels.make_standard_montage('standard_1005')
        # set_montage transforms the template into the head frame using fiducials.
        source = [montage.ch_names[i] for i in indices(montage.ch_names, names)]
        info = mne.create_info(source, sfreq=100, ch_types='eeg')
        info.set_montage(montage, on_missing='raise')
        values = [ch['loc'][:3].tolist() for ch in info['chs']]
        origin = f'MNE {mne.__version__} standard_1005 template'
    xyz = torch.tensor([values[i] for i in indices(source, names)], dtype=torch.float32)
    validate_coords(names, xyz)
    return xyz, origin
