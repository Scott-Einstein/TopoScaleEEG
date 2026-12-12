"""Reader for the 16-bit, continuous EDF/EDF+ files for motor and Sleep Cassette."""
from pathlib import Path
import re
from fractions import Fraction
import numpy as np
from scipy.signal import resample_poly


def read_eeg(path, load_signal=True, sleep=False):
    with Path(path).open("rb") as f:
        header = f.read(256)
        if len(header) != 256 or header[:8].strip() != b"0":
            raise ValueError("不是标准 16 位 EDF 或头损坏")
        if header[192:236].strip().startswith(b"EDF+D"):
            raise ValueError("非连续记录，不能跨断点切窗")
        channels = int(header[252:256])
        count = int(header[236:244])
        duration = Fraction(header[244:252].decode().strip())
        offset = int(header[184:192])
        if not 1 <= channels <= 512 or offset != 256 + channels * 256 or duration <= 0:
            raise ValueError("通道数、头长度或记录时长异常")
        fields = []
        for width in (16, 80, 8, 8, 8, 8, 8, 80, 8, 32):
            raw = f.read(width * channels)
            if len(raw) != width * channels:
                raise ValueError("EDF 信号头不完整")
            fields.append([raw[i:i+width].decode("latin1").strip()
                           for i in range(0, len(raw), width)])
        labels, units = fields[0], fields[2]
        ns = np.array(fields[8], dtype=int)
        if np.any(ns <= 0):
            raise ValueError("每记录采样数无效")
        stride = int(ns.sum())
        payload = Path(path).stat().st_size - offset
        if count == -1:
            count = payload // (2 * stride)
        if count <= 0 or payload != count * stride * 2:
            raise ValueError("文件截断或记录数与长度不符")
        eeg = [i for i, name in enumerate(labels) if name.lower() != "edf annotations"]
        names = [labels[i].rstrip(".").upper() for i in eeg]
        if sleep:
            names = ['EEG Fpz-Cz', 'EEG Pz-Oz']
            labels = [name.upper() for name in labels]
            eeg = [labels.index(name.upper()) for name in names]
        elif len(eeg) != 64 or len(set(names)) != 64 or not all(re.fullmatch(r"[A-Z0-9]+", n) for n in names):
            raise ValueError("此读取器要求 EEGMMIDB 的 64 路唯一电极名称")
        if len(set(ns[eeg])) != 1:
            raise ValueError("EEG 通道采样率不一致")
        rate = Fraction(int(ns[eeg[0]]), 1) / duration
        if not 50 <= rate <= 2000:
            raise ValueError(f"异常采样率 {rate}")
        nwin = int(count * duration // 4)
        if nwin < 1:
            raise ValueError("不足一个完整 4 秒窗")
        scales = {"uv": 1., "µv": 1., "mv": 1e3, "v": 1e6}
        factor = np.array([scales[units[i].lower()] for i in eeg])
        p0, p1, d0, d1 = [np.array([float(col[i]) for i in eeg]) for col in fields[3:7]]
        if np.any(d1 <= d0) or np.any(p1 == p0) or not np.isfinite([p0, p1, d0, d1]).all():
            raise ValueError("物理量标定无效")
        if not load_signal:
            return names, float(rate), nwin, None
        digital = np.memmap(path, mode="r", dtype="<i2", offset=offset, shape=(count, stride))
        edges = np.r_[0, np.cumsum(ns)]
        data = np.stack([digital[:, edges[i]:edges[i+1]].reshape(-1) for i in eeg])
        uv = ((data - d0[:, None]) * ((p1-p0)/(d1-d0))[:, None] + p0[:, None]) * factor[:, None]
        ratio = Fraction(100, 1) / rate
        x = resample_poly(uv.astype("float32"), ratio.numerator, ratio.denominator, axis=1)
        x = np.ascontiguousarray(x[:, :nwin*400])
        if not np.isfinite(x).all():
            raise ValueError("重采样后出现非有限值")
        return names, float(rate), nwin, x
