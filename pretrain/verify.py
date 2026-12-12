import sys
import torch
from model import Encoder


def load_encoder(path):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    encoder = Encoder(**checkpoint['model_args'])
    encoder.load_state_dict(checkpoint['encoder'],strict=True)
    return encoder.eval(),checkpoint


def features(encoder,checkpoint,x_uv,domain):
    stats = checkpoint['domains'][domain]
    if x_uv.shape[1] != len(stats['channels']):
        raise ValueError('Check channel count and ordering')
    return encoder((x_uv-stats['median_uV'])/stats['iqr_uV'])


if __name__ == '__main__':
    model,ck = load_encoder(sys.argv[1])
    print('epoch',ck['epoch'],'score',ck['score'])
    with torch.no_grad():
        for name,c,t in [('motor',64,200),('sleep',2,3000)]:
            tokens = features(model,ck,torch.randn(1,c,t),name)
            assert tokens.shape == (1,c,t//50,128) and torch.isfinite(tokens).all()
            print(name,tokens.shape,ck['domains'][name]['channels'])
