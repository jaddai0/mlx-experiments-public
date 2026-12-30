"""Repeat the peak analysis on two matching Atlas DPAT1 files. No image data is exported."""
from pathlib import Path
import argparse
import json
import struct
import zlib
from hashlib import sha256

import numpy as np


def read(path):
    buf = path.read_bytes()
    if buf[:5] != b'DPAT1' or sha256(buf[:-32]).digest() != buf[-32:]:
        raise ValueError('Damaged record')
    n,m,l = struct.unpack_from('>III',buf,5)
    if len(buf) != 49+n+m+l:
        raise ValueError('Length mismatch')
    meta = json.loads(buf[17:17+n])
    if meta['site']!='situ' or meta['kind']!='ffn-peak' or meta['shape']!=[42,8192]:
        raise ValueError('Expected a MOSS SITU peak capture')
    arr = np.frombuffer(zlib.decompress(buf[17+n:17+n+m]),dtype=[('value','<f2'),('location','<u4')])
    if not np.isfinite(arr['value']).all():
        raise ValueError('Nonfinite peak')
    return meta,arr.reshape(meta['shape'])


def compare(a,b,tokens):
    x,y = a['location'],b['location']
    u,v = a['value'].astype(float),b['value'].astype(float)
    return dict(n=int(x.size),changed_peak=int((u!=v).sum()),moved_token=int((x%tokens!=y%tokens).sum()),
                changed_step=int((x//(tokens*2)!=y//(tokens*2)).sum()),
                changed_branch=int((x//tokens%2!=y//tokens%2).sum()),changed_sign=int((u*v<0).sum()),
                mean_absolute_peak_before=float(abs(u).mean()),mean_absolute_peak_after=float(abs(v).mean()),
                mean_absolute_magnitude_gap=float(abs(abs(u)-abs(v)).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    args = parser.parse_args()
    (p,a),(q,b) = read(args.before),read(args.after)
    for lhs,rhs,keys in [(p,q,['grid','width','height','prompt','negative_prompt','seed','variant','skip_negative']),
                          (p['settings'],q['settings'],['steps','guidance','model','sampler','adapters'])]:
        for key in keys:
            if lhs[key]!=rhs[key]:
                raise ValueError('Unmatched '+key)
    tokens = int(np.prod(p['grid']))
    if max(a['location'].max(),b['location'].max()) >= 2*tokens*p['settings']['steps']:
        raise ValueError('Token index outside trace')
    print(json.dumps(dict(peaks=compare(a,b,tokens),by_block=[
        dict(block=i,**compare(x,y,tokens)) for i,(x,y) in enumerate(zip(a,b,strict=True))]),indent=2))


if __name__=='__main__':
    main()
