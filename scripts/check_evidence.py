"""Check the published crop data, aggregate peak counts and create error maps."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / 'research/moss'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Render numeric difference maps')
    args = parser.parse_args()
    data = json.loads((ROOT / 'measurements.json').read_text())
    for side in ['before','after']:
        assert data['raw']['timing'][side]['rgb_sha256'] == data['raw_repeat']['timing'][side]['rgb_sha256']
    for name in ['raw', 'ema', 'stack']:
        record = data[name]
        rect = record['window']
        a,b = (np.asarray(Image.open(ROOT / f'{name}-{s}.png'), dtype=np.int16)
               for s in ['before','after'])
        assert a.shape == b.shape == (rect['width'], rect['width'], 3)
        d = np.abs(a-b)
        assert abs(d.mean()-rect['mae']) < 1e-10
        assert d.max() == rect['max_channel']
        assert np.count_nonzero(d.max(axis=2)) == rect['changed_pixels']
        # A scalar heat map. Same fixed vertical scale for all three measurements.
        path = ROOT/f'{name}-difference.png'
        values = np.minimum(255, d.max(axis=2)*16).astype(np.uint8)
        if args.write:
            Image.fromarray(values).save(path)
        assert np.array_equal(np.asarray(Image.open(path)),values)
        print(name, 'crop mean absolute error', round(d.mean(),4))
    rows, total = data['stack']['by_block'], data['stack']['peaks']
    assert [r['block'] for r in rows] == list(range(42))
    assert all(r['n']==8192 for r in rows)
    for key,value in total.items():
        if key.startswith('mean_'):
            assert abs(sum(r[key]*r['n'] for r in rows)/total['n'] - value) < 1e-10
        else:
            assert sum(r[key] for r in rows)==value, key
    print('Peak counts and Raw RGB repeat hashes agree.')


if __name__ == '__main__':
    main()
