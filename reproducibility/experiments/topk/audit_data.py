"""Audit numeric data; never import or execute downloaded author code."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


class NumericArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
            ('numpy._core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
            ('numpy', 'ndarray'): np.ndarray,
            ('numpy', 'dtype'): np.dtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f'Forbidden global: {module}.{name}')
        return allowed[(module, name)]

    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent objects forbidden')


def numeric_pickle(path):
    manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf8'))
    rel = path.relative_to(ROOT / 'data/stockmixer').as_posix()
    expected = next(x for x in manifest['stockmixer_files'] if x['path'] == rel)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected['sha256']:
        raise ValueError(f'Data hash mismatch: {path}')
    import io
    value = NumericArrayUnpickler(io.BytesIO(raw)).load()
    if type(value) is not np.ndarray or value.dtype.kind not in 'fiu':
        raise ValueError('Only numeric ndarray accepted')
    return value


def load_market(name):
    folder = ROOT / 'data/stockmixer/dataset' / name
    if name == 'NASDAQ':
        prices = numeric_pickle(folder / 'price_data.pkl').astype(float).T
        mask = numeric_pickle(folder / 'mask_data.pkl').T.astype(bool)
        gt = numeric_pickle(folder / 'gt_data.pkl').T
        valid = mask & np.isfinite(prices) & (prices > 0)
        calculated = prices[1:] / prices[:-1] - 1
        pairs = valid[1:] & valid[:-1]
        error = np.abs(calculated[pairs] - gt[1:][pairs])
        label_audit = {'gt_comparison_max_abs_error': float(error.max()),
                       'gt_comparison_median_abs_error': float(np.median(error))}
        offset, boundaries = 0, (756, 1008)
    elif name == 'SP500':
        raw_path = folder / 'SP500.npy'
        manifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf8'))
        expected = next(x for x in manifest['stockmixer_files'] if x['path'] == 'dataset/SP500/SP500.npy')
        if hashlib.sha256(raw_path.read_bytes()).hexdigest() != expected['sha256']:
            raise ValueError('SP500 hash mismatch')
        data = np.load(raw_path, allow_pickle=False)
        prices = data[:, 915:, -1].T.astype(float)
        valid = np.isfinite(prices) & (prices > 0)
        offset, boundaries = 915, (1006, 1259)
        label_audit = {}
    else:
        raise ValueError(name)
    audit = {'market': name, 'time_steps': len(prices), 'assets': prices.shape[1],
             'source_offset': offset, 'train_boundary': boundaries[0],
             'test_boundary': boundaries[1], 'invalid_price_fraction': float(1-valid.mean()),
             'invalid_assets_by_day_max': int((~valid).sum(axis=1).max()),
             'calendar': 'Index only; exact dates and ticker mapping are not verified.',
             'features': 'Close-price ratios only; no globally normalized absolute levels.',
             **label_audit}
    return prices, valid, boundaries, audit


if __name__ == '__main__':
    out = ROOT / 'experiments/topk/results'
    out.mkdir(parents=True, exist_ok=True)
    results = [load_market(m)[3] for m in ['NASDAQ', 'SP500']]
    (out / 'data_audit.json').write_text(json.dumps(results, indent=2), encoding='utf8')
    print(json.dumps(results, indent=2))
