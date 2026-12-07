"""actual SAM2.1 Inference,read only train/dev;probe Do not tune parameters,Do not run the final test."""
import argparse
import sys
from pathlib import Path
import torch
sys.path.insert(0, '/home/ubuntu/P3_code')
from p3_data import load_manifest, write_json, pilot_training_rows, write_csv
from p3_sam import cache_sam_crops

parser = argparse.ArgumentParser()
parser.add_argument('--probe', action='store_true')
parser.add_argument('--pilot', action='store_true')
args = parser.parse_args()
ROOT = Path('/home/ubuntu/P3_real_run')
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
rows = load_manifest(ROOT / 'split_manifest.csv', '/home/ubuntu/tomato_data')
holdouts = {r['image_sha256'] for r in rows if r['split'] in {'dev', 'test'}}
used = [r for r in rows if r['split'] == 'dev' or
        (r['split'] == 'train' and r['image_sha256'] not in holdouts)]
if args.probe:
    selected = []
    for k in range(3):
        group = sorted((r for r in used if r['split'] == 'train' and r['label_id'] == k),
                       key=lambda r: r['image_id'])
        selected.extend(group[:3])
elif args.pilot:
    train_rows = pilot_training_rows(used, per_class=100, seed=539)
    dev_rows = [r for r in used if r['split'] == 'dev']
    selected = train_rows + dev_rows
    write_csv(ROOT / 'pilot_train_manifest.csv', train_rows)
    write_csv(ROOT / 'pilot_dev_manifest.csv', dev_rows)
else:
    selected = used
print('REAL SAM inference:', len(selected), 'images, CPU threads=', torch.get_num_threads(), flush=True)
info = cache_sam_crops(selected, ROOT / 'sam_crop_cache', device='cpu', pad=.10)
name = 'sam_probe.json' if args.probe else 'sam_pilot_cache.json' if args.pilot else 'sam_full_cache.json'
write_json(ROOT / name, info)
print('REAL SAM cache result:', info, flush=True)
if args.probe:
    seconds = max(0, info['total_runtime_seconds'] - info['model_load_runtime_seconds']) / len(selected)
    estimate_minutes = seconds * len(used) / 60
    print('Measured non-load seconds/image:', seconds, flush=True)
    print('Projected full train/dev minutes (rough estimate):', estimate_minutes, flush=True)
