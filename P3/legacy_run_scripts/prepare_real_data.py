"""Download the real PlantVillage Three-class color images;Do not train or evaluate the final model test."""
from pathlib import Path
import sys
import time
sys.path.insert(0, '/home/ubuntu/P3_code')
from p3_data import prepare_plantvillage, build_or_load_split, write_json

ROOT = Path('/home/ubuntu/P3_real_run')
ROOT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print('Starting REAL PlantVillage preparation', flush=True)
data_root = prepare_plantvillage('/home/ubuntu/tomato_data')
rows, meta = build_or_load_split(data_root, ROOT / 'split_manifest.csv', seed=539)
write_json(ROOT / 'real_data_preparation.json', {
    'data_root': str(data_root), 'split_meta': meta,
    'elapsed_seconds': time.time() - t0,
    'source': 'mohanty/PlantVillage:data.zip',
    'synthetic_data_used': False,
    'final_test_evaluated': False,
})
print('REAL data ready:', meta['counts'], flush=True)
print('Split method:', meta['method'], flush=True)
