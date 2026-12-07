"""Parallelize only remaining real SAM crops; preserve P2 geometry and source IDs.

Each worker owns a separate cache directory, uses 2 CPU threads and the exact
same frozen model/settings. The main cache is atomically merged after success
and fully revalidated by the original cache_sam_crops implementation.
"""
from pathlib import Path
import csv
import json
import os
import sys
import time
import shutil
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0, '/home/ubuntu/P3_code')
from p3_data import write_json
from p3_sam import cache_sam_crops, _read_manifest, _cache_lock, _sha256, _safe_destination, _save_manifest

ROOT = Path('/home/ubuntu/P3_real_run')
MASTER = ROOT / 'sam_crop_cache'
WORKERS_ROOT = ROOT / 'sam_parallel_shards'


def infer_worker(index, rows):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    directory = WORKERS_ROOT / f'worker_{index}'
    print(f'PARALLEL worker {index}: {len(rows)} real images, CPU threads=2', flush=True)
    info = cache_sam_crops(rows, directory, device='cpu', pad=.10)
    write_json(WORKERS_ROOT / f'worker_{index}_result.json', info)
    print(f'PARALLEL worker {index} completed: {info["processed"]} generated, {info["reused"]} reused', flush=True)
    return index, info


def main():
    started = time.perf_counter()
    selected = []
    for name in ['pilot_train_manifest.csv', 'pilot_dev_manifest.csv']:
        with (ROOT / name).open(newline='', encoding='utf-8') as handle:
            group = list(csv.DictReader(handle))
        for row in group:
            row['label_id'] = int(row['label_id'])
        selected.extend(group)
    selected = sorted(selected, key=lambda r: r['image_id'])
    assert len(selected) == 975 and len({r['image_id'] for r in selected}) == 975
    envelope = json.loads((MASTER / 'settings.json').read_text(encoding='utf-8'))
    settings_hash = envelope['settings_sha256']
    pending = []
    # Hold the master advisory lock throughout the batch; workers write only to
    # distinct shard directories. The previous single writer must have stopped.
    with _cache_lock(MASTER):
        records = _read_manifest(MASTER / 'crop_manifest.csv', settings_hash, MASTER, False)
        for row in selected:
            image_id = row['image_id']
            source = Path(row['image_path'])
            assert _sha256(source) == row['image_sha256'], f'Source changed: {image_id}'
            saved = records.get(image_id)
            crop = _safe_destination(MASTER, image_id)
            valid = (saved is not None and saved['source_sha256'] == row['image_sha256']
                     and saved['settings_sha256'] == settings_hash and crop.is_file()
                     and _sha256(crop) == saved['crop_sha256'])
            if valid:
                assert saved['split'] == row['split'] and int(saved['label_id']) == row['label_id']
            else:
                pending.append(row)
        chunks = [pending[i::3] for i in range(3)]
        WORKERS_ROOT.mkdir(parents=True, exist_ok=True)
        write_json(ROOT / 'sam_parallel_plan.json', {
            'requested':975, 'already_valid':len(selected)-len(pending),
            'remaining':len(pending), 'workers':3, 'cpu_threads_per_worker':2,
            'algorithm_changed':False, 'settings_sha256':settings_hash,
            'worker_ids':[[r['image_id'] for r in chunk] for chunk in chunks]})
        print(f'REAL parallel SAM: {len(selected)-len(pending)} already valid; {len(pending)} remaining; 3 workers x 2 CPU threads', flush=True)
        results = []
        if pending:
            with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
                futures = [pool.submit(infer_worker, i, chunk) for i, chunk in enumerate(chunks) if chunk]
                for future in as_completed(futures):
                    results.append(future.result())
            for index, info in results:
                shard = WORKERS_ROOT / f'worker_{index}'
                assert info['settings_sha256'] == settings_hash, 'Worker settings differ from master'
                worker_records = _read_manifest(shard / 'crop_manifest.csv', settings_hash, shard, False)
                for row in chunks[index]:
                    image_id = row['image_id']
                    record = worker_records[image_id]
                    assert record['source_sha256'] == row['image_sha256']
                    assert record['split'] == row['split'] and int(record['label_id']) == row['label_id']
                    source_crop = _safe_destination(shard, image_id)
                    assert _sha256(source_crop) == record['crop_sha256']
                    destination = _safe_destination(MASTER, image_id)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    temporary = destination.with_name(destination.name + '.parallel.tmp')
                    shutil.copyfile(source_crop, temporary)
                    assert _sha256(temporary) == record['crop_sha256']
                    os.replace(temporary, destination)
                    records[image_id] = record
            _save_manifest(MASTER / 'crop_manifest.csv', records)
    # Revalidate the completed main cache through the original implementation.
    # This call must reuse every requested image, with no new inference.
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    validation = cache_sam_crops(selected, MASTER, device='cpu', pad=.10)
    assert validation['processed'] == 0 and validation['reused'] == 975
    validation.update({
        'inference_strategy':'three independent workers, two CPU threads each; identical frozen SAM settings',
        'already_valid_before_parallel':len(selected)-len(pending),
        'newly_generated_in_parallel':sum(info['processed'] for _, info in results),
        'parallel_worker_results':[{'worker':index, **info} for index,info in sorted(results)],
        'parallel_stage_wall_seconds':time.perf_counter()-started,
        'runtime_note':'total_runtime_seconds/model_load_runtime_seconds describe final cache validation only; worker results and per-image manifest contain actual SAM inference runtimes. Earlier sequential crops are preserved.'})
    write_json(ROOT / 'sam_pilot_cache.json', validation)
    print('REAL pilot SAM cache COMPLETE and all 975 source/crop hashes validated.', flush=True)
    print(json.dumps(validation, indent=2), flush=True)


if __name__ == '__main__':
    main()
