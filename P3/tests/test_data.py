"""synthetic files for engineering tests only,must not be treated as a project result."""
import csv
import json
from pathlib import Path

import pytest
from PIL import Image
from sklearn.model_selection import train_test_split

from p3_data import (CLASS_NAMES, build_or_load_split, enumerate_images, audit_split,
                     pilot_training_rows, require_clean_final_split, load_manifest,
                     write_protocol_lock, plantdoc_test_rows)


def make_fixture(root, per_class=40):
    for k, name in enumerate(CLASS_NAMES):
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            # Distinct identifiable file contents,Only for testing the path,Hash and split Logic.
            Image.new('RGB', (12, 12), (k * 70, i * 5, (i + k) % 255)).save(folder / f'{i:03}.png')


def test_p1_compatible_split_and_reload(tmp_path):
    data = tmp_path / 'data'
    make_fixture(data)
    initial = enumerate_images(data)
    strata = [CLASS_NAMES[r['label_id']] for r in initial]
    train, rest, _, ry = train_test_split(initial, strata, test_size=.30,
                                         random_state=539, stratify=strata)
    dev, test = train_test_split(rest, test_size=.50, random_state=539, stratify=ry)
    expected = {r['image_id']: s for s, rows in [('train', train), ('dev', dev), ('test', test)]
                for r in rows}
    manifest = tmp_path / 'split.csv'
    with pytest.warns(UserWarning, match='PRELIMINARY'):
        rows, meta = build_or_load_split(data, manifest)
    assert {r['image_id']: r['split'] for r in rows} == expected
    assert meta['counts'] == {'train': 84, 'dev': 18, 'test': 18}
    assert not meta['physical_leaf_grouping_verified']
    with pytest.warns(UserWarning):
        again, same = build_or_load_split(data, manifest)
    assert same['manifest_sha256'] == meta['manifest_sha256']
    assert len(again) == 120
    with pytest.raises(RuntimeError):
        require_clean_final_split(meta)
    pilot = pilot_training_rows(rows, per_class=3)
    assert len(pilot) == 9 and all(r['split'] == 'train' for r in pilot)


def test_verified_leaf_group_split(tmp_path):
    data = tmp_path / 'data'
    make_fixture(data)
    leaf_csv = tmp_path / 'leaves.csv'
    with leaf_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image_id', 'leaf_id'])
        w.writeheader()
        for k, name in enumerate(CLASS_NAMES):
            for i in range(40):
                w.writerow({'image_id': f'{name}/{i:03}.png', 'leaf_id': f'fixture_{k}_{i // 2}'})
    rows, meta = build_or_load_split(data, tmp_path / 'group.csv', leaf_metadata=leaf_csv,
                                     leaf_id_source='ENGINEERING FIXTURE ONLY')
    assert meta['physical_leaf_grouping_verified']
    assignments = {}
    for r in rows:
        assignments.setdefault(r['leaf_id'], set()).add(r['split'])
    assert all(len(v) == 1 for v in assignments.values())
    require_clean_final_split(meta)


def test_grouping_requires_provenance(tmp_path):
    data = tmp_path / 'data'
    make_fixture(data)
    csv_path = tmp_path / 'dummy.csv'
    with pytest.raises(ValueError, match='leaf_id_source'):
        build_or_load_split(data, tmp_path / 'm.csv', leaf_metadata=csv_path)


def test_manifest_rejects_changes_and_path_traversal(tmp_path):
    data = tmp_path / 'data'
    make_fixture(data)
    with pytest.warns(UserWarning):
        rows, _ = build_or_load_split(data, tmp_path / 'm.csv')
    Image.new('RGB', (12, 12), (1, 2, 3)).save(data / rows[0]['image_id'])
    with pytest.raises(ValueError, match='content changed'):
        load_manifest(tmp_path / 'm.csv', data)
    bad = tmp_path / 'bad.csv'
    bad.write_text('image_id,label_id,split\n../outside.png,0,train\n')
    with pytest.raises(ValueError, match='Invalid'):
        load_manifest(bad, data)


def test_protocol_lock_cannot_be_changed(tmp_path):
    path = tmp_path / 'lock.json'
    payload = {'checkpoint': 'fixture_sha', 'threshold': .9}
    write_protocol_lock(path, payload)
    write_protocol_lock(path, payload)
    with pytest.raises(RuntimeError, match='cannot overwrite'):
        write_protocol_lock(path, {'checkpoint': 'different'})


def test_duplicate_audit_blocks_final(tmp_path):
    data = tmp_path / 'data'
    make_fixture(data)
    with pytest.warns(UserWarning):
        rows, meta = build_or_load_split(data, tmp_path / 'm.csv')
    src = next(r for r in rows if r['split'] == 'train')
    dst = next(r for r in rows if r['split'] == 'dev')
    dst['image_sha256'] = src['image_sha256']
    audit = audit_split(rows)
    assert audit['cross_split_exact_duplicate_hashes']
    with pytest.raises(RuntimeError, match='exactly identical'):
        require_clean_final_split({**audit, 'physical_leaf_grouping_verified': True})


def test_plantdoc_requires_exclusions_and_filters_hashes(tmp_path):
    root = tmp_path / 'pd'
    names = ['Tomato leaf', 'Tomato Early blight leaf', 'Tomato leaf late blight']
    for k, name in enumerate(names):
        folder = root / 'test' / name
        folder.mkdir(parents=True)
        for i in range(3):
            Image.new('RGB', (12, 12), (k * 70, i * 80, 40)).save(folder / f'{i}.png')
    exclusion = tmp_path / 'excluded.csv'
    exclusion.write_text('image_id\ntest/Tomato leaf/0.png\n')
    rows = plantdoc_test_rows(root, exclusion, 'ENGINEERING FIXTURE label mapping checked')
    assert len(rows) == 8
    assert all(r['split'] == 'external_test' for r in rows)
    assert not any(r['image_id'] == 'test/Tomato leaf/0.png' for r in rows)
    with pytest.raises(ValueError, match='audit note'):
        plantdoc_test_rows(root, exclusion, '')
