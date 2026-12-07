"""P3 Data preparation:Compatible P1 Initial split,Support formal physical leaf grouping."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

CLASS_NAMES = ['healthy', 'early_blight', 'late_blight']
PV_CLASSES = {
    'Tomato___healthy': 'healthy',
    'Tomato___Early_blight': 'early_blight',
    'Tomato___Late_blight': 'late_blight',
}
CSV_FIELDS = ['image_id', 'image_path', 'label_id', 'split', 'leaf_id', 'image_sha256']


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows, fields=CSV_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def safe_image_id(value):
    p = PurePosixPath(str(value).replace('\\', '/'))
    if p.is_absolute() or '..' in p.parts or not p.parts or ':' in p.parts[0]:
        raise ValueError(f'Invalid image_id: {value}')
    return p.as_posix()


def prepare_plantvillage(data_root, download_if_missing=True):
    """reuse directly if all three local file types already exist;Otherwise, according to P1 from official sources data.zip extract only RGB."""
    root = Path(data_root).expanduser().resolve()
    marker = root / '_extraction_complete.json'
    all_populated = all((root / name).exists() and any((root / name).iterdir())
                        for name in CLASS_NAMES)
    if marker.exists():
        return root
    if all_populated:
        print('use the existing three class folders;Please confirm they contain the complete set of P1 Data,Rather than a small-sample directory.')
        return root
    if not download_if_missing:
        raise FileNotFoundError('Could not find complete local data for all three classes,Please set DATA_ROOT or allow downloads.')
    from huggingface_hub import hf_hub_download
    print('Download PlantVillage data.zip(Approximately 2.2 GB,needed only the first time)…')
    archive = hf_hub_download(repo_id='mohanty/PlantVillage', filename='data.zip', repo_type='dataset')
    root.mkdir(parents=True, exist_ok=True)
    seen = {}
    counts = Counter()
    with ZipFile(archive) as z:
        for member in z.namelist():
            parts = member.split('/')
            if 'color' not in parts:
                continue
            i = parts.index('color')
            if i + 2 >= len(parts) or parts[i + 1] not in PV_CLASSES:
                continue
            filename = parts[-1]
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            name = PV_CLASSES[parts[i + 1]]
            image_id = safe_image_id(f'{name}/{filename}')
            if image_id in seen:
                raise ValueError(f'ZIP Has files with duplicate names,Stop to avoid overwriting: {image_id}')
            seen[image_id] = member
            dst = root / image_id
            dst.parent.mkdir(parents=True, exist_ok=True)
            # use only items filtered through an allowlist basename,does not execute extractall.
            dst.write_bytes(z.read(member))
            counts[name] += 1
    if any(counts[name] == 0 for name in CLASS_NAMES):
        raise RuntimeError(f'Category extraction is empty,Please check the official source ZIP layout: {dict(counts)}')
    write_json(marker, {'source': 'mohanty/PlantVillage:data.zip', 'counts': dict(counts)})
    print('Extraction complete:', dict(counts))
    return root


def enumerate_images(data_root):
    root = Path(data_root).resolve()
    rows = []
    # Order and P1 same:healthy, early_blight, late_blight,Sort by filename within each directory.
    for label_id, name in enumerate(CLASS_NAMES):
        folder = root / name
        if not folder.exists():
            raise FileNotFoundError(folder)
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png'):
                rows.append({'image_id': f'{name}/{p.name}', 'image_path': str(p),
                             'label_id': label_id, 'split': '', 'leaf_id': '',
                             'image_sha256': sha256_file(p)})
    if not rows or any(not any(r['label_id'] == k for r in rows) for k in range(3)):
        raise ValueError('All three classes must contain images.')
    return rows


def manifest_fingerprint(rows):
    values = [(r['image_id'], int(r['label_id']), r['split'], r.get('leaf_id', ''),
               r.get('image_sha256', '')) for r in rows]
    return hashlib.sha256(json.dumps(sorted(values), ensure_ascii=False).encode()).hexdigest()


def audit_split(rows):
    seen = set()
    leaf_splits = defaultdict(set)
    hash_splits = defaultdict(set)
    counts = {split: [0, 0, 0] for split in ('train', 'dev', 'test')}
    for r in rows:
        image_id = safe_image_id(r['image_id'])
        if image_id in seen:
            raise ValueError(f'Duplicate image_id: {image_id}')
        seen.add(image_id)
        label_id = int(r['label_id'])
        if label_id not in range(3) or r['split'] not in counts:
            raise ValueError(f'Invalid label/Partition: {r}')
        if not Path(r['image_path']).is_file():
            raise FileNotFoundError(r['image_path'])
        counts[r['split']][label_id] += 1
        if r.get('leaf_id'):
            leaf_splits[r['leaf_id']].add(r['split'])
        if r.get('image_sha256'):
            hash_splits[r['image_sha256']].add(r['split'])
    if any(min(v) == 0 for v in counts.values()):
        raise ValueError('Each partition must include all three classes;Please check manifest.')
    leaf_overlap = [k for k, v in leaf_splits.items() if len(v) > 1]
    if leaf_overlap:
        raise ValueError(f'Same leaf_id Across partitions,Must be corrected: {leaf_overlap[:5]}')
    duplicates = [k for k, v in hash_splits.items() if len(v) > 1]
    return {'counts_by_class': {s: dict(zip(CLASS_NAMES, v)) for s, v in counts.items()},
            'counts': {s: sum(v) for s, v in counts.items()},
            'all_images_have_leaf_id': all(bool(r.get('leaf_id')) for r in rows),
            'cross_split_exact_duplicate_hashes': duplicates,
            'manifest_sha256': manifest_fingerprint(rows)}


def load_manifest(csv_path, data_root):
    root = Path(data_root).resolve()
    with Path(csv_path).open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['image_id'] = safe_image_id(r['image_id'])
        r['image_path'] = str(root / r['image_id'])
        r['label_id'] = int(r['label_id'])
        r['leaf_id'] = r.get('leaf_id', '').strip()
        # Each time a file is actually read,Avoid stale manifest Silently accept content changes.
        actual = sha256_file(r['image_path'])
        if r.get('image_sha256') and actual != r['image_sha256']:
            raise ValueError(f'Image content changed: {r["image_id"]}')
        r['image_sha256'] = actual
    audit_split(rows)
    return rows


def build_or_load_split(data_root, manifest_path, seed=539, shared_manifest=None,
                        leaf_metadata=None, leaf_id_source=''):
    """Reuse the saved one first manifest;Official grouped Mode requiring team verification leaf ID CSV.

    leaf_metadata Format image_id,leaf_id;Source description cannot be empty,cannot treat a filename as a physical leaf ID.
    shared_manifest Format image_id,label_id,split,leaf_id Optional;image_id relative DATA_ROOT.
    """
    from sklearn.model_selection import train_test_split
    dest = Path(manifest_path)
    meta_path = dest.with_suffix('.meta.json')
    if dest.exists():
        if shared_manifest and Path(shared_manifest).resolve() != dest.resolve():
            raise ValueError('already exists manifest,does not switch automatically.New split Please use a new working directory.')
        rows = load_manifest(dest, data_root)
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta.update(audit_split(rows))
        # Without a source declaration legacy manifest cannot be automatically upgraded to a formal grouping.
        meta['physical_leaf_grouping_verified'] = bool(
            meta.get('physical_leaf_grouping_verified') and meta['all_images_have_leaf_id'])
        if not meta['physical_leaf_grouping_verified']:
            warnings.warn('PRELIMINARY: This split has not yet been verified physical leaf grouping.')
        if meta['cross_split_exact_duplicate_hashes']:
            warnings.warn('Found byte-for-byte identical images across partitions;do not run the formal final test before correction.')
        write_json(meta_path, meta)
        return rows, meta

    if shared_manifest:
        rows = load_manifest(shared_manifest, data_root)
        verified = all(r.get('leaf_id') for r in rows) and bool(leaf_id_source.strip())
        method = 'team_shared_manifest'
    else:
        rows = enumerate_images(data_root)
        if leaf_metadata:
            if not leaf_id_source.strip():
                raise ValueError('Please fill in leaf_id_source,Describe the physical leaf ID verified source of.')
            with Path(leaf_metadata).open(newline='', encoding='utf-8-sig') as f:
                leaf_rows = list(csv.DictReader(f))
            mapping = {}
            for r in leaf_rows:
                image_id = safe_image_id(r['image_id'])
                if image_id in mapping or not r['leaf_id'].strip():
                    raise ValueError('leaf metadata Repetition is not allowed image_id or empty leaf_id.')
                mapping[image_id] = r['leaf_id'].strip()
            groups = defaultdict(list)
            for r in rows:
                if r['image_id'] not in mapping:
                    raise ValueError(f'Missing verification leaf_id: {r["image_id"]}')
                r['leaf_id'] = mapping[r['image_id']]
                groups[r['leaf_id']].append(r)
            if any(len({r['label_id'] for r in group}) != 1 for group in groups.values()):
                raise ValueError('Same leaf_id Has multiple labels;Please verify the grouping and annotations.')
            units = sorted(groups)
            strata = [CLASS_NAMES[groups[x][0]['label_id']] for x in units]
            train_ids, rem_ids, _, rem_y = train_test_split(
                units, strata, test_size=.30, random_state=seed, stratify=strata)
            dev_ids, test_ids = train_test_split(
                rem_ids, test_size=.50, random_state=seed, stratify=rem_y)
            assignment = {x: s for s, ids in [('train', train_ids), ('dev', dev_ids),
                                              ('test', test_ids)] for x in ids}
            for r in rows:
                r['split'] = assignment[r['leaf_id']]
            method, verified = 'stratified_physical_leaf_groups', True
        else:
            strata = [CLASS_NAMES[r['label_id']] for r in rows]
            train_rows, rem_rows, _, rem_y = train_test_split(
                rows, strata, test_size=.30, random_state=seed, stratify=strata)
            dev_rows, test_rows = train_test_split(
                rem_rows, test_size=.50, random_state=seed, stratify=rem_y)
            for split, subset in [('train', train_rows), ('dev', dev_rows), ('test', test_rows)]:
                for r in subset:
                    r['split'] = split
            method, verified = 'p1_compatible_stratified_image_split_PRELIMINARY', False
    audit = audit_split(rows)
    meta = {'seed': seed, 'target_ratios': {'train': .70, 'dev': .15, 'test': .15},
            'method': method, 'physical_leaf_grouping_verified': verified,
            'leaf_id_source': leaf_id_source, 'class_names': CLASS_NAMES,
            'notes': 'Grouped splits target ratios over leaf groups; image counts may differ.', **audit}
    write_csv(dest, rows)
    write_json(meta_path, meta)
    if not verified:
        warnings.warn('PRELIMINARY: P1 image-level split reused; physical-leaf grouping is unverified.')
    if audit['cross_split_exact_duplicate_hashes']:
        warnings.warn('Found identical images across partitions;do not run the formal final test before correction.')
    print('Split counts:', audit['counts'])
    return rows, meta


def pilot_training_rows(rows, per_class=100, seed=539):
    """Only downsample the training set,does not extract/View the final test set."""
    source = [r for r in rows if r['split'] == 'train']
    rng = random.Random(seed)
    selected = []
    for k in range(3):
        group = sorted((r for r in source if r['label_id'] == k), key=lambda r: r['image_id'])
        selected.extend(rng.sample(group, min(per_class, len(group))))
    return sorted(selected, key=lambda r: r['image_id'])


def require_clean_final_split(meta):
    if not meta.get('physical_leaf_grouping_verified'):
        raise RuntimeError('Final evaluation is not unlocked:Verify first leaf IDs,Create the official shared group manifest.')
    if meta.get('cross_split_exact_duplicate_hashes'):
        raise RuntimeError('Final evaluation is not unlocked:exactly identical images exist across splits.')


def check_diagnostic_overlap(rows, diagnostic_csv, audit_note):
    """Diagnostic list image_id relative to the three types DATA_ROOT;The team must include all diagnostic images that were viewed."""
    if not audit_note.strip() or not Path(diagnostic_csv).is_file():
        raise RuntimeError('Must provide P2 PlantVillage Only the diagnostic source image list and audit notes can be used for the official final test.')
    with Path(diagnostic_csv).open(newline='', encoding='utf-8-sig') as f:
        diagnostic = list(csv.DictReader(f))
    if not diagnostic or 'image_id' not in diagnostic[0]:
        raise ValueError('Diagnostics CSV Must have image_id,and must not be empty.')
    by_id = {r['image_id']: r for r in rows}
    ids = {safe_image_id(r['image_id']) for r in diagnostic}
    missing = ids - set(by_id)
    if missing:
        raise ValueError(f'Diagnostics image_id and share manifest Cannot match: {sorted(missing)[:5]}')
    hashes = {by_id[k]['image_sha256'] for k in ids}
    contaminated = [r['image_id'] for r in rows if r['split'] == 'test'
                    and (r['image_id'] in ids or r['image_sha256'] in hashes)]
    if contaminated:
        raise RuntimeError('P2 diagnosed images and test Overlap;Please have the team first create a new clean shared holdout set: '
                           + str(contaminated[:5]))
    return {'diagnostic_n': len(ids), 'test_overlap_n': 0, 'audit_note': audit_note}


def write_protocol_lock(lock_path, payload):
    """Frozen evaluation configuration.already exists lock Rewriting is not allowed;the same configuration can be reused."""
    path = Path(lock_path)
    normalized = json.loads(json.dumps(payload, sort_keys=True))
    if path.exists():
        old = json.loads(path.read_text())
        if old != normalized:
            raise RuntimeError('This directory already contains a different final protocol lock,cannot overwrite.')
    else:
        write_json(path, normalized)


def plantdoc_test_rows(plantdoc_root, exclusion_csv, audit_note):
    """Read only the samples provided by the team and excluding those that completed diagnostic screening PlantDoc test,Never download or filter automatically."""
    root = Path(plantdoc_root).resolve()
    if not audit_note.strip():
        raise ValueError('Must provide the external set label mapping/audit note for diagnostic-sample exclusions.')
    if not Path(exclusion_csv).is_file():
        raise FileNotFoundError('Required P2 Provide diagnostic exclusion CSV;cannot treat a debugged image as untouched test.')
    with Path(exclusion_csv).open(newline='', encoding='utf-8-sig') as f:
        exclusions = list(csv.DictReader(f))
    if not exclusions or 'image_id' not in exclusions[0]:
        raise ValueError('exclusion CSV Must list P2 inspected images:image_id,May additionally have image_sha256.')
    exclude_ids = {safe_image_id(r['image_id']) for r in exclusions}
    exclude_hashes = {r.get('image_sha256', '') for r in exclusions if r.get('image_sha256')}
    for image_id in exclude_ids:
        path = root / image_id
        if not path.is_file():
            raise FileNotFoundError(f'Diagnostic list path does not exist,stop to avoid missing exclusions: {image_id}')
        exclude_hashes.add(sha256_file(path))
    folders = {'Tomato leaf': 0, 'Tomato Early blight leaf': 1, 'Tomato leaf late blight': 2}
    rows = []
    for name, k in folders.items():
        folder = root / 'test' / name
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for p in sorted(folder.iterdir()):
            if not p.is_file() or p.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                continue
            image_id = p.relative_to(root).as_posix()
            digest = sha256_file(p)
            if image_id in exclude_ids or digest in exclude_hashes:
                continue
            rows.append({'image_id': image_id, 'image_path': str(p), 'label_id': k,
                         'split': 'external_test', 'leaf_id': '', 'image_sha256': digest})
    counts = Counter(r['label_id'] for r in rows)
    if any(counts[k] == 0 for k in range(3)):
        raise ValueError('Fewer than three classes remain after excluding diagnostic samples,cannot report three classes external macro-F1.')
    return rows
