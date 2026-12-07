"""engineering tests use synthetic images/Lightweight surrogate model;is not a course experiment,Do not output to the deliverables."""
from pathlib import Path
import csv
import json
import sys
import types

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

import p3_training as t
import p3_sam as s


torch.set_num_threads(1)


class TinyMobile(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, stride=4, padding=1),
                                      *[nn.Identity() for _ in range(17)],
                                      nn.Conv2d(4, 4, 1))
        self.last_channel = 4
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(4, 3))
    def forward(self, x):
        x = self.features(x).mean((2, 3))
        return self.classifier(x)


@pytest.fixture
def rows(tmp_path):
    result = []
    for k, name in enumerate(t.CLASS_NAMES):
        folder = tmp_path / 'data' / name
        folder.mkdir(parents=True)
        for split, n in [('train', 4), ('dev', 2), ('test', 1)]:
            for i in range(n):
                path = folder / f'{split}_{i}.png'
                Image.new('RGB', (32, 32), (k * 80, i * 50, 100)).save(path)
                result.append({'image_id': f'{name}/{path.name}', 'image_path': str(path.resolve()),
                               'label_id': k, 'split': split, 'leaf_id': ''})
    return result


@pytest.fixture
def config():
    return {'head_epochs': 1, 'finetune_epochs': 1, 'batch_size': 6,
            'num_workers': 0, 'device': 'cpu', 'min_threshold_accepted': 2}


def test_actual_mobilenet_forward_and_phase_without_download():
    model = t._build_model(pretrained=False)
    assert model.classifier[1].out_features == 3
    cfg = t._normalize_config({'head_epochs': 1, 'finetune_epochs': 1})
    t._set_phase(model, 'head', cfg)
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    t._set_phase(model, 'finetune', cfg)
    assert any(p.requires_grad for p in model.features[14:].parameters())
    model.eval()
    with torch.inference_mode():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 3)


def test_train_resume_evaluate_and_outputs(rows, config, tmp_path, monkeypatch):
    monkeypatch.setattr(t, '_build_model', lambda pretrained: TinyMobile())
    train = [r for r in rows if r['split'] == 'train']
    dev = [r for r in rows if r['split'] == 'dev']
    run = tmp_path / 'run'
    summary = t.train_arm(train, dev, run, config, resume=True)
    assert summary['status'] == 'completed'
    assert summary['train_n'] == 12 and summary['dev_n'] == 6
    assert summary['epochs_completed'] == 2
    assert summary['arm'] == 'no_sam' and not summary['test_evaluated']
    assert sum(summary['metrics']['support'].values()) == 6
    assert len(summary['metrics']['confusion_matrix']) == 3
    for filename in ['best.pt', 'last.pt', 'history.csv', 'dev_metrics.json',
                     'dev_predictions.csv', 'confusion.png', 'history.png', 'summary.json']:
        assert (run / filename).stat().st_size > 0
    # After completion, restore read-only results,Do not rebuild the model/Download.
    old_builder = t._build_model
    monkeypatch.setattr(t, '_build_model', lambda pretrained: (_ for _ in ()).throw(AssertionError('no rebuild')))
    assert t.train_arm(train, dev, run, config, resume=True) == summary
    with pytest.raises(ValueError, match='Resume rejected'):
        t.train_arm(train, dev, run, {**config, 'head_lr': .002}, resume=True)
    monkeypatch.setattr(t, '_build_model', old_builder)
    result = t.evaluate_checkpoint(summary['checkpoint_path'], dev, tmp_path / 'eval', threshold=None)
    assert result['threshold_metrics']['coverage'] == 0
    assert result['threshold_metrics']['accepted_accuracy'] is None
    assert result['metrics']['n'] == 6
    with pytest.raises(FileExistsError):
        t.evaluate_checkpoint(summary['checkpoint_path'], dev, tmp_path / 'eval')
    # Even when using a low-level entry point,Training also rejects test/external_test.
    with pytest.raises(ValueError, match='Expected only train'):
        t.train_arm([r for r in rows if r['split'] == 'test'], dev, tmp_path / 'bad', config)


def test_interrupted_resume_reproduces_epoch_boundary(rows, config, tmp_path, monkeypatch):
    monkeypatch.setattr(t, '_build_model', lambda pretrained: TinyMobile())
    train = [r for r in rows if r['split'] == 'train']
    dev = [r for r in rows if r['split'] == 'dev']
    reference = t.train_arm(train, dev, tmp_path / 'reference', config)
    real_save = t._save_checkpoint
    raised = [False]
    def interrupted(path, checkpoint):
        if path.name == 'last.pt' and checkpoint.get('epoch') == 2 and not raised[0]:
            raised[0] = True
            raise RuntimeError('ENGINEERING simulated interruption')
        real_save(path, checkpoint)
    monkeypatch.setattr(t, '_save_checkpoint', interrupted)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        t.train_arm(train, dev, tmp_path / 'resumed', config)
    monkeypatch.setattr(t, '_save_checkpoint', real_save)
    resumed = t.train_arm(train, dev, tmp_path / 'resumed', config, resume=True)
    assert resumed['metrics'] == reference['metrics']
    a = t._load_checkpoint(reference['checkpoint_path'])['model_state_dict']
    b = t._load_checkpoint(resumed['checkpoint_path'])['model_state_dict']
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_threshold_ties_sample_floor_and_none():
    predictions = [dict(confidence=.9, label_id=0, predicted_id=0) for _ in range(8)]
    predictions += [dict(confidence=.9, label_id=1, predicted_id=0) for _ in range(2)]
    policy = t.select_threshold(predictions, min_accuracy=.9, min_accepted=2)
    assert policy['threshold'] is None  # Tied 10 images cannot be selected only when correct 8 image
    predictions = [dict(confidence=.95, label_id=0, predicted_id=0) for _ in range(2)]
    predictions += [dict(confidence=.6, label_id=1, predicted_id=0) for _ in range(8)]
    assert t.select_threshold(predictions, min_accuracy=.9, min_accepted=5)['threshold'] is None
    assert t.select_threshold(predictions, min_accuracy=.9, min_accepted=2)['threshold'] == .95
    assert t._applied_threshold(predictions, None)['accepted'] == 0


def test_lossless_sam_paths_and_matching_split_fingerprint(rows, config, tmp_path, monkeypatch):
    monkeypatch.setattr(t, '_build_model', lambda pretrained: TinyMobile())
    train = [r for r in rows if r['split'] == 'train']
    dev = [r for r in rows if r['split'] == 'dev']
    root = tmp_path / 'crops'
    for r in train + dev:
        path = root / (r['image_id'] + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(r['image_path']) as image:
            image.resize((224, 224)).save(path, format='PNG')
    baseline = t.train_arm(train, dev, tmp_path / 'no_sam', config)
    cropped = t.train_arm(train, dev, tmp_path / 'sam', config, arm='sam_crop', crop_root=root)
    assert cropped['sam_used']
    assert baseline['split_fingerprint'] == cropped['split_fingerprint']
    assert baseline['config'] == cropped['config']
    (root / (train[0]['image_id'] + '.png')).unlink()
    with pytest.raises(FileNotFoundError, match='Missing'):
        t.train_arm(train, dev, tmp_path / 'missing', config, arm='sam_crop', crop_root=root)


def test_external_folder_mapping_and_no_training(rows):
    r = dict(rows[0], image_id='test/Tomato leaf/example.png', split='external_test')
    normalized = t._normalize_rows([r])
    assert normalized[0]['label_id'] == 0
    with pytest.raises(ValueError, match='Expected only train'):
        t._normalize_rows([r], expected_split='train')
    with pytest.raises(ValueError, match='folder and label_id'):
        t._normalize_rows([dict(r, label_id=1)])


class FakePredictor:
    calls = 0
    def __init__(self): self.model = nn.Identity()
    @classmethod
    def from_pretrained(cls, model_id, device): return cls()
    def set_image(self, a): self.shape = a.shape[:2]
    def predict(self, **kwargs):
        FakePredictor.calls += 1
        h, w = self.shape
        masks = np.zeros((3, h, w), dtype=bool)
        masks[0, h//4:3*h//4, w//4:3*w//4] = True
        return masks, np.array([.9, .2, .1]), None


def test_sam_cache_end_to_end_mock_without_model_download(rows, tmp_path, monkeypatch):
    module = types.ModuleType('sam2.sam2_image_predictor')
    module.SAM2ImagePredictor = FakePredictor
    monkeypatch.setitem(sys.modules, 'sam2.sam2_image_predictor', module)
    source = [r for r in rows if r['split'] == 'train'][:2]
    root = tmp_path / 'samcache'
    FakePredictor.calls = 0
    result = s.cache_sam_crops(source, root, device='cpu')
    assert result['processed'] == 2 and FakePredictor.calls == 2
    for r in source:
        path = root / (r['image_id'] + '.png')
        with Image.open(path) as image:
            assert image.size == (224, 224) and image.format == 'PNG'
    cached = s.cache_sam_crops(source, root, device='cpu')
    assert cached['reused'] == 2 and cached['processed'] == 0 and FakePredictor.calls == 2
    with pytest.raises(ValueError, match='settings changed'):
        s.cache_sam_crops(source, root, device='cpu', pad=.2)
    with pytest.raises(ValueError, match='rejected'):
        s.cache_sam_crops([r for r in rows if r['split'] == 'test'], tmp_path / 'illegal')


def test_sam_empty_and_degenerate_fallback():
    class P:
        def set_image(self, image): self.shape = image.shape[:2]
        def predict(self, **kw):
            masks = np.zeros((1, *self.shape), dtype=bool)
            return masks, np.array([.5]), None
    im = Image.new('RGB', (80, 40), (30, 40, 50))
    crop, box, fraction, score, reason = s._crop_leaf(im, P(), .1, np)
    assert crop.size == (224, 224) and reason == 'empty_mask'
    assert box == (20, 0, 60, 40)
