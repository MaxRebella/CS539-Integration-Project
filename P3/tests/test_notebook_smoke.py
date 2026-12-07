"""Notebook Unit integration engineering test:Composite image,Surrogate model,is not a project experiment."""
from pathlib import Path
import sys
import types

import nbformat
import numpy as np
from PIL import Image
import torch
from torch import nn


class TinyMobile(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 4, 3, stride=4, padding=1),
                                      *[nn.Identity() for _ in range(17)], nn.Conv2d(4, 4, 1))
        self.last_channel = 4
        self.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(4, 3))
    def forward(self, x): return self.classifier(self.features(x).mean((2, 3)))


class FakeSAM:
    def __init__(self): self.model = nn.Identity()
    @classmethod
    def from_pretrained(cls, model_id, device): return cls()
    def set_image(self, a): self.shape = a.shape[:2]
    def predict(self, **kwargs):
        h, w = self.shape
        masks = np.zeros((3, h, w), dtype=bool)
        masks[0, h//4:3*h//4, w//4:3*w//4] = True
        return masks, np.array([.9, .2, .1]), None


def test_notebook_full_sequence_mock(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    path = Path(__file__).parents[1] / 'P3_MobileNetV2_Training_Evaluation.ipynb'
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    monkeypatch.chdir(tmp_path)
    data = tmp_path / 'tomato_data'
    for k, name in enumerate(['healthy', 'early_blight', 'late_blight']):
        folder = data / name
        folder.mkdir(parents=True)
        for i in range(20):
            Image.new('RGB', (32, 32), (k * 80, i * 10, 90)).save(folder / f'{i:03}.png')
    fake = types.ModuleType('sam2.sam2_image_predictor')
    fake.SAM2ImagePredictor = FakeSAM
    monkeypatch.setitem(sys.modules, 'sam2.sam2_image_predictor', fake)
    env = {'display': lambda obj: None}
    for cell in notebook.cells:
        if cell.cell_type != 'code':
            continue
        source = cell.source
        compile(source, '<notebook-smoke>', 'exec')
        if source.startswith('import os'):
            # Dependencies are installed in the test environment;prohibit running pip/Access the network.
            import os, subprocess
            env.update(os=os, sys=sys, subprocess=subprocess)
            monkeypatch.setattr(subprocess, 'check_call', lambda *a, **kw: 0)
            continue
        exec(compile(source, '<notebook-smoke>', 'exec'), env)
        if source.startswith('from pathlib import Path'):
            env['DATA_ROOT'] = data
            env['LOCAL_DATA_ROOT'] = str(data)
            env['RUN_SAM'] = True
            env['TRAIN_CONFIG']['head_epochs'] = 1
            env['TRAIN_CONFIG']['finetune_epochs'] = 1
            env['TRAIN_CONFIG']['batch_size'] = 6
        if source.startswith('MODULE_SOURCES'):
            module = sys.modules['p3_training']
            monkeypatch.setattr(module, '_build_model', lambda pretrained: TinyMobile())
    root = env['EXPERIMENT_ROOT']
    assert (root / 'no_sam' / 'summary.json').exists()
    assert (root / 'sam_crop' / 'summary.json').exists()
    assert (root / 'dev_comparison.csv').exists()
    assert (root / 'progress_update.txt').exists()
    assert not env['PROTOCOL_LOCK'].exists()
    assert not (root / 'final_plantvillage').exists()
    assert not (root / 'final_plantdoc').exists()
    assert env['no_sam_summary']['config'] == env['sam_summary']['config']
    assert env['no_sam_summary']['split_fingerprint'] == env['sam_summary']['split_fingerprint']
