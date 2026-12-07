"""Synthetic engineering fixtures, not disease-classification experiments."""
import json
import sys
import types

import numpy as np
from PIL import Image
import pytest
from torch import nn

import p2_sam_crop as p2
import p3_sam as p3


class Predictor:
    def __init__(self, case='normal'):
        self.case = case
        self.model = nn.Identity()

    def set_image(self, array):
        self.shape = array.shape[:2]

    def predict(self, **kwargs):
        h, w = self.shape
        masks = np.zeros((3, h, w), dtype=bool)
        if self.case != 'empty':
            masks[0, 18:22, 30:34] = True
            if self.case == 'normal':
                masks[1, 4:h-4, 12:w-12] = True
            elif self.case == 'boundary':
                masks[1, :4, :40] = True  # exactly 5% of 80 x 40
        return masks, np.array([.9, .2, .1]), None


@pytest.mark.parametrize('case', ['normal', 'small', 'empty', 'boundary'])
@pytest.mark.parametrize('mode', ['largest', 'best_score'])
def test_pixel_parity_with_p2(case, mode):
    a = np.arange(40 * 80 * 3, dtype=np.uint8).reshape(40, 80, 3)
    image = Image.fromarray(a)
    expected = p2.crop_leaf(image, Predictor(case), mode=mode, min_area=.05)
    actual, box, fraction, score, reason = p3._crop_leaf(
        image, Predictor(case), .10, np, mode=mode, min_area=.05)
    assert np.array_equal(np.asarray(actual), np.asarray(expected))
    if case == 'empty':
        assert reason == 'empty_mask' and box == (20, 0, 60, 40)
    elif case == 'small' or (mode == 'best_score' and case != 'empty'):
        assert reason == 'small_mask'
    elif case == 'boundary':
        assert fraction == .05 and reason == ''
    if mode == 'largest' and case == 'normal':
        assert score == .2 and reason == ''


def test_small_mask_cache_roundtrip_and_settings_changes(tmp_path, monkeypatch):
    module = types.ModuleType('sam2.sam2_image_predictor')
    class Small(Predictor):
        @classmethod
        def from_pretrained(cls, model_id, device):
            return cls('small')
    module.SAM2ImagePredictor = Small
    monkeypatch.setitem(sys.modules, 'sam2.sam2_image_predictor', module)
    source = tmp_path / 'leaf.png'
    Image.new('RGB', (80, 40), (20, 40, 60)).save(source)
    rows = [dict(image_id='healthy/leaf.png', image_path=str(source), label_id=0, split='train')]
    root = tmp_path / 'c_v2'
    result = p3.cache_sam_crops(rows, root, device='cpu')
    assert result['fallback_count'] == 1
    settings = json.loads((root / 'settings.json').read_text())['settings']
    assert settings['schema_version'] == 2
    assert settings['mask_selection'] == 'largest'
    assert settings['small_mask_threshold'] == .05
    assert p3.cache_sam_crops(rows, root, device='cpu')['reused'] == 1
    for kwargs in [dict(mode='best_score'), dict(min_area=0)]:
        with pytest.raises(ValueError, match='settings changed'):
            p3.cache_sam_crops(rows, root, device='cpu', **kwargs)
    legacy = tmp_path / 'legacy'
    legacy.mkdir()
    old = dict(settings, schema_version=1, algorithm='p2_center_positive_best_mask_square_bbox_v1',
               mask_selection='numpy.argmax(scores)', small_mask_threshold=None)
    (legacy / 'settings.json').write_text(json.dumps(dict(settings=old, settings_sha256=p3._settings_hash(old))))
    with pytest.raises(ValueError, match='settings changed'):
        p3.cache_sam_crops(rows, legacy, device='cpu')


@pytest.mark.parametrize('kwargs', [dict(mode='invalid'), dict(min_area=-.1),
                                    dict(min_area=1.1), dict(min_area=float('nan'))])
def test_invalid_variant_settings_rejected(tmp_path, kwargs):
    with pytest.raises(ValueError):
        p3.cache_sam_crops([], tmp_path / 'invalid', **kwargs)
