"""Execute the real PlantVillage baseline;Do not use synthetic images,Do not perform the final test."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient

ROOT = Path('/home/ubuntu/P3_real_run')
SOURCE = Path('/home/ubuntu/P3_code/P3_MobileNetV2_Training_Evaluation.ipynb')
parser = argparse.ArgumentParser()
parser.add_argument('--sam', action='store_true', help='baseline After completion, connect to the cached SAM Crop')
args = parser.parse_args()
TARGET = ROOT / ('P3_Real_Comparison.ipynb' if args.sam else 'P3_Real_Baseline.ipynb')
nb = nbformat.read(SOURCE, as_version=4)
nb.cells[0].source += '''

## Notes on this actual local run
use actual PlantVillage Three-class color images and real ImageNet Pretrained MobileNetV2,CPU Execute.
Original P1-compatible Split into 3150/675/675,Keep the original manifest unchanged.
Hash audit found 5 Group fully duplicated graphs across partitions;This time, only from training excluded from 5 images and dev/test Duplicate graphs.
Therefore, the actual number this time training for 3145 image,dev retain 675 image,Final test 675 images are not used for inference.
This is still preliminary image-level split,does not claim to have verified physical-leaf grouping.
Only by development macro-F1 Select checkpoint,Final evaluation and PlantDoc All disabled.
'''
# dependencies have been installed,Record version,Do not repeat pip.
nb.cells[2].source = '''import os, sys, subprocess
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch, torchvision, sklearn
# baseline use 3 Thread;SAM The cache process uses a separate 2 Thread.
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
print("Real execution, no synthetic data or substitute model")
print("torch",torch.__version__,"torchvision",torchvision.__version__,"sklearn",sklearn.__version__)
print("CUDA:",torch.cuda.is_available(),"CPU threads:",torch.get_num_threads())
'''
configuration = nb.cells[4].source
configuration = configuration.replace('MODE = "pilot"', 'MODE = "full"')
configuration = configuration.replace('RUN_SAM = False', f'RUN_SAM = {args.sam}')
configuration = configuration.replace('USE_GOOGLE_DRIVE = True', 'USE_GOOGLE_DRIVE = False')
configuration = configuration.replace('EXPERIMENT_NAME = "mobilenet_v1"', 'EXPERIMENT_NAME = "real_cpu_v1"')
configuration = configuration.replace('LOCAL_DATA_ROOT = None', 'LOCAL_DATA_ROOT = "/home/ubuntu/tomato_data"')
configuration = configuration.replace('WORK_ROOT = BASE / "P3_work"', 'WORK_ROOT = Path("/home/ubuntu/P3_real_run")')
configuration = configuration.replace('CROP_ROOT = BASE / "P3_crop_cache" / EXPERIMENT_NAME',
                                      'CROP_ROOT = Path("/home/ubuntu/P3_real_run/sam_crop_cache")')
nb.cells[4].source = configuration
source = nb.cells[8].source
source = source.replace('train_rows = pilot_training_rows', '''# preserve the original split,but exclude those overlapping with dev/test Training graphs that are byte-for-byte identical,does not modify dev/test.
holdout_hashes = {r["image_sha256"] for r in all_rows if r["split"] in {"dev", "test"}}
excluded_training = [r for r in train_all if r["image_sha256"] in holdout_hashes]
train_all = [r for r in train_all if r["image_sha256"] not in holdout_hashes]
write_csv(EXPERIMENT_ROOT / "excluded_training_duplicates.csv", excluded_training)
print("exclude fully duplicated images across splits from the training set:", len(excluded_training))
train_rows = pilot_training_rows''')
source = source.replace('"mode": MODE, "split_meta": split_meta,',
                        '"mode": MODE, "split_meta": split_meta, "training_duplicates_excluded_n": len(excluded_training),')
nb.cells[8].source = source
# Runtime dependencies are installed;SAM The cache module validates all inputs and the cache.
nb.cells[12].source = nb.cells[12].source.replace('''    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "git+https://github.com/facebookresearch/sam2.git"])''',
    '    print("SAM2 has been installed locally;use the actual model cache.")')
nb.cells[14].source = nb.cells[14].source.replace(
    'These are preliminary image-level-split results; physical-leaf grouping still needs verification. ',
    'These are preliminary image-level-split results. I excluded 5 training images that exactly duplicate dev/test images; physical-leaf grouping still needs verification. ')
nb.metadata['kernelspec'] = {'name': 'p3-real-cpu', 'display_name': 'P3 Python (CPU)', 'language': 'python'}
nb.metadata['colab']['name'] = TARGET.name
nbformat.write(nb, TARGET)

class LoggingClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        content = msg.get('content', {})
        msg_type = msg.get('msg_type', msg.get('header', {}).get('msg_type'))
        if msg_type == 'stream':
            print(content.get('text', ''), end='', flush=True)
        return super().process_message(msg, cell, cell_index)

def started(cell, cell_index, **kwargs):
    print(f'\nExecuting real notebook cell {cell_index}: {cell.source.splitlines()[0][:100]}', flush=True)

def finished(cell, cell_index, **kwargs):
    nbformat.write(nb, TARGET)
    print(f'Saved executed cell {cell_index}', flush=True)

client = LoggingClient(nb, timeout=18000, kernel_name='p3-real-cpu',
                       resources={'metadata': {'path': str(ROOT)}},
                       on_cell_start=started, on_cell_executed=finished)
try:
    client.execute()
finally:
    nbformat.write(nb, TARGET)
print('REAL notebook finished:', TARGET, flush=True)
