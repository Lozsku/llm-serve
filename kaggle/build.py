"""Puts our files into one Kaggle notebook: python3 kaggle/build.py. Run it again after changing any of them."""
import json
import os

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
FILES = ['model.py', 'engine.py', 'metrics.py', 'server.py', 'checks/check_model.py', 'checks/check_batch.py', 'bench/loadtest.py', 'bench/compare.py']
OUT = 'kaggle/llm-serve-vs-vllm.ipynb'


def cell(kind, text):
    c = {'cell_type': kind, 'metadata': {}, 'source': text.strip('\n').splitlines(keepends=True)}
    return c if kind == 'markdown' else {**c, 'execution_count': None, 'outputs': []}


cells = [cell('markdown', '''
# llm-serve against vLLM

`llm-serve` is a small LLM server written from scratch. How close does it get to vLLM on the same GPU, and where does the difference come from?

**Before running** (panel on the right): Accelerator **GPU T4 x2**, Internet **On**.

1. Run everything with `TRIAL = True` (roughly 25 minutes with installing). It shows whether everything works.
2. Set `TRIAL = False` and use **Save Version → Save & Run All**. It then runs in the background; the browser can be closed.
3. Download `results.zip` from the Output tab.
'''), cell('code', '''
TRIAL = True

import os, subprocess, sys

def sh(command):
    """Run a command, show what it prints, and stop the notebook if it fails."""
    p = subprocess.Popen(['bash', '-c', command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end='')
    assert p.wait() == 0, f'failed: {command}'

os.makedirs('/kaggle/working/llm-serve', exist_ok=True)
os.chdir('/kaggle/working/llm-serve')
os.environ.update(OURS='/tmp/ours', VLLM='/tmp/vllm', UV_CACHE_DIR='/tmp/uv-cache', PYTHONWARNINGS='ignore', PYTHONDONTWRITEBYTECODE='1')
'''), cell('markdown', '## 1. Is this the right GPU?\nvLLM 0.35.0 and our PyTorch are built for CUDA 13.0, so the driver has to support at least that.'),
    cell('code', '''
import re
info = subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout
print(info)
assert 'T4' in info, 'Choose the accelerator "GPU T4 x2" in the panel on the right'
cuda = float(re.search(r'CUDA[^:|]*Version:\\s*([\\d.]+)', info)[1])
assert cuda >= 13.0, f'This driver only supports CUDA {cuda}. Stop here and tell Claude: vLLM 0.32.0 with CUDA 12.9 is the way out.'
print('Good: a T4 and CUDA', cuda)
'''), cell('markdown', '## 2. Our code')]
for f in FILES:
    cells.append(cell('code', f"os.makedirs('{os.path.dirname(f) or '.'}', exist_ok=True)"))
    cells.append(cell('code', f'%%writefile {f}\n' + open(f).read()))
cells += [cell('markdown', '## 3. Install\nTwo separate environments, so the two servers cannot disturb each other. Both use PyTorch 2.14.0.'), cell('code', '''
sh("""
set -e
pip install -q uv
uv venv -q --python 3.12 /tmp/ours
uv pip install -q --python /tmp/ours/bin/python torch==2.14.0 fastapi==0.168.4 uvicorn==0.58.0 httpx==0.29.0 safetensors==0.8.0 huggingface-hub==2.8.0 tokenizers==0.23.3 numpy==2.5.5
uv venv -q --python 3.12 /tmp/vllm
uv pip install -q --python /tmp/vllm/bin/python vllm==0.35.0
mkdir -p experiments/cp6-vllm
nvidia-smi > experiments/cp6-vllm/nvidia-smi.txt
uv pip freeze --python /tmp/ours/bin/python > experiments/cp6-vllm/ours-packages.txt
uv pip freeze --python /tmp/vllm/bin/python > experiments/cp6-vllm/vllm-packages.txt
/tmp/ours/bin/python -c "import torch; print('ours: PyTorch', torch.__version__, torch.cuda.get_device_name(0))"
/tmp/vllm/bin/python -c "import torch, vllm; print('vLLM', vllm.__version__, 'PyTorch', torch.__version__)"
""")
'''), cell('markdown', '## 4. Is our server still correct on this GPU?\nAgainst Hugging Face\'s own version of the model, and with people joining and leaving.'), cell('code', '''
sh("""
set -e
/tmp/ours/bin/python -m bench.loadtest make
/tmp/vllm/bin/python -m checks.check_model reference
/tmp/ours/bin/python -m checks.check_model cuda
/tmp/ours/bin/python -m checks.check_batch cuda
""")
'''), cell('markdown', '## 5. The race\nOne server at a time. A server that fails is reported and skipped.'), cell('code', '''
sh(f"/tmp/ours/bin/python -u -m bench.compare {'trial' if TRIAL else 'full'}")
'''), cell('markdown', '## 6. Pack the results'), cell('code', '''
import shutil
shutil.make_archive('/kaggle/working/results', 'zip', 'experiments/cp6-vllm')
print('Done. Download results.zip from the Output tab.')
''')]
json.dump({'cells': cells, 'nbformat': 4, 'nbformat_minor': 4, 'metadata': {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'},
    'kaggle': {'accelerator': 'nvidiaTeslaT4', 'isGpuEnabled': True, 'isInternetEnabled': True}}}, open(OUT, 'w'), indent=1)
print('wrote', OUT, len(cells), 'cells')
