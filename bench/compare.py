"""
llm-serve against vLLM: same GPU, same model, same requests, one server at a time. Made for the Kaggle notebook (kaggle/).

    python -m bench.compare trial    # about 10 minutes: does everything work?
    python -m bench.compare full     # everything, twice
    python -m bench.compare table    # the results so far

OURS and VLLM say which Python environments to use. A server that does not start is reported and skipped, not hidden.
"""
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request

OURS, VLLM = os.environ.get('OURS', sys.prefix), os.environ.get('VLLM', '/tmp/vllm')
MODEL, URL, OUT = 'Qwen/Qwen3-0.6B', 'http://127.0.0.1:8000', os.environ.get('OUT', 'experiments/cp6-vllm')
CELLS, PREFIX = 16384, 4096
# The same memory for both: vLLM keeps remembered text inside its budget, we keep it next to ours, so vLLM gets the sum
BUDGET = (CELLS + PREFIX) * 114688  # bytes: 28 layers, 8 heads of 128 numbers, keys and values, 2 bytes each
vllm = [f'{VLLM}/bin/vllm', 'serve', MODEL, '--host', '127.0.0.1', '--port', '8000', '--dtype', 'half', '--max-model-len', '4096',
        '--generation-config', 'vllm']
equal = [*vllm, '--max-num-seqs', '32', '--kv-cache-memory-bytes', str(BUDGET)]
SERVERS = {
    'ours': [f'{OURS}/bin/python', 'server.py', '--line', '100000', '--seats', '32', '--cells', str(CELLS), '--prefix', str(PREFIX)],
    'vllm-equal': equal,  # the same memory and the same number of people at once as ours
    'vllm-eager': [*equal, '--enforce-eager'],  # nothing compiled (no torch.compile, no recorded GPU programs): what is that worth?
    'vllm-default': vllm,  # as people really use it: most of the GPU's memory
}
RUNS = {  # name: requests per second (0 = one at a time), copies, workload
    'alone': (0, 1, 'workload'), 'mixed-4': (4, 1, 'workload'), 'mixed-flood': (1000, 3, 'workload'),
    'shared-4': (4, 1, 'shared'), 'shared-flood': (1000, 1, 'shared')}
QUESTIONS = ['The capital of France is', 'Water boils at', 'The opposite of hot is', 'Once upon a time, a small robot', 'def add(a, b):',
             'The three primary colors are', 'A week has seven days:', 'To make bread, you need']


def get(path, body=None, timeout=60):
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(URL + path, data, {'Content-Type': 'application/json'})
    return urllib.request.urlopen(request, timeout=timeout).read().decode()


class GPU(threading.Thread):
    """How busy is the GPU, and how much of its memory is taken? Asked twice a second while a test runs."""
    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.stop = [], threading.Event()

    def run(self):
        while not self.stop.wait(0.5):
            try:
                text = subprocess.check_output(['nvidia-smi', '-i', '0', '--query-gpu=utilization.gpu,memory.used',
                                                '--format=csv,noheader,nounits'], text=True)
                self.seen.append([int(x) for x in text.split(',')])
            except (OSError, subprocess.CalledProcessError):
                return  # no NVIDIA GPU here

    def result(self):
        self.stop.set()
        self.join()
        n = len(self.seen)
        return {'busy_percent': sum(s[0] for s in self.seen) / n, 'memory_mb': max(s[1] for s in self.seen)} if n else {}


def test(name, runs, rep):
    folder = f'{OUT}/{name}-rep{rep}'
    os.makedirs(folder, exist_ok=True)
    log = open(f'{folder}/server.log', 'w')
    start = time.time()
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'PATH': f'{VLLM}/bin:{os.environ["PATH"]}'}
    server = subprocess.Popen(SERVERS[name], stdout=log, stderr=log, env=env, start_new_session=True)
    try:
        while True:
            try:
                get('/v1/models', timeout=5)
                break
            except OSError:
                if server.poll() is not None or time.time() - start > 900:
                    print(f'!!! {name} did not start. The end of its log:\n', open(f'{folder}/server.log').read()[-3000:], flush=True)
                    return
                time.sleep(1)
        ready = time.time() - start
        print(f'\n=== {name}, repeat {rep}: ready after {ready:.0f} s', flush=True)
        answers = [json.loads(get('/v1/completions', {'model': MODEL, 'prompt': q, 'max_tokens': 32, 'temperature': 0}))['choices'][0]['text']
                   for q in QUESTIONS]
        json.dump({'command': SERVERS[name], 'ready_s': ready, 'answers': answers}, open(f'{folder}/server.json', 'w'), indent=1)
        for run in runs:
            rate, copies, workload = RUNS[run]
            gpu = GPU()
            gpu.start()
            subprocess.run([f'{OURS}/bin/python', '-m', 'bench.loadtest', 'run', f'{folder}/{run}', str(rate), str(copies), workload, f'{run}-{rep}-'],
                           check=True)
            json.dump(gpu.result(), open(f'{folder}/{run}/gpu.json', 'w'))
            open(f'{folder}/{run}/metrics.txt', 'w').write(get('/metrics'))
    except Exception as e:  # keep what we have, go on with the next server
        print(f'!!! {name} failed: {e!r}\n', open(f'{folder}/server.log').read()[-3000:], flush=True)
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
            server.wait(30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(server.pid, signal.SIGKILL)  # whatever is left of it
        except (ProcessLookupError, PermissionError):
            pass
        time.sleep(5)


def table():
    print(f'\n{"run":13} {"server":13} {"rep":>3} {"tokens/s":>9} {"first words":>12} {"ms/token":>9} {"answer":>8} {"GPU busy":>9} {"GPU memory":>11}')
    for run in RUNS:
        for name in SERVERS:
            for rep in (1, 2):
                path = f'{OUT}/{name}-rep{rep}/{run}'
                if os.path.exists(f'{path}/results.json') and os.path.exists(f'{path}/gpu.json'):
                    s, g = json.load(open(f'{path}/results.json'))['summary'], json.load(open(f'{path}/gpu.json'))
                    print(f'{run:13} {name:13} {rep:3} {s["output_tok_s"]:9.0f} {s["first_token_p50"]:10.3f} s {s["token_ms_p50"]:9.1f} '
                          f'{s["latency_p50"]:6.2f} s {g.get("busy_percent", float("nan")):7.0f} % {g.get("memory_mb", 0):8} MB')
    answers = {n: json.load(open(f'{OUT}/{n}-rep1/server.json'))['answers'] for n in SERVERS if os.path.exists(f'{OUT}/{n}-rep1/server.json')}
    for name in answers:
        if name != 'ours' and 'ours' in answers:
            same = sum(a == b for a, b in zip(answers['ours'], answers[name]))
            print(f'{name}: {same} of {len(QUESTIONS)} answers word for word the same as ours (16-bit rounding can flip a near tie)')


if __name__ == '__main__':
    if sys.argv[1] == 'trial':
        for name in ('ours', 'vllm-equal'):
            test(name, ['alone', 'mixed-4', 'shared-4'], 1)
    elif sys.argv[1] == 'full':
        for rep, names in ((1, list(SERVERS)), (2, list(SERVERS)[::-1])):  # the other way round, so nobody always goes first
            for name in names:
                test(name, list(RUNS), rep)
    table()
