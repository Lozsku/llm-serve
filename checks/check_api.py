"""
Does the server behave like OpenAI's? Start server.py first, then:

    uv run --with openai -m checks.check_api
"""
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import httpx
from openai import BadRequestError, OpenAI
from transformers import AutoTokenizer
from model import REPO

URL = 'http://127.0.0.1:8000/v1'
client = OpenAI(base_url=URL, api_key='unused', max_retries=0)
hf = AutoTokenizer.from_pretrained(REPO)
messages = [{'role': 'system', 'content': 'You are brief.'}, {'role': 'user', 'content': 'Name three colors of a rainbow.'}]


def check(name, ok, note=''):
    print('PASS' if ok else 'FAIL', name, note)
    assert ok, name


check('models list', client.models.list().data[0].id == REPO)
whole = client.chat.completions.create(model=REPO, messages=messages, max_tokens=60)
expected = hf.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, tokenize=False)
source = open('server.py').read()  # take just chat_prompt() from the server, without loading a second model
exec(source[source.index('def chat_prompt'):source.index('async def pieces')])
check('chat format is the official one', chat_prompt([SimpleNamespace(**m) for m in messages]) == expected)
check('the server counts the same prompt tokens', whole.usage.prompt_tokens == len(hf(expected).input_ids))
chunks = list(client.chat.completions.create(model=REPO, messages=messages, max_tokens=60, stream=True,
                                             stream_options={'include_usage': True}))
text = ''.join(c.choices[0].delta.content or '' for c in chunks if c.choices)
check('streamed chat = whole chat', text == whole.choices[0].message.content, repr(text))
check('usage and finish reason', chunks[-1].usage == whole.usage and whole.choices[0].finish_reason == 'stop')

emoji = 'Repeat exactly: 🦜🌋 नमस्ते 你好\nRepeat exactly: 🦜🌋 नमस्ते 你好\nRepeat exactly:'
whole = client.completions.create(model=REPO, prompt=emoji, max_tokens=30)
text = ''.join(c.choices[0].text for c in client.completions.create(model=REPO, prompt=emoji, max_tokens=30, stream=True))
check('emoji and Hindi survive streaming', text == whole.choices[0].text and '\ufffd' not in text and '🦜' in text, repr(text[:40]))
check('stops at max_tokens', whole.choices[0].finish_reason == 'length' and whole.usage.completion_tokens == 30)

for name, bad in (('too long', {'prompt': 'word ' * 5000}), ('empty', {'prompt': ''})):
    r = httpx.post(f'{URL}/completions', json=bad)
    check(f'{name} prompt is refused', r.status_code in (400, 422), str(r.status_code))
try:
    client.completions.create(model=REPO, prompt='word ' * 5000)
    check('client sees the error', False)
except BadRequestError:
    check('client sees the error', True)

# hang up in the middle of a long answer: the next person should not have to wait for it to finish
with httpx.stream('POST', f'{URL}/completions', json={'prompt': 'Once', 'max_tokens': 1500, 'ignore_eos': True, 'stream': True}) as r:
    lines = r.iter_lines()
    for _ in range(10):
        next(lines)
start = time.perf_counter()
client.completions.create(model=REPO, prompt='Hi', max_tokens=1)
check('hanging up frees the server', time.perf_counter() - start < 1, f'{time.perf_counter() - start:.2f} s')

# many at once: everyone gets their own answer, the same as when alone (greedy, so answers are repeatable)
prompts = [f'{"Some context to vary the length. " * i}Count from {i} to {i + 5}:' for i in range(12)]


def answer(i):
    # retrying is what a client should do when the server says it is busy
    r = client.with_options(max_retries=8).completions.create(model=REPO, prompt=prompts[i], max_tokens=8 + 4 * (i % 4))
    return r.choices[0].text, r.usage.completion_tokens


alone = [answer(i) for i in range(12)]
with ThreadPoolExecutor(12) as pool:
    crowd = list(pool.map(answer, range(12)))
same = sum(a == b for a, b in zip(alone, crowd))
check('12 at once: same answers as alone', same == 12, f'{same}/12')
print('all good')
