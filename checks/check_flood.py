"""
Try to knock the server over. Start server.py first, then: uv run -m checks.check_flood
"""
import asyncio
import collections
import sys
import time
import httpx

URL = 'http://127.0.0.1:8000/v1/completions'
HUGE, SMALL = 'word ' * 3500, {'prompt': 'The capital of France is', 'max_tokens': 8}


async def post(client, body):
    try:
        return (await client.post(URL, json=body)).status_code
    except httpx.TimeoutException:
        return 'hung up'


def check(name, ok, note=''):
    print('PASS' if ok else 'FAIL', name, note)
    if not ok:
        sys.exit(1)


async def main():
    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=None)) as client:
        before = (await client.post(URL, json=SMALL)).json()['choices'][0]['text']

        # 200 people at once: a few answered, the rest told to come back, nothing else
        start = time.perf_counter()
        codes = collections.Counter(await asyncio.gather(*(post(client, {'prompt': f'Count to {i}:', 'max_tokens': 32}) for i in range(200))))
        check('200 at once: only answers and "try again"', set(codes) == {200, 503}, f'{dict(codes)} in {time.perf_counter() - start:.1f} s')
        r = [r for r in await asyncio.gather(*(client.post(URL, json=SMALL) for _ in range(100))) if r.status_code == 503][0]
        check('"try again" says when', r.headers.get('retry-after') == '2', r.json()['detail'])

        # the largest conversations allowed, mixed with small ones: the memory budget has to hold
        bodies = [{'prompt': HUGE, 'max_tokens': 40} if i % 2 else SMALL for i in range(12)]
        start = time.perf_counter()
        codes = collections.Counter(await asyncio.gather(*(post(client, b) for b in bodies)))
        check('huge and small together', set(codes) <= {200, 503} and codes[200] >= 8, f'{dict(codes)} in {time.perf_counter() - start:.1f} s')

        # everyone hangs up: some seated, some still in line, none streaming
        async with httpx.AsyncClient(timeout=0.5, limits=httpx.Limits(max_connections=None)) as impatient:
            long = {'prompt': 'Once', 'max_tokens': 3000, 'ignore_eos': True}
            codes = collections.Counter(await asyncio.gather(*(post(impatient, long) for _ in range(20))))
        await asyncio.sleep(0.3)
        start = time.perf_counter()
        after = (await client.post(URL, json=SMALL)).json()['choices'][0]['text']
        check('hanging up without streaming frees seats and line', time.perf_counter() - start < 1, f'{dict(codes)}, next answer in {time.perf_counter() - start:.2f} s')
        check('same answer after all that', after == before, repr(after))


asyncio.run(main())
print('still standing')
