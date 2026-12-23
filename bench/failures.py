"""
Break the running cluster on purpose, with visitors coming all the time (deploy/up.sh first, takes about 4 minutes):

    uv run -m bench.failures experiments/name

One visitor per second asks for a short answer and gives up after 20 seconds. Saved: what happened to every visitor, what the
dashboard's alerts said each second, and what was broken when.
"""
import asyncio
import json
import os
import subprocess
import sys
import time
import httpx

SERVER, PROMETHEUS = 'http://127.0.0.1:8000', 'http://127.0.0.1:9090'
os.environ['KUBECONFIG'] = os.path.abspath('deploy/.kube')
FIND = 'for p in /proc/[0-9]*; do grep -q server.py $p/cmdline 2>/dev/null && grep -q "^Name:.python" $p/status && kill -%s ${p#/proc/}; done; true'


async def shell(*command):
    p = await asyncio.create_subprocess_exec(*command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return (await p.communicate())[0].decode().strip()


async def crash(client):
    return await shell('kubectl', 'exec', 'deploy/llm-serve', '--', 'sh', '-c', FIND % 'KILL')


async def hang(client):
    return (await client.post(f'{SERVER}/break')).text


async def flood(client):
    """15 seconds of 20 extra people per second."""
    async def one(i):
        await asyncio.sleep(i / 20)
        return (await client.post(f'{SERVER}/v1/completions', json={'prompt': 'Tell me about bread.', 'max_tokens': 16}, timeout=60)).status_code
    codes = await asyncio.gather(*(one(i) for i in range(300)), return_exceptions=True)
    names = [c if isinstance(c, int) else type(c).__name__ for c in codes]
    return str({c: names.count(c) for c in set(names)})


async def bad_release(client):
    """A new version that cannot start. Helm should give up and go back to the old one."""
    return await shell('helm', 'upgrade', 'llm', 'deploy/chart', '--reuse-values', '--set', 'args={--no-such-setting}',
                       '--wait', '--timeout', '25s', '--rollback-on-failure')


PLAN = [(20, 'crash', crash), (65, 'hang', hang), (125, 'flood', flood), (170, 'bad release', bad_release)]
END = 220


async def visitor(client, i, start):
    await asyncio.sleep(max(0, i - (time.time() - start)))
    came = time.time() - start
    try:
        r = await client.post(f'{SERVER}/v1/completions', json={'prompt': 'Write one sentence about the sea.', 'max_tokens': 12, 'ignore_eos': True})
        result = {200: 'answered', 503: 'told to try again'}.get(r.status_code, f'error {r.status_code}')
    except httpx.TimeoutException:
        result = 'gave up'
    except httpx.TransportError:
        result = 'no connection'
    return {'came': came, 'took': time.time() - start - came, 'result': result}


async def breaker(client, at, name, how, start):
    await asyncio.sleep(at)
    began = time.time() - start
    said = await how(client)
    print(f'{began:5.0f} s  {name}: {said[-300:]}', flush=True)
    return {'name': name, 'began': began, 'ended': time.time() - start, 'said': said}


async def main(folder):
    async with httpx.AsyncClient(timeout=20, limits=httpx.Limits(max_connections=None, max_keepalive_connections=0)) as client:
        start = time.time()
        done = await asyncio.gather(*(visitor(client, i, start) for i in range(END)), *(breaker(client, *p, start) for p in PLAN))
        await asyncio.sleep(3)
        window = {'start': start, 'end': start + END, 'step': 1}
        alerts = (await client.get(f'{PROMETHEUS}/api/v1/query_range', params={'query': 'ALERTS{alertstate="firing"}', **window})).json()
    visitors, broken = done[:END], done[END:]
    fired = {}
    for series in alerts['data']['result']:
        fired.setdefault(series['metric']['alertname'], []).extend(round(t - start) for t, _ in series['values'])
    fired = {k: sorted(set(v)) for k, v in fired.items()}
    os.makedirs(folder, exist_ok=True)
    json.dump({'start': start, 'visitors': visitors, 'broken': broken, 'alerts': fired}, open(f'{folder}/results.json', 'w'), indent=1)
    summary(folder)


def summary(folder):
    """One line per failure. A visitor counts for the failure during which their visit ended."""
    r = json.load(open(f'{folder}/results.json'))
    for (at, name, _), until in zip(PLAN, [p[0] for p in PLAN[1:]] + [END + 60]):
        group = [v for v in r['visitors'] if at <= v['came'] + v['took'] < until]
        results = [v['result'] for v in group]
        bad = [v['came'] for v in group if v['result'] != 'answered']
        again = min((v['came'] + v['took'] for v in group if v['result'] == 'answered' and v['came'] > max(bad)), default=0) if bad else at
        named = {k: min(t for t in v if at <= t < until) - at for k, v in r['alerts'].items() if any(at <= t < until for t in v)}
        print(f'{name}: {({x: results.count(x) for x in sorted(set(results))})}, alerts after {named} s, answered again after {again - at:.0f} s')


if __name__ == '__main__':
    asyncio.run(main(sys.argv[1]))
