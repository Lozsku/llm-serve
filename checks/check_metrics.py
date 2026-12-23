"""
Do the numbers on /metrics match what really happened? Start server.py first, then:

    uv run --with prometheus-client python -m checks.check_metrics
"""
import asyncio
import httpx
from prometheus_client.parser import text_string_to_metric_families

URL = 'http://127.0.0.1:8000'


async def read(client):
    text = (await client.get(f'{URL}/metrics')).text  # parsed by Prometheus' own library, so the format is checked too
    return {(s.name, *s.labels.values()): s.value for f in text_string_to_metric_families(text) for s in f.samples}


def check(name, ok, note=''):
    print('PASS' if ok else 'FAIL', name, note)
    assert ok, name


async def main():
    async with httpx.AsyncClient(timeout=120, limits=httpx.Limits(max_connections=None)) as client:
        check('healthy', (await client.get(f'{URL}/health')).json() == {'status': 'ok'})
        before = await read(client)
        body = {'prompt': 'Tell me about bread. ' * 30, 'max_tokens': 20, 'ignore_eos': True}
        answers = [await client.post(f'{URL}/v1/completions', json=body) for _ in range(3)]
        flood = await asyncio.gather(*(client.post(f'{URL}/v1/completions', json=body) for _ in range(100)))
        await client.post(f'{URL}/v1/completions', json={**body, 'max_tokens': 100000})
        try:
            await client.post(f'{URL}/v1/completions', json={**body, 'max_tokens': 1500}, timeout=0.3)
        except httpx.TimeoutException:
            pass
        await asyncio.sleep(1)
        after = await read(client)
        new = {k: after[k] - before.get(k, 0) for k in after}
        served = [r.json()['usage'] for r in answers + list(flood) if r.status_code == 200]
        refused = sum(r.status_code == 503 for r in flood)
        check('answered', new['llm_requests_total', 'length'] == len(served), len(served))
        check('refused', new['llm_requests_total', 'refused'] == refused, refused)
        check('too long', new['llm_requests_total', 'too_long'] == 1)
        check('hung up', new['llm_requests_total', 'gone'] == 1)
        check('no errors', new['llm_requests_total', 'error'] == 0)
        check('output tokens', new['llm_output_tokens_total',] >= 20 * len(served), new['llm_output_tokens_total',])
        prompt = served[0]['prompt_tokens']
        check('prompt tokens', new['llm_prompt_tokens_total',] == prompt * (len(served) + 1), new['llm_prompt_tokens_total',])
        check('remembered', new['llm_remembered_tokens_total',] in [(prompt - 1) * (len(served) + again) for again in (0, 1)],  # 1: known from an earlier run
              new['llm_remembered_tokens_total',])
        check('first words timed once per person', new['llm_first_token_seconds_count',] == len(served) + 1)
        check('nobody left behind', after['llm_people_seated',] == after['llm_people_waiting',] == after['llm_cells_reserved',] == 0)


asyncio.run(main())
