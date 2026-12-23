"""
Checkpoint 0: the naive server. One request at a time; everyone else waits in line.

    uv run server.py          # http://127.0.0.1:8000/docs to try it in the browser
"""
import asyncio
import time
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field
from model import generate, load

app = FastAPI(title='llm-serve')
model, tok = load()
EOS = tok.token_to_id('<|im_end|>')
one_at_a_time = asyncio.Lock()  # the whole "scheduler": first come, first served


class Request(BaseModel):
    prompt: str = Field(min_length=1, max_length=20_000)
    max_tokens: int = Field(default=64, ge=1, le=1024)
    ignore_eos: bool = False  # load tests need a fixed output length


def run(r):
    ids, start, out, first = tok.encode(r.prompt).ids, time.perf_counter(), [], None
    for t in generate(model, ids, r.max_tokens):
        first = first or time.perf_counter() - start
        if t == EOS and not r.ignore_eos:
            break
        out.append(t)
    return {'text': tok.decode(out), 'prompt_tokens': len(ids), 'output_tokens': len(out),
            'first_token_s': first, 'generate_s': time.perf_counter() - start}


@app.post('/generate')
async def generate_endpoint(r: Request):
    arrived = time.perf_counter()
    async with one_at_a_time:
        waited = time.perf_counter() - arrived
        return {'queue_s': waited, **await asyncio.to_thread(run, r)}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000, log_level='warning')
