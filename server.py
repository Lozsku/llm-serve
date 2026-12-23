"""
Checkpoint 2: static batching. Everyone waiting is answered together; whoever arrives later waits for the whole batch.

    uv run server.py          # up to 8 at once; point any OpenAI client at http://127.0.0.1:8000/v1
    uv run server.py 1        # one at a time, as in checkpoint 1
"""
import asyncio
import json
import sys
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream
from model import REPO, generate, load

MAX_LEN = 4096  # prompt + answer, in tokens
MAX_BATCH = int(sys.argv[1]) if len(sys.argv) > 1 else 8
MAX_CELLS = 16384  # rows x columns of one batch's KV cache, about 1.9 GB: keeps a batch of long prompts from running out of memory
model, tok = load()
EOS = tok.token_to_id('<|im_end|>')
gpu = ThreadPoolExecutor(1)  # only this thread touches the model, so two steps can never overlap


@dataclass
class Job:
    """One request, from arriving to its last token."""
    ids: list
    max_tokens: int
    temperature: float
    ignore_eos: bool
    out: asyncio.Queue = field(default_factory=asyncio.Queue)  # token ids, then a finish reason ('stop', 'length' or 'error')
    n: int = 0
    done: bool = False

    def finish(self, reason):
        self.done = True
        self.out.put_nowait(reason)


waiting, arrived = deque(), asyncio.Event()


def next_batch():
    """Take jobs from the front of the line, in order, while they fit."""
    batch = []
    while waiting and len(batch) < MAX_BATCH:
        jobs = batch + [waiting[0]]
        columns = max(len(j.ids) for j in jobs) + max(j.max_tokens for j in jobs)
        if batch and len(jobs) * columns > MAX_CELLS:
            break
        job = waiting.popleft()
        if not job.done:  # they may have hung up while in line
            batch.append(job)
    return batch


async def scheduler():
    loop = asyncio.get_running_loop()
    while True:
        arrived.clear()
        batch = next_batch()
        if not batch:
            await arrived.wait()
            continue
        start = time.perf_counter()
        try:
            steps = generate(model, [j.ids for j in batch], max(j.max_tokens for j in batch), [j.temperature for j in batch])
            while not all(j.done for j in batch):  # finished jobs keep their seat until the whole batch is done
                for job, t in zip(batch, await loop.run_in_executor(gpu, next, steps)):
                    if job.done:
                        continue
                    if t == EOS and not job.ignore_eos:
                        job.finish('stop')
                        continue
                    job.n += 1
                    job.out.put_nowait(t)
                    if job.n == job.max_tokens:
                        job.finish('length')
            # how full was the batch? seats x steps is what the GPU computed, tokens is what anyone wanted
            print(json.dumps({'start': round(start, 3), 'seconds': round(time.perf_counter() - start, 3), 'jobs': len(batch),
                              'steps': max(j.n for j in batch), 'tokens': sum(j.n for j in batch), 'still_waiting': len(waiting),
                              'prompt_tokens': sum(len(j.ids) for j in batch),
                              'prompt_cells': len(batch) * max(len(j.ids) for j in batch)}), flush=True)
        except Exception:  # one bad batch must not stop the server
            traceback.print_exc()
            for job in batch:
                if not job.done:
                    job.finish('error')


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(scheduler())
    yield
    task.cancel()


app = FastAPI(title='llm-serve', lifespan=lifespan)


class Options(BaseModel):
    """The OpenAI settings we support. Others are accepted and ignored."""
    model: str = REPO
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0, le=2)  # 0 = always the most likely token
    stream: bool = False
    stream_options: dict | None = None
    ignore_eos: bool = False  # not OpenAI's (vLLM has it too): load tests need a fixed output length


class Completion(Options):
    prompt: str = Field(min_length=1)


class Message(BaseModel):
    role: str = Field(pattern='^(system|user|assistant)$')
    content: str


class Chat(Options):
    messages: list[Message] = Field(min_length=1)


def chat_prompt(messages):
    """Qwen3's chat format, with its "thinking" step switched off."""
    turns = ''.join(f'<|im_start|>{m.role}\n{m.content}<|im_end|>\n' for m in messages)
    return turns + '<|im_start|>assistant\n<think>\n\n</think>\n\n'


async def pieces(ids, r):
    """Yield (text, tokens so far, finish reason) as the model writes. Text can be '' when a character needs more tokens."""
    job, decoder, n = Job(ids, r.max_tokens, r.temperature, r.ignore_eos), DecodeStream(skip_special_tokens=True), 0
    waiting.append(job)
    arrived.set()
    try:
        while isinstance(t := await job.out.get(), int):
            n += 1
            yield decoder.step(tok, t) or '', n, None
        yield '', n, t
    finally:
        job.done = True  # finished, or they hung up


async def respond(prompt, r, chat):
    ids = tok.encode(prompt).ids
    if len(ids) + r.max_tokens > MAX_LEN:
        raise HTTPException(400, f'{len(ids)} prompt tokens + {r.max_tokens} max_tokens is over the limit of {MAX_LEN}')
    base = {'id': f'cmpl-{uuid.uuid4().hex}', 'created': int(time.time()), 'model': REPO,
            'object': ('chat.completion' if chat else 'text_completion') + ('.chunk' if chat and r.stream else '')}

    def usage(n):
        return {'prompt_tokens': len(ids), 'completion_tokens': n, 'total_tokens': len(ids) + n}

    if not r.stream:
        parts = [p async for p in pieces(ids, r)]
        text, (_, n, reason) = ''.join(p[0] for p in parts), parts[-1]
        if reason == 'error':
            raise HTTPException(500, 'the model failed on this request')
        body = {'message': {'role': 'assistant', 'content': text}} if chat else {'text': text}
        return {**base, 'choices': [{'index': 0, 'finish_reason': reason, **body}], 'usage': usage(n)}

    async def events():
        """Server-sent events: one `data: {...}` line per piece of text, then `data: [DONE]`."""
        async for text, n, reason in pieces(ids, r):
            if text or reason:
                body = {'delta': {'content': text} if text else {}} if chat else {'text': text}
                yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'finish_reason': reason, **body}]})}\n\n"
        if (r.stream_options or {}).get('include_usage'):
            yield f"data: {json.dumps({**base, 'choices': [], 'usage': usage(n)})}\n\n"
        yield 'data: [DONE]\n\n'

    return StreamingResponse(events(), media_type='text/event-stream')


@app.post('/v1/completions')
async def completions(r: Completion):
    return await respond(r.prompt, r, chat=False)


@app.post('/v1/chat/completions')
async def chat_completions(r: Chat):
    return await respond(chat_prompt(r.messages), r, chat=True)


@app.get('/v1/models')
async def models():
    return {'object': 'list', 'data': [{'id': REPO, 'object': 'model', 'created': 0, 'owned_by': 'llm-serve'}]}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000, log_level='warning')
