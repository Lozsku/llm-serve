"""
Checkpoint 4: safe under a flood. Memory is a shared budget, the line has a limit, and hanging up frees your seat.

    uv run server.py                         # point any OpenAI client at http://127.0.0.1:8000/v1
    uv run server.py --seats 8 --line 1000   # as in checkpoint 3: 8 seats and (almost) no limit on the line
"""
import argparse
import asyncio
import json
import time
import traceback
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream
from engine import Engine
from model import REPO, load

parser = argparse.ArgumentParser()
parser.add_argument('--seats', type=int, default=32, help='most conversations at once, if memory allows')
parser.add_argument('--line', type=int, default=8, help='most people waiting; anyone after that is told to try again')
args = parser.parse_args()
MAX_LEN = 4096  # prompt + answer, in tokens
model, tok = load()
engine = Engine(model, args.seats, cells=16384)  # 1.9 GB of KV cache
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


def deliver(job, t):
    """Pass one new token on to whoever asked, and notice when the answer is complete."""
    if job.done:
        return
    if t == EOS and not job.ignore_eos:
        return job.finish('stop')
    job.n += 1
    job.out.put_nowait(t)
    if job.n == job.max_tokens:
        job.finish('length')


async def scheduler():
    loop, seated, log = asyncio.get_running_loop(), [], None

    def on_gpu(f, *args):
        return loop.run_in_executor(gpu, f, *args)

    while True:
        try:
            # 1. leave: finished answers, and people who hung up, free their seats
            for seat in reversed(range(len(seated))):
                if seated[seat].done:
                    await on_gpu(engine.leave, seat)
                    seated[seat] = seated[-1]  # the engine moves the last person into the free seat; so do we
                    seated.pop()
            # 2. join: people in line sit down while there is room, strictly in order of arrival
            while waiting and (waiting[0].done or engine.room(len(waiting[0].ids) + waiting[0].max_tokens)):
                job = waiting.popleft()
                if not job.done:  # they may have hung up while in line
                    log = log or {'start': time.perf_counter(), 'steps': 0, 'tokens': 0, 'jobs': 0, 'most_seated': 0}
                    seated.append(job)
                    log['jobs'], log['most_seated'] = log['jobs'] + 1, max(log['most_seated'], len(seated))
                    deliver(job, await on_gpu(engine.join, job.ids, job.max_tokens, job.temperature))
            if not seated:
                if log:  # how full was the table? One line each time it empties
                    log['seconds'] = time.perf_counter() - log.pop('start')
                    print(json.dumps(log), flush=True)
                    log = None
                arrived.clear()
                if not waiting:
                    await arrived.wait()
                continue
            # 3. step: one more token for everyone
            if not all(j.done for j in seated):
                log['steps'], log['tokens'] = log['steps'] + 1, log['tokens'] + len(seated)
                for job, t in zip(seated, await on_gpu(engine.step)):
                    deliver(job, t)
        except Exception:  # one bad request must not stop the server
            traceback.print_exc()
            for job in seated:
                if not job.done:
                    job.finish('error')
            seated.clear()
            engine.clear()


@asynccontextmanager
async def lifespan(app):
    task = asyncio.create_task(scheduler())
    yield
    task.cancel()


app = FastAPI(title='llm-serve', lifespan=lifespan)


class Options(BaseModel):
    """The OpenAI settings we support. Others are accepted and ignored."""
    model: str = REPO
    max_tokens: int = Field(default=256, ge=1)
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


async def pieces(job):
    """Yield (text, tokens so far, finish reason) as the model writes. Text can be '' when a character needs more tokens."""
    decoder, n = DecodeStream(skip_special_tokens=True), 0
    try:
        while isinstance(t := await job.out.get(), int):
            n += 1
            yield decoder.step(tok, t) or '', n, None
        yield '', n, t
    finally:
        job.done = True  # finished, or they hung up


async def watch(request, job):
    """Someone waiting for a whole answer can hang up too. (For streams, FastAPI stops `pieces` by itself.)"""
    while not await request.is_disconnected():
        await asyncio.sleep(0.1)
    job.finish('gone')


async def respond(prompt, r, chat, request):
    ids = tok.encode(prompt).ids
    if len(ids) + r.max_tokens > MAX_LEN:
        raise HTTPException(400, f'{len(ids)} prompt tokens + {r.max_tokens} max_tokens is over the limit of {MAX_LEN}')
    if sum(not j.done for j in waiting) >= args.line:  # better a quick no than a wait nobody will sit through
        raise HTTPException(503, 'the server is busy, please try again', headers={'Retry-After': '2'})
    job = Job(ids, r.max_tokens, r.temperature, r.ignore_eos)
    waiting.append(job)
    arrived.set()
    base = {'id': f'cmpl-{uuid.uuid4().hex}', 'created': int(time.time()), 'model': REPO,
            'object': ('chat.completion' if chat else 'text_completion') + ('.chunk' if chat and r.stream else '')}

    def usage(n):
        return {'prompt_tokens': len(ids), 'completion_tokens': n, 'total_tokens': len(ids) + n}

    if not r.stream:
        watcher = asyncio.create_task(watch(request, job))
        parts = [p async for p in pieces(job)]
        watcher.cancel()
        text, (_, n, reason) = ''.join(p[0] for p in parts), parts[-1]
        if reason == 'error':
            raise HTTPException(500, 'the model failed on this request')
        body = {'message': {'role': 'assistant', 'content': text}} if chat else {'text': text}
        return {**base, 'choices': [{'index': 0, 'finish_reason': reason, **body}], 'usage': usage(n)}

    async def events():
        """Server-sent events: one `data: {...}` line per piece of text, then `data: [DONE]`."""
        async for text, n, reason in pieces(job):
            if text or reason:
                body = {'delta': {'content': text} if text else {}} if chat else {'text': text}
                yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'finish_reason': reason, **body}]})}\n\n"
        if (r.stream_options or {}).get('include_usage'):
            yield f"data: {json.dumps({**base, 'choices': [], 'usage': usage(n)})}\n\n"
        yield 'data: [DONE]\n\n'

    return StreamingResponse(events(), media_type='text/event-stream')


@app.post('/v1/completions')
async def completions(r: Completion, request: Request):
    return await respond(r.prompt, r, False, request)


@app.post('/v1/chat/completions')
async def chat_completions(r: Chat, request: Request):
    return await respond(chat_prompt(r.messages), r, True, request)


@app.get('/v1/models')
async def models():
    return {'object': 'list', 'data': [{'id': REPO, 'object': 'model', 'created': 0, 'owned_by': 'llm-serve'}]}


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000, log_level='warning')
