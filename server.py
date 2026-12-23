"""
Checkpoint 7: ready to be run and watched like a real service (GET /health and GET /metrics).

    uv run server.py                         # point any OpenAI client at http://127.0.0.1:8000/v1
    uv run server.py --prefix 0 --piece 0    # as in checkpoint 4: read every prompt from the start, in one go
    uv run server.py --host 0.0.0.0          # in a container: accept visitors from outside it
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
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream
import metrics
from engine import Engine
from model import REPO, load

parser = argparse.ArgumentParser()
parser.add_argument('--seats', type=int, default=32, help='most conversations at once, if memory allows')
parser.add_argument('--line', type=int, default=8, help='most people waiting; anyone after that is told to try again')
parser.add_argument('--prefix', type=int, default=4096, help='tokens of already read text to remember (112 KB each); 0 = none')
parser.add_argument('--piece', type=int, default=512, help='read at most this many prompt tokens between two steps; 0 = no limit')
parser.add_argument('--cells', type=int, default=16384, help='memory for conversations, in tokens; 16384 = 1.9 GB (twice that on a CPU)')
parser.add_argument('--stuck', type=int, default=60, help='seconds without progress, with work to do, before /health fails')
parser.add_argument('--breakable', action='store_true', help='for failure tests: POST /break makes the model hang forever')
parser.add_argument('--host', default='127.0.0.1', help='127.0.0.1 = only this computer can connect')
args = parser.parse_args()
STARTED = time.time()
MAX_LEN = min(4096, args.cells)  # prompt + answer, in tokens
model, tok = load()
engine = Engine(model, args.seats, args.cells, prefix_cells=args.prefix)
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
    came: float = field(default_factory=time.perf_counter)

    def finish(self, reason):
        self.done = True
        self.out.put_nowait(reason)


waiting, arrived = deque(), asyncio.Event()
progress = {'busy': False, 'last': 0.0}  # is there work, and when did the scheduler last get something done?


def deliver(job, t):
    """Pass one new token on to whoever asked, and notice when the answer is complete."""
    if job.done:
        return
    if t == EOS and not job.ignore_eos:
        return job.finish('stop')
    if job.n == 0:
        metrics.observe('first_token_seconds', time.perf_counter() - job.came)
    metrics.add('output_tokens_total')
    job.n += 1
    job.out.put_nowait(t)
    if job.n == job.max_tokens:
        job.finish('length')


async def scheduler():
    loop, seated, reading, log = asyncio.get_running_loop(), [], None, None

    def on_gpu(f, *args):
        return loop.run_in_executor(gpu, f, *args)

    while True:
        try:
            progress.update(busy=True, last=time.perf_counter())
            # 1. leave: finished answers, and people who hung up, free their seats
            for seat in reversed(range(len(seated))):
                if seated[seat].done:
                    await on_gpu(engine.leave, seat)
                    seated[seat] = seated[-1]  # the engine moves the last person into the free seat; so do we
                    seated.pop()
            # 2. join: people in line sit down while there is room, strictly in order of arrival. Their prompts are read first,
            #    at most `piece` tokens of them before everyone else gets to write again
            budget = args.piece or float('inf')
            if reading and reading.done:  # they hung up while we were reading
                engine.reading = reading = None
            while budget > 0:
                if not reading:
                    while waiting and waiting[0].done:  # they hung up while in line
                        waiting.popleft()
                    if not waiting or not engine.room(len(waiting[0].ids) + waiting[0].max_tokens):
                        break
                    reading = waiting.popleft()
                    log = log or {'start': time.perf_counter(), 'steps': 0, 'tokens': 0, 'jobs': 0, 'most_seated': 0,
                                  'prompt_tokens': 0, 'known_tokens': 0}
                    known = await on_gpu(engine.start, reading.ids, reading.max_tokens, reading.temperature)
                    log['prompt_tokens'], log['known_tokens'] = log['prompt_tokens'] + len(reading.ids), log['known_tokens'] + known
                    metrics.add('prompt_tokens_total', len(reading.ids))
                    metrics.add('remembered_tokens_total', known)
                left = len(reading.ids) - engine.reading['done']
                token = await on_gpu(engine.read, min(budget, left))
                budget -= left
                if token is not None:
                    job, reading = reading, None
                    seated.append(job)
                    log['jobs'], log['most_seated'] = log['jobs'] + 1, max(log['most_seated'], len(seated))
                    deliver(job, token)
            if not seated:
                if reading:
                    continue
                if log:  # how full was the table? One line each time it empties
                    log['seconds'] = time.perf_counter() - log.pop('start')
                    print(json.dumps(log), flush=True)
                    log = None
                arrived.clear()
                if not waiting:
                    progress['busy'] = False
                    await arrived.wait()
                continue
            # 3. step: one more token for everyone
            if not all(j.done for j in seated):
                log['steps'], log['tokens'] = log['steps'] + 1, log['tokens'] + len(seated)
                start = time.perf_counter()
                tokens = await on_gpu(engine.step)
                metrics.observe('step_seconds', time.perf_counter() - start)
                for job, t in zip(seated, tokens):
                    deliver(job, t)
        except Exception:  # one bad request must not stop the server
            traceback.print_exc()
            for job in seated + [reading] * bool(reading):
                if not job.done:
                    job.finish('error')
            seated.clear()
            reading = None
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
    decoder, n, t = DecodeStream(skip_special_tokens=True), 0, None
    try:
        while isinstance(t := await job.out.get(), int):
            n += 1
            yield decoder.step(tok, t) or '', n, None
        yield '', n, t
    finally:
        job.done = True  # finished, or they hung up
        metrics.add(f'requests_total{{result="{t if isinstance(t, str) else "gone"}"}}')
        metrics.observe('request_seconds', time.perf_counter() - job.came)


async def watch(request, job):
    """Someone waiting for a whole answer can hang up too. (For streams, FastAPI stops `pieces` by itself.)"""
    while not await request.is_disconnected():
        await asyncio.sleep(0.1)
    job.finish('gone')


async def respond(prompt, r, chat, request):
    ids = tok.encode(prompt).ids
    if len(ids) + r.max_tokens > MAX_LEN:
        metrics.add('requests_total{result="too_long"}')
        raise HTTPException(400, f'{len(ids)} prompt tokens + {r.max_tokens} max_tokens is over the limit of {MAX_LEN}')
    if sum(not j.done for j in waiting) >= args.line:  # better a quick no than a wait nobody will sit through
        metrics.add('requests_total{result="refused"}')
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


def quiet():
    """Seconds since the scheduler got something done, 0 when there is nothing to do."""
    return time.perf_counter() - progress['last'] if progress['busy'] else 0.0


@app.get('/health')
async def health():
    """Kubernetes restarts the server when this fails. Busy is fine; busy without getting anywhere is not."""
    if quiet() > args.stuck:
        raise HTTPException(500, f'no progress for {quiet():.0f} s')
    return {'status': 'ok'}


@app.get('/metrics')
async def numbers():
    return PlainTextResponse(metrics.text(
        people_seated=engine.n, people_waiting=sum(not j.done for j in waiting),
        seconds_without_progress=quiet(), started_seconds=STARTED, cells_reserved=sum(engine.need), cells_total=args.cells, prefix_cells_used=sum(len(e[0]) for e in engine.prefixes.entries)))


if args.breakable:
    @app.post('/break')
    async def hang():
        gpu.submit(time.sleep, 10 ** 6)  # the web server stays up, but the model never answers again
        return {'status': 'the model now hangs'}


if __name__ == '__main__':
    uvicorn.run(app, host=args.host, port=8000, log_level='warning')
