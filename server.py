"""
Checkpoint 1: answers stream word by word, in OpenAI's format. Still one request at a time.

    uv run server.py          # http://127.0.0.1:8000/docs, or point any OpenAI client at http://127.0.0.1:8000/v1
"""
import asyncio
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from tokenizers.decoders import DecodeStream
from model import REPO, generate, load

MAX_LEN = 4096  # prompt + answer, in tokens
app = FastAPI(title='llm-serve')
model, tok = load()
EOS = tok.token_to_id('<|im_end|>')
one_at_a_time = asyncio.Lock()  # the whole "scheduler": first come, first served
gpu = ThreadPoolExecutor(1)     # only this thread touches the model, so two steps can never overlap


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
    loop, decoder, n = asyncio.get_running_loop(), DecodeStream(skip_special_tokens=True), 0
    async with one_at_a_time:
        tokens = generate(model, ids, r.max_tokens, r.temperature)
        while (t := await loop.run_in_executor(gpu, next, tokens, None)) is not None:
            if t == EOS and not r.ignore_eos:
                yield '', n, 'stop'
                return
            n += 1
            yield decoder.step(tok, t) or '', n, None
        yield '', n, 'length'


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
