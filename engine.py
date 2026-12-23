"""
The engine: a table where every seat is one conversation.

Every step writes one more token for everyone seated. People can join or leave between steps. Each seat is a row of the KV
cache with its own length, so nobody needs filler to match the others. Occupied rows are always the first `n`, so the GPU
only works on those.

Memory is a fixed budget of cells (one cell holds one token's keys and values, 112 KB). The table is as long as the longest
conversation needs, and has as many seats as then fit: many short conversations, or a few long ones.
"""
import torch


class Engine:
    def __init__(self, model, seats, cells):
        self.model, self.seats, self.cells = model, seats, cells
        self.device = model.embed_tokens.weight.device
        self.cache, self.shape = None, (0, 0)
        self.clear()

    def clear(self):
        # per seat: newest token, tokens in the cache, temperature, and the most tokens it can ever need
        self.last, self.length, self.temperature, self.need = [], [], [], []

    @property
    def n(self):
        return len(self.last)

    def room(self, need):
        """The table (seats, columns) that would fit one more conversation of `need` tokens, or None if it has to wait."""
        columns = -(-max(self.need + [need]) // 256) * 256
        seats = min(self.seats, self.cells // columns)
        return (seats, columns) if self.n < seats else None

    def reshape(self, shape):
        """Swap the table for one of another shape, one layer at a time so there are never two whole tables in memory."""
        used = max(self.length, default=0)
        cache, self.cache = self.cache or [None] * len(self.model.layers), []
        for i, old in enumerate(cache):
            new = self.model.new_layer_cache(*shape)
            if self.n:
                for a, b in zip(new, old):
                    a[:self.n, :, :used] = b[:self.n, :, :used]
            cache[i] = None
            self.cache.append(new)
        self.shape = shape
        if self.device.type == 'mps':
            torch.mps.empty_cache()

    def run(self, ids, first, end, lengths, temperatures):
        """One pass of the model over rows first..end. Returns the next token for each."""
        rows = [(k[first:end], v[first:end]) for k, v in self.cache]
        self.logits = self.model(torch.tensor(ids, device=self.device), rows, lengths)
        x = self.logits.argmax(-1, keepdim=True)
        if any(temperatures):
            t = torch.tensor(temperatures, device=self.device)[:, None]
            odds = torch.softmax(self.logits.float() / t.clamp(min=0.01), -1)
            x = torch.where(t > 0, torch.multinomial(odds, 1), x)
        return x[:, 0].tolist()  # waits for the GPU, so timings taken after this are real

    @torch.inference_mode()
    def join(self, ids, max_tokens, temperature=0.0):
        """Take the next free seat: read the whole prompt and return the first token of the answer."""
        shape = self.room(len(ids) + max_tokens)
        assert shape, 'no room: call room() first'
        if shape != self.shape:
            self.reshape(shape)
        token = self.run([ids], self.n, self.n + 1, [0], [temperature])[0]
        self.last.append(token)
        self.length.append(len(ids))
        self.temperature.append(temperature)
        self.need.append(len(ids) + max_tokens)
        return token

    @torch.inference_mode()
    def step(self):
        """One more token for every occupied seat."""
        self.last = self.run([[t] for t in self.last], 0, self.n, self.length, self.temperature)
        self.length = [n + 1 for n in self.length]
        return self.last

    @torch.inference_mode()
    def leave(self, seat):
        """Free a seat. Whoever sits last moves into it, so occupied seats stay together."""
        end = self.n - 1
        if seat != end:
            for k, v in self.cache:
                for a in (k, v):
                    a[seat, :, :self.length[end]] = a[end, :, :self.length[end]]
        for values in (self.last, self.length, self.temperature, self.need):
            values[seat] = values[end]
            values.pop()


def generate(model, ids, max_tokens, temperature=0.0):
    """Answer one prompt, yielding one token id at a time."""
    engine = Engine(model, 1, len(ids) + max_tokens + 256)
    yield engine.join(ids, max_tokens, temperature)
    for _ in range(max_tokens - 1):
        yield engine.step()[0]
