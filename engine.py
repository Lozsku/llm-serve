"""
The engine: a table with a fixed number of seats, one conversation per seat.

Every step writes one more token for everyone seated. People can join or leave between steps. Each seat is a row of the KV
cache with its own length, so nobody needs filler to match the others. Occupied rows are always the first `n`, so the GPU
only works on those.
"""
import torch


class Engine:
    def __init__(self, model, seats, columns):
        self.model, self.seats, self.columns = model, seats, columns
        self.device = model.embed_tokens.weight.device
        self.cache = model.new_cache(seats, columns)
        self.clear()

    def clear(self):
        self.last, self.length, self.temperature = [], [], []  # per seat: newest token, tokens in the cache, setting

    @property
    def n(self):
        return len(self.last)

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
    def join(self, ids, temperature=0.0):
        """Take the next free seat: read the whole prompt and return the first token of the answer."""
        assert self.n < self.seats and len(ids) < self.columns
        token = self.run([ids], self.n, self.n + 1, [0], [temperature])[0]
        self.last.append(token)
        self.length.append(len(ids))
        self.temperature.append(temperature)
        return token

    @torch.inference_mode()
    def step(self):
        """One more token for every occupied seat."""
        self.last = self.run([[t] for t in self.last], 0, self.n, self.length, self.temperature)
        # a finished answer that keeps its seat (static batching) stays in the last column instead of running off the end
        self.length = [min(n + 1, self.columns - 1) for n in self.length]
        return self.last

    @torch.inference_mode()
    def leave(self, seat):
        """Free a seat. Whoever sits last moves into it, so occupied seats stay together."""
        end = self.n - 1
        if seat != end:
            for k, v in self.cache:
                for a in (k, v):
                    a[seat, :, :self.length[end]] = a[end, :, :self.length[end]]
        for values in (self.last, self.length, self.temperature):
            values[seat] = values[end]
            values.pop()


def generate(model, ids, max_tokens, temperature=0.0):
    """Answer one prompt, yielding one token id at a time."""
    engine = Engine(model, 1, len(ids) + max_tokens)
    yield engine.join(ids, temperature)
    for _ in range(max_tokens - 1):
        yield engine.step()[0]
