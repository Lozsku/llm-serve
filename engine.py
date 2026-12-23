"""
The engine: a table where every seat is one conversation.

Every step writes one more token for everyone seated. People can join or leave between steps. Each seat is a row of the KV
cache with its own length, so nobody needs filler to match the others. Occupied rows are always the first `n`, so the GPU
only works on those.

Memory is a fixed budget of cells (one cell holds one token's keys and values, 112 KB). The table is as long as the longest
conversation needs, and has as many seats as then fit: many short conversations, or a few long ones.

A newcomer's prompt is read in the last row of the table, in pieces if asked, so the others can keep writing in between. Text that
was read before is copied from the prefix store instead of being read again.
"""
import torch


class Prefixes:
    """Prompts read recently, with their keys and values. The least recently used are forgotten first."""
    WORTH_IT = 64  # tokens: shorter matches are neither used nor saved

    def __init__(self, cells):
        self.cells, self.entries = cells, []  # [(ids, [(keys, values) per layer])], most recently used last

    def find(self, ids):
        """The longest known beginning of `ids`: (how many tokens, their keys and values)."""
        best, entry = 0, None
        for e in self.entries:
            limit, n = min(len(e[0]), len(ids) - 1), 0  # at least one token has to be read, to predict the next one
            while n < limit and e[0][n] == ids[n]:
                n += 1
            if n > best:
                best, entry = n, e
        if best < self.WORTH_IT:
            return 0, None
        self.entries.remove(entry)
        self.entries.append(entry)
        return best, entry[1]

    def save(self, ids, rows):
        if len(ids) > self.cells:
            return
        self.entries = [e for e in self.entries if e[0] != ids[:len(e[0])]]  # the new one covers these
        while self.entries and sum(len(e[0]) for e in self.entries) + len(ids) > self.cells:
            self.entries.pop(0)
        self.entries.append((ids, [(k[:, :len(ids)].clone(), v[:, :len(ids)].clone()) for k, v in rows]))


class Engine:
    def __init__(self, model, seats, cells, prefix_cells=0):
        self.model, self.seats, self.cells = model, seats, cells
        self.prefixes = Prefixes(prefix_cells)
        self.device = model.embed_tokens.weight.device
        self.cache, self.shape = None, (0, 0)
        self.clear()

    def clear(self):
        # per seat: newest token, tokens in the cache, temperature, and the most tokens it can ever need
        self.last, self.length, self.temperature, self.need = [], [], [], []
        self.reading = None  # the newcomer whose prompt is being read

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
    def start(self, ids, max_tokens, temperature=0.0):
        """Begin with a newcomer: make room and copy the part of the prompt we already know. Returns how many tokens that was."""
        shape = self.room(len(ids) + max_tokens)
        assert shape and not self.reading, 'no room: call room() first'
        if shape != self.shape:
            self.reshape(shape)
        known, rows = self.prefixes.find(ids)
        if known:
            for (k, v), (old_k, old_v) in zip(self.cache, rows):
                k[-1, :, :known], v[-1, :, :known] = old_k[:, :known], old_v[:, :known]
        self.reading = {'ids': ids, 'done': known, 'known': known, 'temperature': temperature, 'need': len(ids) + max_tokens}
        return known

    @torch.inference_mode()
    def read(self, most=None):
        """Read up to `most` more tokens of the newcomer's prompt. At its end they sit down: returns the first token of the answer."""
        r, last = self.reading, self.shape[0] - 1
        piece = r['ids'][r['done']:][:most]
        token = self.run([piece], last, last + 1, [r['done']], [r['temperature']])[0]
        r['done'] += len(piece)
        if r['done'] < len(r['ids']):
            return None
        n, length = self.n, len(r['ids'])
        if length - r['known'] >= Prefixes.WORTH_IT:
            self.prefixes.save(r['ids'], [(k[last], v[last]) for k, v in self.cache])
        if n != last:
            for k, v in self.cache:
                k[n, :, :length], v[n, :, :length] = k[last, :, :length], v[last, :, :length]
        self.last.append(token)
        self.length.append(length)
        self.temperature.append(r['temperature'])
        self.need.append(r['need'])
        self.reading = None
        return token

    def join(self, ids, max_tokens, temperature=0.0):
        """Read a whole prompt in one go."""
        self.start(ids, max_tokens, temperature)
        return self.read()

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
