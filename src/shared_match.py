"""Position-indexed exponential races for an ID-only CEE request."""

import torch

from .sampling import sampling_weights


class SharedRace:
    """Every role races its *own* probabilities against the same noise row.

    The Target choice at position i is a function of its accepted prefix and
    row i alone. Lookahead may inspect future rows, so a rollback MUST replay
    those same rows: redrawing until a proposal matches would bias the output.
    The seed is sent once per link. Each device regenerates pages locally and
    never receives vocabulary-sized tensors from another device. Coupling quality
    depends on identical RNG kernels; differing implementations still leave the
    Target as the sole authority for every committed ID.
    """

    PAGE = 32

    def __init__(self, prompt_length: int):
        self.start = prompt_length
        self.seed = int(torch.empty((), device="cpu", dtype=torch.long).random_().item())
        self.pages = {}

    def _page(self, rows, number):
        key = rows.device, rows.size(-1)
        pages = self.pages.setdefault(key, {})
        if number not in pages:
            # Fixed shape, seed and device. Never shift a stream according to
            # draft length, whether a previous round rolled back, or model role.
            if len(pages) >= 2:
                del pages[next(iter(pages))]
            gen = torch.Generator(device=rows.device)
            gen.manual_seed((self.seed + number * 0x9E3779B97F4A7C15) % (1 << 64))
            noise = torch.empty((self.PAGE, rows.size(-1)), device=rows.device, dtype=torch.float32)
            pages[number] = noise.exponential_(generator=gen).clamp_min_(torch.finfo(torch.float32).tiny)
        return pages[number]

    def sample(self, rows, position):
        # argmax p_i / E_i has categorical law p, E_i iid Exp(1).
        if position < self.start or rows.ndim != 2 or not len(rows):
            raise ValueError("Invalid shared sampling window")
        weights = sampling_weights(rows)
        offset = 0
        while offset < len(weights):
            page, first = divmod(position + offset - self.start, self.PAGE)
            count = min(self.PAGE - first, len(weights) - offset)
            weights[offset:offset + count].div_(self._page(rows, page)[first:first + count])
            offset += count
        return weights.argmax(dim=-1, keepdim=True)
