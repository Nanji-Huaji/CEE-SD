"""Replay fixed-route verifier shapes with 7B alone, without timing or drafts."""

import argparse
import json
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.decoder import ModelStore
from eval.eval_gsm8k import Gsm8kTask
from src.baselines.runtime import _build_cache
from src.graph_decode import graph_mode_cache_kwargs
from src.utils import parse_arguments, seed_everything
from tools.arp_gpu_report import load_rows
from tools.arp_rl_experiment import CAPACITY, digest, prompts
from tools.cee_route_experiment import ROUTES, WINDOW, arguments


def replay(cache, x, ids, rounds, fill, *, stop_at=None):
    """Teacher force only the committed context, varying every speculative suffix.

    Keep the original verifier input length per round, then drop all filler.
    Row i predicts ID i+1, so the last commit itself is fed only NEXT round.
    """
    cache.reset_for_new_sample()
    n = x.shape[1]
    cursor = n
    if stop_at is not None and not 0 <= stop_at < len(ids):
        raise ValueError("Invalid first difference")
    # For a fork at position i, do not feed even ID i from the recording.
    limit = n + (len(ids) if stop_at is None else stop_at + 1)
    seq = torch.cat((x, x.new_tensor([ids[: limit - n - 1]])), dim=1)
    for r in rounds:
        size = cursor + r["outer"]
        cursor += r["committed"]
        if not 1 <= r["committed"] <= r["outer"] + 1 or cursor > n + len(ids):
            raise ValueError("Invalid recorded round")
        end = min(cursor, limit) - 1
        dummy = x.new_full((1, size - end), fill)
        cache.forward_context(torch.cat((seq[:, :end], dummy), dim=1))
        cache.rollback(end)
        if stop_at is not None and cursor >= limit:
            return cache.logits_history[0, n - 1 : end]
    if cursor != limit or cache.current_length != cursor - 1:
        raise ValueError("Incomplete committed context")
    return cache.logits_history[0, n - 1 : cursor - 1]


def first_difference(group):
    for pos, choices in enumerate(zip(*(row["gen_ids"] for row in group), strict=True)):
        if len(set(choices)) > 1:
            return pos
    return None


def observation(logits):
    best, second = logits.float().topk(2).values.tolist()
    return {"token": int(logits.argmax()), "gap": best - second}


@torch.no_grad()
def audit(cache, x, group):
    pos = first_difference(group)
    scores = {}
    for row in group:
        ids = row["gen_ids"]
        for fill in (0, 1):
            logits = replay(cache, x, ids, row["rounds"], fill)
            if logits.argmax(-1).tolist() != ids:
                raise RuntimeError(
                    f"Verifier replay differs: {row['index']} {row['route']} {fill=}"
                )
            if pos is not None:
                result = observation(logits[pos])
                fork = replay(cache, x, ids, row["rounds"], fill, stop_at=pos)
                if (
                    scores.setdefault(row["route"], result) != result
                    or observation(fork[-1]) != result
                ):
                    raise RuntimeError("Filler changed the winner or margin")
    if pos is None:
        return None
    # Identical context on all paths before the first difference; check the
    # winner with a single fresh prefill instead of an incremental KV history.
    cache.reset_for_new_sample()
    common = torch.cat((x, x.new_tensor([group[0]["gen_ids"][:pos]])), dim=1)
    cache.forward_context(common)
    return {
        "position": pos,
        "by_route": scores,
        "fresh_prefill": observation(cache.logits_history[0, common.shape[1] - 1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose a single idle GPU")
    opt.out.mkdir(exist_ok=False, parents=True)
    _, argv = arguments(opt.out)
    # In this repo `target_only` still loads all three models; `large` does not.
    argv[argv.index("--eval_mode") + 1] = "large"
    args = parse_arguments(argv)
    seed_everything(args.seed)
    decoder = ModelStore().new_decoder(args, "gsm8k")
    cache = _build_cache(
        decoder.target_model,
        temperature=0,
        top_k=0,
        top_p=0,
        vocab_size=decoder.vocab_size,
        max_length=CAPACITY,
        **graph_mode_cache_kwargs(args, cap=2 * WINDOW + 4),
    )
    prompts_all, _ = prompts(Gsm8kTask(args, decoder.tokenizer))
    path = opt.root / "rows.jsonl"
    rows = [r for r in load_rows(path) if r["repeat"] == 1]
    tests = [(i, p, x) for split, i, p, x, _ in prompts_all if split == "test"]
    if len(rows) != len(tests) * len(ROUTES):
        raise ValueError("Incomplete first pass")
    diffs = {}
    for j, (i, p, x) in enumerate(tests):
        group = rows[j * len(ROUTES) : (j + 1) * len(ROUTES)]
        if any(
            (r["index"], r["prompt_id"], r["route"]) != (i, p, route)
            for r, route in zip(group, ROUTES, strict=True)
        ):
            raise ValueError("Wrong prompt or route")
        result = audit(cache, x.to(cache.device, dtype=torch.long), group)
        if result is not None:
            diffs[i] = result
        print("Verified", i, flush=True)
    output = dict(
        rows_sha256=digest(path),
        per_fill_tokens=sum(len(r["gen_ids"]) for r in rows),
        fills=[0, 1],
        first_differences=diffs,
    )
    (opt.out / "audit.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print("Replayed both fills;", len(diffs), "divergent questions")


if __name__ == "__main__":
    main()
