"""Real models, real processes: python tests/smoke_gpu.py. Text of every policy against greedy decoding; traces against live runs.
Batches of different width round differently in half precision, so a text may leave the greedy one at a tie (gap of a few 1/64).
On one card the cloud and the drafters compete for the GPU, so latencies here mean nothing."""
import multiprocessing as mp, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
from config import family
F = family("tiny")
def make(): from model import Runner; return Runner(F["cloud"], 0)
def main():
    from transformers import AutoTokenizer
    from model import Runner
    c = mp.get_context("spawn"); conn, b = c.Pipe(); p = c.Process(target=core.cloud_loop, args=(b, make), daemon=True); p.start(); assert conn.recv() == "ready"
    L = dict(edge=Runner(F["edge"], 0), small=Runner(F["end"], 0)); core.EOS = Runner_eos = L["edge"].eos; tok = AutoTokenizer.from_pretrained(F["cloud"]["folder"]); N = 48; bad = 0
    P = {k: (.13, .5, -.48) for k in ("E", "M", "S", "Tl", "Te")}; net = core.Net(); print("eos", Runner_eos, L["edge"].guard.check()[0]["process_query"])
    specs = [("T", 7, 5, 0, .6, "B", 0), ("T", 7, 7, 0, .6, "A", 0), ("T", 7, 7, 0, .8, "-", 0), ("E", 12, 0, 0, .6, "B", 0), ("S", 10, 0, 0, .6, "B", 0), ("M", 14, 0, 1, .4, "B", 0)]
    for q in ("What is 17 * 24? Explain step by step.", "Write a Python function that reverses a linked list.", "Reply with the single word: yes"):
        ids = tok.apply_chat_template([dict(role="user", content=q)], add_generation_prompt=True); conn.send(("local", ids, N, None, None)); ar = conn.recv()["output"]
        for s in specs:
            live = core.generate(ids, L, conn, s, P, net, N); tr = core.generate(ids, L, conn, s, P, net, N, trace=True); conn.send(("check", ids, live["output"])); gaps = conn.recv()
            key = lambda r: [(tuple(x["parts"]), x["n"], x["a"], x["hit"]) for x in r["rounds"]]; same = live["output"] == ar; worst = max([g for _, g in gaps], default=0); ok = same or worst <= .0625; bad += not ok
            print("same" if same else "tie " if ok else "WRONG", s, "tokens", len(ar), "rounds", len(live["rounds"]), "hits", sum(x["hit"] for x in live["rounds"]), "same rounds in trace", key(live) == key(tr), "one-pass gaps", gaps, flush=True)
        print(repr(tok.decode(ar))[:110])
    conn.send(("stop",)); p.join(10); print("wrong texts:", bad); return bad
if __name__ == "__main__": sys.exit(bool(main()))
