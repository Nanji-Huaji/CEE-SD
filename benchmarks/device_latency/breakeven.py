"""CPU algebra, no fitted timings. Positive margin means CEE can absorb that differential penalty."""

import csv, sys
from collections import defaultdict
from pathlib import Path

p = Path(__file__).resolve().with_name("hardware_reference.csv")
groups = defaultdict(dict)
with p.open() as f:
    for r in csv.DictReader(f):
        groups[(r["family"], r["dataset"])][r["method"]] = r
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "family",
        "task",
        "baseline",
        "cee_tokens_over_baseline_tokens",
        "allowable_extra_cee_minus_scaled_extra_baseline_s_per_80",
        "margin_s_per_request",
        "criterion",
    ]
)
for (family, task), g in groups.items():
    assert len(g) == 8
    c = g["cee"]
    a = float(c["tokens"]) / float(c["a800_simulated_protocol_tok_s"])
    for k in ("static", "dssd", "dsd", "tk_slt", "cuhlm"):
        r = g[k]
        rat = float(c["tokens"]) / float(r["tokens"])
        b = float(r["tokens"]) / float(r["a800_simulated_protocol_tok_s"])
        limit = rat * b - a
        w.writerow(
            [
                family,
                task,
                k,
                rat,
                limit,
                limit / 80,
                "CEE faster iff Dcee - token_ratio * Dbaseline < margin; D=deployment protocol seconds minus A800 protocol seconds at fixed trajectory.",
            ]
        )
