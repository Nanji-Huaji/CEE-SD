"""Compare native-clock margins and the residual margin after main20 substitution."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    panels = defaultdict(dict)
    with (HERE / "main20/estimates.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            panels[r["family"], r["task"]][r["method"]] = r
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        [
            "family",
            "task",
            "baseline",
            "cee_tokens_over_baseline_tokens",
            "native_margin_s_per_80",
            "conditional_margin_s_per_80",
            "conditional_margin_s_per_decode",
            "criterion",
        ]
    )
    for (family, task), methods in panels.items():
        cee = methods["cee"]
        for method, baseline in methods.items():
            if method == "cee":
                continue
            n = int(cee["tokens"])
            ratio = n / int(baseline["tokens"])
            # At fixed token counts, CEE is faster iff T_cee < ratio * T_base.
            native = n * (
                1 / float(baseline["a800_wan20_tok_s"])
                - 1 / float(cee["a800_wan20_tok_s"])
            )
            remaining = per_decode = None
            if cee["wan20_tok_s"]:
                remaining = (
                    native + ratio * float(baseline["delta_s"]) - float(cee["delta_s"])
                )
                per_decode = remaining / int(cee["decodes"])
            writer.writerow(
                [
                    family,
                    task,
                    method,
                    ratio,
                    native,
                    remaining,
                    per_decode,
                    "CEE faster iff extra_cee_s - token_ratio * extra_baseline_s "
                    "< margin from the corresponding fixed trajectory; "
                    "positive means CEE leads.",
                ]
            )


if __name__ == "__main__":
    main()
