"""Offline checks against the committed sample and the original exclusion list."""
import json
from pathlib import Path

from prompts import SEED, SOURCES, TASKS

DATA = json.loads((Path(__file__).parents[1] / "prompts.json").read_text(encoding="utf-8"))
ROWS = DATA["rows"]


def test_counts_and_identity():
    assert DATA["seed"] == SEED and DATA["sources"] == SOURCES
    assert len(ROWS) == len({r["qid"] for r in ROWS}) == len({r["text"] for r in ROWS}) == 120
    for row in ROWS:
        task, number = row["qid"].split("/")
        assert task == row["task"]
        assert int(number) in {"gsm8k": range(1319), "humaneval": range(164),
                               "mt_bench": range(81, 161)}[task]
        assert row["text"].strip()


def test_exclusions():
    # Frozen zero-based oldqids.txt, so this test also works away from the lab.
    old = {
        "gsm8k": [53, 60, 63, 77, 95, 123, 158, 260, 262, 265, 284, 296, 297, 317, 319, 340, 439, 443,
                  459, 487, 492, 508, 546, 686, 759, 775, 841, 851, 868, 897, 1114, 1136, 1213, 1262, 1264, 1282],
        "humaneval": [5, 7, 24, 37, 40, 41, 44, 46, 49, 50, 51, 54, 56, 62, 63, 67, 70, 71, 72,
                      73, 82, 86, 94, 95, 98, 104, 108, 115, 116, 119, 138, 145, 150, 151, 154, 155],
        "mt_bench": [3, 4, 6, 9, 11, 12, 17, 18, 25, 27, 28, 29, 31, 32, 35, 36, 39, 40, 42,
                     43, 45, 46, 51, 52, 53, 54, 59, 60, 64, 65, 67, 70, 71, 74, 77],
    }
    expected = {f"{task}/{i + (81 if task == 'mt_bench' else 0)}" for task in old for i in old[task]}
    assert DATA["excluded"] == sorted(expected)
    assert expected.isdisjoint(r["qid"] for r in ROWS)


def test_balanced_prefixes():
    assert TASKS == ("gsm8k", "humaneval", "mt_bench")
    for split, n in (("dev", 8), ("test", 32)):
        group = [r for r in ROWS if r["split"] == split]
        assert [r["task"] for r in group] == list(TASKS) * n
        # FastChat assigns consecutive blocks of ten IDs to the eight categories.
        cats = [(int(r["qid"].split("/")[1]) - 81) // 10 for r in group[2::3]]
        assert sorted(cats[:8]) == list(range(8))
        assert cats == cats[:8] * (n // 8)
