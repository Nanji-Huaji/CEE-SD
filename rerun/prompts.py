"""Run python prompts.py to write prompts.json next to this file.

Both rows and excluded use the pinned GSM8K test file's zero-based index
(no ID field), the numeric HumanEval task_id, or MT-Bench question_id.
The recovered runs used zero-based indices. In the old files HumanEval/i
is row i, while MT-Bench row i is question 81+i. In both 48-row measured
panels, grouping MT indices by i//10 gives exactly two of every category.
"""
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
from urllib.request import Request, urlopen

SEED = 20261231
TASKS = ("gsm8k", "humaneval", "mt_bench")
API = "https://api.github.com/repos/"
SOURCES = {
    "gsm8k": dict(
        url=API + "openai/grade-school-math/contents/grade_school_math/data/test.jsonl"
                  "?ref=3101c7d5072418e28b9008a6636bde82a006892c",
        sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "humaneval": dict(
        url=API + "openai/human-eval/contents/data/HumanEval.jsonl.gz"
                  "?ref=b9453e8f1865df0a0057a1383767caa400acfbcf",
        sha256="b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"),
    "mt_bench": dict(
        url=API + "lm-sys/FastChat/contents/fastchat/llm_judge/data/mt_bench/question.jsonl"
                  "?ref=587d5cfa1609a43d192cedb8441cac3c17db105d",
        sha256="119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7"),
}


def fetch(task):
    source = SOURCES[task]
    req = Request(source["url"], headers={"Accept": "application/vnd.github.raw+json"})
    with urlopen(req, timeout=30) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"{task} SHA256 mismatch")
    if task == "humaneval":
        data = gzip.decompress(data)
    return [json.loads(line) for line in data.splitlines()]


def sample(gsm, human, mt, old):
    rng = random.Random(SEED)
    excluded = set()
    for qid in old:
        task, number = qid.split("/")
        excluded.add(f"mt_bench/{81 + int(number)}" if task == "mt_bench" else qid)

    def draw(task, ids, count):
        eligible = sorted(i for i in ids if f"{task}/{i}" not in excluded)
        return rng.sample(eligible, count)

    questions = {
        "gsm8k": {i: r["question"] for i, r in enumerate(gsm)},
        "humaneval": {int(r["task_id"].split("/")[1]): "Complete this Python function.\n\n" + r["prompt"]
                      for r in human},
        "mt_bench": {r["question_id"]: r["turns"][0] for r in mt},
    }
    categories = defaultdict(list)
    for r in mt:
        categories[r["category"]].append(r["question_id"])
    groups = [draw("mt_bench", categories[k], 5) for k in sorted(categories)]
    selected = [draw(task, questions[task], 40) for task in TASKS[:2]]
    selected.append([i for cycle in zip(*groups) for i in cycle])
    rows = []
    for j, triple in enumerate(zip(*selected, strict=True)):
        for task, i in zip(TASKS, triple):
            rows.append(dict(qid=f"{task}/{i}", task=task, split="dev" if j < 8 else "test",
                             text=questions[task][i]))
    return dict(seed=SEED, sources=SOURCES, excluded=sorted(excluded), rows=rows)


if __name__ == "__main__":
    old = Path("~/sd-exp/recovered/oldqids.txt").expanduser().read_text().split()
    result = sample(*(fetch(task) for task in TASKS), old)
    Path(__file__).with_suffix(".json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
