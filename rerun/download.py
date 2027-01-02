"""Run python download.py FAMILY [--roles edge,end]. Only public ModelScope inference files are used."""
import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from urllib.request import Request, urlopen

from config import MODELS, family

API = "https://www.modelscope.cn/api/v1/models/{}/repo"
INDEX = "model.safetensors.index.json"


def manifest(spec):
    url = API.format(spec["id"])
    with urlopen(url + "/files?Revision=master&Recursive=true", timeout=60) as r:
        rows = json.load(r)["Data"]["Files"]
    files = {}
    for row in rows:
        name = row["Path"]
        if "/" in name or row["Type"] != "blob":
            continue
        if name in ("config.json", "generation_config.json", INDEX, "merges.txt",
                    "vocab.json", "special_tokens_map.json", "chat_template.jinja") or (
                name.startswith("tokenizer") or
                name.startswith("model") and name.endswith(".safetensors")):
            files[name] = row
    if "config.json" not in files or not ({INDEX, "model.safetensors"} & files.keys()):
        raise ValueError(f"Incomplete file list for {spec['id']}")
    return files


def size(path):
    return path.stat().st_size if path.exists() else 0


def fetch(job):
    spec, name, row = job
    path = spec["folder"] / name
    n = row["Size"]
    if size(path) == n:
        return
    tmp = path.with_suffix(path.suffix + ".part")
    url = API.format(spec["id"]) + "?Revision=master&FilePath=" + name
    for attempt in range(4):
        try:
            offset = size(tmp)
            if offset >= n:
                offset = 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with urlopen(Request(url, headers=headers), timeout=90) as r:
                # ModelScope can return a partial response with HTTP 200.
                content_range = r.headers.get("Content-Range")
                if content_range or r.status == 206:
                    if content_range != f"bytes {offset}-{n-1}/{n}":
                        raise IOError(f"Wrong Content-Range for {name}: {content_range}")
                else:
                    offset = 0
                with tmp.open("ab" if offset else "wb") as out:
                    shutil.copyfileobj(r, out, 1024**2)
            if size(tmp) != n:
                raise IOError(f"{name}: got {size(tmp)} bytes, expected {n}")
            if row.get("Sha256"):
                with tmp.open("rb") as f:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: f.read(1024**2), b""):
                        digest.update(chunk)
                    if digest.hexdigest() != row["Sha256"]:
                        tmp.unlink()
                        raise IOError(f"SHA256 mismatch: {name}")
            tmp.replace(path)
            print(name, n, flush=True)
            return
        except (OSError, IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def verify(folder, files):
    for name, row in files.items():
        if size(folder / name) != row["Size"]:
            raise ValueError(f"ModelScope size mismatch: {folder / name}")
    if INDEX in files:
        index = json.loads((folder / INDEX).read_text())
        shards = set(index["weight_map"].values())
        if shards != {name for name in files if name.endswith(".safetensors")}:
            raise ValueError(f"Shard list differs from index: {folder}")
        payload = 0
        for shard in shards:
            with (folder / shard).open("rb") as f:
                payload += files[shard]["Size"] - 8 - int.from_bytes(f.read(8), "little")
        if payload != index["metadata"]["total_size"]:
            raise ValueError(f"Tensor bytes differ from index: {folder} ({payload})")


def download(name, roles=None):
    plans = [(s, manifest(s)) for r, s in family(name).items() if roles is None or r in roles]
    root = plans[0][0]["folder"].parent
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(s, k, row) for s, files in plans for k, row in files.items()]
    need = 0
    for spec, key, row in jobs:
        path = spec["folder"] / key
        if size(path) != row["Size"]:
            partial = size(path.with_suffix(path.suffix + ".part"))
            need += row["Size"] - (partial if partial < row["Size"] else 0)
    free = shutil.disk_usage(root).free
    print(f"{need} bytes to download, {free} bytes free", flush=True)
    if need > free:
        raise OSError(f"Not enough space under {root}")
    for spec, _ in plans:
        spec["folder"].mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, jobs))
    for spec, files in plans:
        verify(spec["folder"], files)
        print("verified", spec["id"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=MODELS)
    parser.add_argument("--roles", type=lambda s: s.split(","), help="default: all; a machine only needs the models it runs")
    args = parser.parse_args()
    download(args.family, args.roles)
