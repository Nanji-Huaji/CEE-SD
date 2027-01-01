#!/usr/bin/env bash
# Use the same SD_AWQ_LIB path at extraction and runtime.
set -euo pipefail
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "vLLM 0.9.2 provides only a Linux x86_64 wheel. Supply a native SD_AWQ_LIB or use BF16." >&2
    exit 1
fi
dest=${SD_AWQ_LIB:-"$HOME/sd-exp/lib/_C.abi3.so"}
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d "$(dirname "$dest")/.awq.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
python3 - "$tmp" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys
import urllib.request
import zipfile

work = Path(sys.argv[1])
with urllib.request.urlopen("https://pypi.org/pypi/vllm/0.9.2/json", timeout=60) as response:
    files = json.load(response)["urls"]
wheel, = [f for f in files if f["filename"].endswith("cp38-abi3-manylinux1_x86_64.whl")]
path = work / "wheel.zip"
with urllib.request.urlopen(wheel["url"], timeout=120) as response, path.open("wb") as out:
    shutil.copyfileobj(response, out, 1024**2)
with path.open("rb") as src:
    digest = hashlib.sha256()
    for chunk in iter(lambda: src.read(1024**2), b""):
        digest.update(chunk)
    if digest.hexdigest() != wheel["digests"]["sha256"]:
        raise SystemExit("vLLM wheel SHA256 mismatch")
with zipfile.ZipFile(path) as archive, archive.open("vllm/_C.abi3.so") as src:
    with (work / "op").open("wb") as out:
        shutil.copyfileobj(src, out, 1024**2)
PY
mv "$tmp/op" "$dest"
(cd "$(dirname "$dest")" && sha256sum "$(basename "$dest")") | tee "$dest.sha256"
