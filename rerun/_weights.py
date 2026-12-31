"""Torch-only checkpoint handling, imported lazily by Runner."""
import json
import os
import platform
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

DEQUANTIZE_AT = 256  # flattened tokens, as in vLLM 0.9.2
GROUP = 128


def load_ops():
    path = Path(os.getenv("SD_AWQ_LIB", "~/sd-exp/lib/_C.abi3.so")).expanduser()
    try:
        torch.ops.load_library(str(path))
        torch.ops._C.awq_gemm
        torch.ops._C.awq_dequantize
    except (OSError, RuntimeError, AttributeError) as e:
        hint = ("run get_awq_op.sh" if platform.machine() == "x86_64" else
                "no vLLM 0.9.2 wheel for this architecture, supply a native build")
        raise RuntimeError(f"Cannot load AWQ ops from {path} on {platform.machine()}: {e}. "
                           f"Set SD_AWQ_LIB or {hint}. BF16 needs no AWQ library.") from e
    return str(path)


class AwqLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        k, n = linear.in_features, linear.out_features
        if k % GROUP or n % 8:
            raise ValueError(f"Unsupported AWQ GEMM dimensions {k} x {n}")
        for name, shape, dtype in (
            ("qweight", (k, n // 8), torch.int32),
            ("qzeros", (k // GROUP, n // 8), torch.int32),
            ("scales", (k // GROUP, n), torch.float16),
        ):
            self.register_buffer(name, torch.empty(shape, device="meta", dtype=dtype))
        self.bias = linear.bias

    def unpack(self):
        return torch.ops._C.awq_dequantize(self.qweight, self.scales, self.qzeros, 0, 0, 0)

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        if flat.shape[0] >= DEQUANTIZE_AT:
            y = flat @ self.unpack()
        else:
            y = torch.ops._C.awq_gemm(flat, self.qweight, self.scales, self.qzeros, 8)
        if self.bias is not None:
            y.add_(self.bias)
        return y.view(*x.shape[:-1], -1)


def audit_projection(proj):
    # Reconstruct the first 128 columns independently, then compare GEMM to FP32.
    shifts = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], device=proj.qweight.device) * 4

    def unpack(x):
        return ((x[:, :16, None] >> shifts) & 15).flatten(1)

    truth = (unpack(proj.qweight) - unpack(proj.qzeros).repeat_interleave(GROUP, 0)).float()
    truth *= proj.scales[:, :128].float().repeat_interleave(GROUP, 0)
    full = proj.unpack()
    d = ((truth - full[:, :128]).norm() / truth.norm()).item()
    rng = torch.Generator(device=truth.device).manual_seed(0)
    x = torch.randn((4, truth.shape[0]), device=truth.device, dtype=torch.float16, generator=rng)
    a = proj(x).float()
    b = x.float() @ full.float()
    if proj.bias is not None:
        b += proj.bias.float()
    g = ((a - b).norm() / b.norm()).item()
    if not (d < 0.006 and g < 0.012):
        raise RuntimeError(f"AWQ audit failed: dequant_rel={d}, gemm_rel={g}")
    return dict(dequant_rel=d, gemm_rel=g)


def skeleton(folder, kind):
    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    if cfg.model_type not in ("qwen2", "llama") or kind not in ("awq", "bf16"):
        raise ValueError(f"Unsupported architecture or kind: {cfg.model_type}/{kind}")
    quant = getattr(cfg, "quantization_config", None)
    if kind == "awq":
        required = dict(bits=4, group_size=GROUP, zero_point=True, version="gemm", quant_method="awq")
        if not quant or any(quant.get(k) != v for k, v in required.items()):
            raise ValueError(f"Expected AWQ {required}, found {quant}")
        if cfg.tie_word_embeddings:
            raise ValueError("Tied embeddings unsupported for AWQ")
        del cfg.quantization_config  # keep Transformers from repacking the checkpoint
    elif quant:
        raise ValueError("BF16 requested for a quantized checkpoint")
    dtype = torch.float16 if quant else torch.bfloat16
    with torch.device("meta"):
        net = AutoModelForCausalLM.from_config(cfg, torch_dtype=dtype, attn_implementation="sdpa")
    layers = net.model.layers
    if len(layers) != cfg.num_hidden_layers or not layers or getattr(net.model, "has_sliding_layers", False):
        raise ValueError("Expected all configured decoder layers with full causal attention")
    if quant:
        exclude = quant.get("modules_to_not_convert") or []
        for name, module in list(net.named_modules()):
            if not name.startswith("model.layers.") or not isinstance(module, nn.Linear):
                continue
            if not any(f".{key}." in f".{name}." for key in exclude):
                net.set_submodule(name, AwqLinear(module))
    return net


def checkpoint(folder, net):
    expected = net.state_dict()
    index = folder / "model.safetensors.index.json"
    total_size = None
    if index.exists():
        data = json.loads(index.read_text())
        if not isinstance(data, dict) or not isinstance(data.get("metadata", {}), dict):
            raise ValueError(f"Invalid checkpoint index: {index}")
        total_size = data.get("metadata", {}).get("total_size")
        mapping = data.get("weight_map")
        if not isinstance(mapping, dict) or any(
            not isinstance(s, str) or Path(s).name != s or not s.endswith(".safetensors")
            for s in mapping.values()
        ):
            raise ValueError(f"Invalid weight_map in {index}")
    else:
        with safe_open(folder / "model.safetensors", framework="pt") as f:
            mapping = dict.fromkeys(f.keys(), "model.safetensors")
    if net.config.tie_word_embeddings and "lm_head.weight" not in mapping:
        del expected["lm_head.weight"]
    count = sum(isinstance(m, AwqLinear) for m in net.modules())
    actual = sum(k.endswith(".qweight") for k in mapping)
    if actual != count:
        raise ValueError(f"Index has {actual} quantized projections, expected {count}")
    missing, extra = expected.keys() - mapping.keys(), mapping.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Index mismatch: missing {sorted(missing)[:4]}, extra {sorted(extra)[:4]}")
    total = sum(t.nbytes for t in expected.values())
    if total_size is not None and total_size != total:
        raise ValueError(f"Index total_size differs from expected {total} tensor bytes")
    return mapping


def layer_number(name, n):
    if name.startswith("model.layers."):
        return int(name.split(".")[2])
    return n - 1 if name.startswith(("model.norm.", "lm_head.")) else 0


def layer_bytes(net, mapping, multi):
    # Charge the embedding and final head to their adjacent layers. A tied head
    # stored only once needs a second copy when the endpoints live on different GPUs.
    sizes = [0] * len(net.model.layers)
    for name, t in net.state_dict().items():
        if name == "lm_head.weight" and name not in mapping and not multi:
            continue
        sizes[layer_number(name, len(sizes))] += t.nbytes
    sizes[0] += net.model.rotary_emb.inv_freq.nbytes
    return sizes


def materialize(net, folder, mapping, placement):
    expected = net.state_dict()
    state = {}
    for shard in sorted(set(mapping.values())):
        with safe_open(folder / shard, framework="pt", device="cpu") as f:
            if set(f.keys()) != {k for k, v in mapping.items() if v == shard}:
                raise ValueError(f"Tensor names in {shard} differ from index")
            for name in f.keys():
                t = f.get_tensor(name)
                ref = expected[name]
                if t.shape != ref.shape or t.dtype != ref.dtype:
                    raise ValueError(f"{name}: got {t.shape} {t.dtype}, expected {ref.shape} {ref.dtype}")
                device = placement[layer_number(name, len(placement))]
                state[name] = t.to(device, non_blocking=True)
    if "lm_head.weight" not in state and net.config.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"].to(placement[-1])
    net.load_state_dict(state, strict=True, assign=True)
    body = net.model
    body.rotary_emb = type(body.rotary_emb)(net.config, device=placement[0])
    for name, t in (*net.named_parameters(), *net.named_buffers()):
        device = placement[layer_number(name, len(placement))]
        if t.is_meta or t.device != device:
            raise RuntimeError(f"{name} left on {t.device}, expected {device}")
    return net.eval().requires_grad_(False)


def audit(net):
    results = {}
    layers = net.model.layers
    for i in sorted({0, len(layers) - 1}):
        proj = next((p for p in layers[i].modules() if isinstance(p, AwqLinear)), None)
        if proj is None:
            results[i] = {"skipped": "entire layer excluded"}
            continue
        with torch.cuda.device(proj.qweight.device):
            results[i] = audit_projection(proj)
    return results
