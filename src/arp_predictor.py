"""Greedy, stage-specific acceptance probabilities from pre-sampling logits."""

import math
from dataclasses import dataclass

import torch

from .acc_head_registry import canonicalize_model_name

FORMAT = "greedy-margin-entropy-v1"


def model_pair(args, stage: str) -> tuple[str, str]:
    roles = ("little", "draft") if stage == "little" else ("draft", "target")

    def alias(role):
        meta = getattr(args, "_model_provenance", {}).get(role, {})
        return canonicalize_model_name(
            meta.get("alias") or getattr(args, role + "_model")
        )

    return alias(roles[0]), alias(roles[1])


def token_features(
    logits: torch.Tensor, row_entropy: torch.Tensor | None = None
) -> tuple[float, float]:
    """Use only the row that generated this token, never the prefill mean or q."""
    row = logits[0, -1]
    top = row.topk(2).values.float()
    if row_entropy is None:
        logp = row.float().log_softmax(-1)
        row_entropy = -(logp.exp() * logp).sum()
    # One small host read instead of a separate sync for each statistic.
    first, second, entropy = torch.cat((top, row_entropy.reshape(1))).tolist()
    margin = first - second
    if not (math.isfinite(margin) and math.isfinite(entropy) and entropy >= 0):
        raise ValueError("Invalid ARP features from raw logits")
    return margin, entropy


@dataclass(frozen=True)
class GreedyPredictor:
    bias: float
    margin: float
    entropy: float

    @classmethod
    def for_stage(cls, config: dict, args, stage: str):
        if (
            not isinstance(config, dict)
            or config.get("format") != FORMAT
            or config.get("temperature") != 0
            or not isinstance(config.get("stages"), dict)
        ):
            raise ValueError(f"Expected {FORMAT} coefficients at temperature 0")
        pair = model_pair(args, stage)
        spec = config["stages"].get(stage)
        if (
            not isinstance(spec, dict)
            or (spec.get("proposer"), spec.get("verifier")) != pair
        ):
            raise ValueError(f"Missing or mismatched {stage} predictor for {pair}")
        values = [spec.get(key) for key in ("bias", "margin", "entropy")]
        if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
            raise ValueError(f"Invalid {stage} ARP coefficients")
        return cls(*values)

    def probability(self, margin: float, entropy: float) -> float:
        z = self.bias + self.margin * margin + self.entropy * entropy
        if not math.isfinite(z):
            raise ValueError("Non-finite ARP logit")
        return 1.0 / (1.0 + math.exp(-max(-700.0, z)))
