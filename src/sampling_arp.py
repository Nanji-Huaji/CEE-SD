"""Stage-specific CEE acceptance probabilities for greedy and sampled tokens."""

import math
import sys
from dataclasses import dataclass

FORMAT = "sampling-logistic-v1"
STAGES = ("little", "draft")
INPUTS = ("margin", "entropy", "sampling_entropy", "selected_q", "temperature")
FEATURES = INPUTS + (
    "log1p_margin",
    "log1p_entropy",
    "log1p_sampling_entropy",
    "log_q",
    "temperature_log_q",
    "greedy",
)


def sampling_protocol(verification, top_k, top_p):
    if verification not in ("token_match", "shared_match"):
        raise ValueError("Expected token_match or shared_match verification")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("Invalid top_k")
    if type(top_p) not in (int, float) or not 0 <= top_p <= 1:
        raise ValueError("Invalid top_p")
    return verification, top_k, float(top_p)


def feature_vector(margin, entropy, sampling_entropy, selected_q, temperature):
    """Fixed basis shared by fitting and inference; no division by temperature."""
    if not (
        0 <= margin < math.inf
        and 0 <= entropy < math.inf
        and 0 <= sampling_entropy < math.inf
        and 0 <= selected_q <= 1
        and 0 <= temperature < math.inf
    ):
        raise ValueError("Invalid sampling ARP features")
    # A rare draw carries different evidence at different temperatures. Keep the
    # greedy limit (one-hot q) distinct without needing a separate fitted model.
    log_q = math.log(max(selected_q, 1e-12))
    return (
        margin,
        entropy,
        sampling_entropy,
        selected_q,
        temperature,
        math.log1p(margin),
        math.log1p(entropy),
        math.log1p(sampling_entropy),
        log_q,
        temperature * log_q,
        float(temperature == 0),
    )


@dataclass(frozen=True)
class SamplingPredictor:
    bias: float
    weights: tuple[float, ...]

    @classmethod
    def for_stage(cls, config: dict, args, stage: str):
        # Keep fitting and scoring independent of torch, imported by arp_predictor.
        from src.arp_predictor import model_pair

        if stage not in STAGES:
            raise ValueError(f"Unknown sampling ARP stage: {stage}")
        if not isinstance(config, dict) or config.get("format") != FORMAT:
            raise ValueError(f"Expected {FORMAT} coefficients")
        expected = sampling_protocol(
            config.get("verification"), config.get("top_k"), config.get("top_p")
        )
        actual = sampling_protocol(
            getattr(args, "cee_verification", None),
            getattr(args, "top_k", None),
            getattr(args, "top_p", None),
        )
        if actual != expected:
            raise ValueError(
                f"Mismatched verification/top_k/top_p: {expected} vs {actual}"
            )
        pair = model_pair(args, stage)
        stages = config.get("stages")
        spec = stages.get(stage) if isinstance(stages, dict) else None
        if (
            not isinstance(spec, dict)
            or (spec.get("proposer"), spec.get("verifier")) != pair
        ):
            raise ValueError(f"Missing or mismatched {stage} predictor for {pair}")
        weights = spec.get("weights")
        if not isinstance(weights, dict) or weights.keys() != set(FEATURES):
            raise ValueError(f"Expected {stage} weights for {FEATURES}")
        values = [spec.get("bias"), *(weights[key] for key in FEATURES)]
        if not all(
            type(v) in (int, float) and abs(v) <= sys.float_info.max for v in values
        ):
            raise ValueError(f"Invalid {stage} sampling ARP coefficients")
        return cls(float(values[0]), tuple(map(float, values[1:])))

    def probability(
        self,
        margin: float,
        entropy: float,
        sampling_entropy: float,
        selected_q: float,
        temperature: float,
    ) -> float:
        x = feature_vector(margin, entropy, sampling_entropy, selected_q, temperature)
        z = self.bias + sum(w * v for w, v in zip(self.weights, x, strict=True))
        if not math.isfinite(z):
            raise ValueError("Non-finite sampling ARP logit")
        return 1.0 / (1.0 + math.exp(-max(-700.0, z)))
