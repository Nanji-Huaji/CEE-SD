import json
import os
from collections.abc import Sequence

import torch
from torch import nn

from .arp_predictor import GreedyPredictor, token_features
from .model_gpu import KVCacheModel
from .sampling import sampling_weights
from .sampling_arp import SamplingPredictor


def _sample_features(cache, probabilities, token, temperature):
    """One read of local features; no verifier row or future token is visible."""
    logits = cache.logits_history[0, -1]
    best = logits.topk(2).values.float()
    entropy = getattr(cache, "last_token_entropy_t", None)
    if entropy is None:
        logp = logits.float().log_softmax(dim=-1)
        entropy = -(logp.exp() * logp).sum()
    stats = [best[0] - best[1], entropy.reshape(())]
    if temperature == 0:
        return (*torch.stack(stats).tolist(), 0.0, 1.0, temperature)
    q = sampling_weights(probabilities)
    h = -(q * q.clamp_min(torch.finfo(q.dtype).tiny).log()).sum()
    stats.extend([h, q.gather(-1, token).reshape(())])
    return (*torch.stack(stats).tolist(), temperature)

# 可选：把 acc-head 的逐 token 接受概率写出来（RL_ACC_PROB_TRACE=/path.jsonl）。
# 动机：ARP 的停止判据依赖这些概率，但它们的分布从未被观测过——而"阈值维度是否
# 可能可分辨"完全取决于它（诊断文档 F18）。
ACC_PROB_TRACE_PATH = os.environ.get("RL_ACC_PROB_TRACE")

# 可选：ARP 输出的 isotonic 重校准（ARP_CALIB_MAP=/path.json，含
# grid_raw / mapped_true 两数组，由 arpcalib 数据拟合）。动机：实测 ARP
# 系统性欠预测 +0.14（说 0.65 时真值 ~0.91），阈值语义失真；重校准后
# acc_prob 映到真值尺度，θ 变成可解释的真概率杠杠。env 门控，未设=零效果。
_CALIB_MAP_PATH = os.environ.get("ARP_CALIB_MAP")
_CALIB_GRID: list[float] | None = None
_CALIB_VALUES: list[float] | None = None
if _CALIB_MAP_PATH:
    try:
        with open(_CALIB_MAP_PATH) as _fh:
            _m = json.load(_fh)
        _CALIB_GRID = [float(g) for g in _m["grid_raw"]]
        _CALIB_VALUES = [float(v) for v in _m["mapped_true"]]
    except Exception as _e:  # 静默降级到未校准（保持历史行为）
        print(f"[adapter] ARP_CALIB_MAP 加载失败, 不校准: {_e}")


def _apply_calib_map(p: float) -> float:
    """线性插值把 raw acc_prob 映到真值尺度（单调保持）。"""
    if _CALIB_GRID is None:
        return p
    g, v = _CALIB_GRID, _CALIB_VALUES
    if p <= g[0]:
        return v[0]
    if p >= g[-1]:
        return v[-1]
    for i in range(1, len(g)):
        if p <= g[i]:
            t = (p - g[i - 1]) / (g[i] - g[i - 1])
            return v[i - 1] + t * (v[i] - v[i - 1])
    return p


class DecodingAdapter:
    def __init__(
        self,
        acc_head: nn.Module,
        threshold: float | None,
        model: KVCacheModel | None = None,
        stop_mode: str = "cumulative",
        *,
        predictor: GreedyPredictor | SamplingPredictor | None = None,
        delayed: bool = False,
        keep_head_feature: bool = False,
    ):
        if predictor and (delayed or _CALIB_MAP_PATH or _CALIB_GRID is not None):
            raise ValueError(
                "Fitted ARP cannot be combined with delayed or ARP_CALIB_MAP"
            )
        self.predictor = predictor
        self.delayed = delayed
        self.keep_head_feature = keep_head_feature
        self.collect_features = bool(os.environ.get("ARP_FIT_TRACE"))
        self.needs_sample = isinstance(predictor, SamplingPredictor)
        self.needs_logits = self.collect_features or isinstance(predictor, GreedyPredictor)
        self.acc_head = acc_head
        self.model: KVCacheModel | None = model
        self.threshold = threshold
        # "cumulative" (default, historical): stop when 1 - prod_i p_i > threshold.
        # The product saturates after ~2 drafted tokens whatever the threshold, which
        # makes the whole threshold dimension inert (measured: 0.05..0.95 give
        # byte-identical rollouts -- diagnosis doc F18).
        # "per_token": stop when the *latest* token's rejection probability exceeds
        # the threshold, i.e. 1 - p_last > threshold.  Monotone in the threshold, so
        # the action space dimension becomes discriminable again.
        assert stop_mode in {"cumulative", "per_token"}, stop_mode
        self.stop_mode = stop_mode
        self.last_acc_prob = 0.5
        self.reset_step()

    def reset_step(self):
        self.step_acc_probs: list[float] = []
        self.step_features: list[tuple[float, float]] = []
        self.step_samples: list[tuple[float, float, float, float, float]] = []
        self._first = True
        self._policy_hidden = None
        self._survival = 1.0

    def _head_probability(self, hidden: torch.Tensor) -> float:
        logits = self.acc_head(hidden.to(device=self.device, dtype=self.dtype))[
            0, -1
        ].float()
        if self.threshold is None:
            return float(logits.argmax(dim=-1).item())
        return logits.softmax(dim=-1)[1].item()

    @torch.inference_mode()
    def predict(
        self,
        hidden_states: Sequence[torch.Tensor],
        logits: torch.Tensor | None = None,
        row_entropy: torch.Tensor | None = None,
        sample_features: tuple[float, float, float, float, float] | None = None,
    ) -> bool:
        """Called once after sampling. The cached hidden state precedes that token."""
        if self.keep_head_feature:
            # Read once at policy selection before the next proposer forward.
            self._policy_hidden = hidden_states[-1][:, -1:]
        features = None
        if self.needs_logits:
            if logits is None:
                raise ValueError("ARP requires raw proposal logits, not probabilities")
            features = token_features(logits, row_entropy)
            if self.collect_features:
                self.step_features.append(features)
        if sample_features is not None:
            self.step_samples.append(sample_features)
        if isinstance(self.predictor, SamplingPredictor):
            if sample_features is None:
                raise ValueError("The sampling ARP requires a sampled CEE proposal")
            acc_prob = self.predictor.probability(*sample_features)
        elif self.predictor is not None:
            assert features is not None
            acc_prob = self.predictor.probability(*features)
        else:
            # For the trained post-token head, the first state is prompt only;
            # thereafter the score is for the PREVIOUS proposal, not a dummy 1.
            if self.delayed and self._first:
                self._first = False
                return False
            acc_prob = self._head_probability(hidden_states[-1])
        self.last_acc_prob = acc_prob
        stop_prediction = acc_prob <= 0.5
        if self.predictor is None:
            acc_prob = _apply_calib_map(acc_prob)
        self.step_acc_probs.append(acc_prob)
        if ACC_PROB_TRACE_PATH:
            try:
                with open(ACC_PROB_TRACE_PATH, "a") as fh:
                    fh.write(
                        json.dumps(
                            {
                                "step_pos": len(self.step_acc_probs),
                                "acc_prob": float(acc_prob),
                                "threshold": None
                                if self.threshold is None
                                else float(self.threshold),
                                "stop_mode": self.stop_mode,
                            }
                        )
                        + "\n"
                    )
            except OSError:
                pass

        if self.threshold is not None:
            if self.stop_mode == "cumulative":
                # Historical semantics: reject if the whole step's acceptance
                # product falls below 1 - threshold.
                self._survival *= acc_prob
                rejection_prob = 1.0 - self._survival
            else:
                # "per_token": only the latest (calibrated) token's rejection
                # probability matters.  Accumulating the product here would
                # make per_token indistinguishable from cumulative.
                rejection_prob = 1.0 - self.step_acc_probs[-1]
            stop_prediction = rejection_prob > self.threshold

        return stop_prediction

    @property
    def device(self):
        return next(self.acc_head.parameters()).device

    def to(self, device):
        self.acc_head.to(device)
        return self

    @property
    def dtype(self):
        return next(self.acc_head.parameters()).dtype


def predict_from_cache(adapter, cache, *, sample=None) -> bool:
    hidden = cache.hidden_states
    assert hidden is not None
    if getattr(adapter, "needs_sample", False):
        if sample is None:
            raise ValueError("Missing sampled proposal for ARP")
        return adapter.predict(hidden, sample_features=_sample_features(cache, *sample))
    if getattr(adapter, "needs_logits", False):
        return adapter.predict(
            hidden,
            logits=cache.logits_history,
            row_entropy=getattr(cache, "last_token_entropy_t", None),
        )
    return adapter.predict(hidden)


@torch.inference_mode()
def policy_probabilities(adapter) -> list[float]:
    """Decouple the frozen policy's last observation from calibrated stopping."""
    if getattr(adapter, "keep_head_feature", False):
        if adapter.delayed and adapter.step_acc_probs:
            return adapter.step_acc_probs
        hidden = adapter._policy_hidden
        if hidden is None:
            return []
        return [adapter._head_probability(hidden)]
    return getattr(adapter, "step_acc_probs", [])
