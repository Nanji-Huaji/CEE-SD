"""CEE-SD orchestration: the tri-model entry, its five stage helpers and
the policy/trace helpers plus current ablation wrappers.

The three wrappers in this module only select an explicit CEE-SD ablation; they
do not carry a second implementation. CEE-DSD/DSSD/CUHLM compositions remain in
``core`` until their own batch.
"""

import hashlib
import json
import os
import time
from typing import List, Optional, Tuple, cast

import torch

from ..adapter import policy_probabilities, predict_from_cache
from ..arp_predictor import model_pair
from ..baselines_helpers import (
    _add_per_model_wall_time,
    _finalize_comm_metrics,
    _move_token_tensor,
    _reward_comm_s,
    _send_downlink_token,
    _validate_token_range,
)
from ..communication import CUHLM, CommunicationSimulator
from ..decoding_ops import (
    apply_rollback,
    sample_accept_token,
    sample_reject_token,
)
from ..decoding_rng import DecodingRng
from ..decoding_types import RollbackPlan as _CeeRollbackPlan
from ..graph_decode import graph_mode_cache_kwargs as _graph_mode_cache_kwargs
from ..metrics import INT_SIZE, DecodingMetrics, get_empty_metrics
from ..mode_features import ID_VERIFIERS, validate_token_match
from ..model_gpu import KVCacheModel
from ..proposal_utils import (
    apply_transfer_top_k_cap,
    proposal_top_k,
)
from ..register import Register
from ..shared_match import SharedRace
from ..utils import state_entropy
from ._cee_state import (
    CeeDecodeStats as _CeeDecodeStats,
)
from ._cee_state import (
    CeeProposal as _CeeProposal,
)
from ._cee_state import (
    CeeVerification as _CeeVerification,
)
from .operations import _uplink_prob_payload
from .simulators import _make_comm_simulator


class _TokenMatch:
    """One request's ID-only sampler, shared across both CEE stages.

    Cache rows already include temperature and filtering. Independent draws
    advance private streams; shared draws are indexed by absolute position.
    """

    def __init__(self, temperature: float, *, shared: bool, prompt_length: int):
        self.race = SharedRace(prompt_length) if shared and temperature > 0 else None
        self.rng = DecodingRng() if temperature > 0 and not shared else None
        self.seed_bytes = 8 if self.race is not None else 0

    def draw(self, rows: torch.Tensor, position: int) -> torch.Tensor:
        if self.race is not None:
            return self.race.sample(rows, position)
        if self.rng is None:
            return rows.argmax(dim=-1, keepdim=True)
        return self.rng.sample(rows)

    def verify(
        self, candidates: torch.Tensor, rows: torch.Tensor, position: int
    ) -> tuple[int, torch.Tensor]:
        # Row i conditions on candidates[:i]. Only rows through the first
        # mismatch (or the bonus) have the actual committed context. Keep the
        # verifier's draw at that position; resampling it would bias the law.
        chosen = self.draw(rows[0], position).T
        matches = chosen[:, :-1] == candidates.to(chosen.device)
        accepted = int(matches.to(torch.int8).cummin(dim=1).values.sum().item())
        return accepted, chosen[:, accepted : accepted + 1].clone()


def _send_probability_proposal(proposal, comm, link, bits):
    """Send only the selected scalars, keep the same wire law for rejection."""
    wire, wire_bits = _uplink_prob_payload(proposal.probabilities, bits)
    wire = cast(torch.Tensor, wire)
    tokens = proposal.tokens[:, proposal.prefix_len :]
    selected = wire.gather(2, tokens.unsqueeze(-1)).squeeze(-1)
    if proposal.count:
        comm.transfer(tokens, selected, link, prob_bits=wire_bits)
    return wire, selected


def _arp_calibration_rows(draft, target_cache, selected_wire, offset, adapter):
    """Snapshot only the main extension's selected probabilities before rollback."""
    scores = getattr(adapter, "step_acc_probs", None)
    if not scores or not draft.count:
        return []
    # A delayed head scores 0..count-2. Never shift scores to fill that last hole.
    count = len(scores)
    if count != draft.count - int(getattr(adapter, "delayed", False)):
        raise ValueError("ARP_CALIB_TRACE score count does not match draft window")
    # Draft's prefix includes every carried inner token and its correction/bonus.
    # The target row *before* each new token predicts it; q is the actual payload
    # (after top-k rebuilding and any wire quantization), not draft.prob_history.
    start = draft.prefix_len - 1
    target = target_cache.prob_history[
        0, start : start + count, : draft.probabilities.shape[-1]
    ]
    tokens = draft.tokens[0, draft.prefix_len : draft.prefix_len + count].to(
        target.device
    )
    pd = selected_wire[0, offset : offset + count]
    pt = target.gather(1, tokens[:, None]).squeeze(1).to(pd.device)
    ratios = (pt / pd).clamp_max(1)
    matches = target.argmax(-1) == tokens
    return [
        {
            "arp": float(score),
            "tok": tok,
            "pd": q,
            "pt": p,
            "ratio": ratio,
            "wire_label": ratio,
            "gmatch": int(match),
        }
        for score, tok, q, p, ratio, match in zip(
            scores,
            tokens.tolist(),
            pd.tolist(),
            pt.tolist(),
            ratios.tolist(),
            matches.tolist(),
            strict=True,
        )
    ]


def _sampling_state(policy, adapter):
    if not getattr(policy, "temperature_state", False):
        return {}
    # The most recent proposal row, not prefill or verification rows. A
    # disabled extension has no distribution and contributes zero entropy.
    return {"sampling_entropy": adapter.step_samples[-1][2] if adapter.step_samples else 0.0}


def _arp_fit_rows(adapter, count, prompt_id):
    """Never pair a partial feature history with a different proposal window."""
    features = getattr(adapter, "step_features", ())
    scores = getattr(adapter, "step_acc_probs", ())
    if count and getattr(adapter, "delayed", False):
        scores = [*scores, None]  # No subsequent forward to score the final token.
    if len(features) != count or len(scores) != count:
        raise ValueError("ARP_FIT_TRACE histories do not match proposal length")
    return [
        {"prompt_id": prompt_id, "margin": margin, "entropy": entropy, "arp": score}
        for (margin, entropy), score in zip(features, scores, strict=True)
    ]


def _append_arp_trace(
    path, rows, stage, offset, result: _CeeVerification, *, pair=None
):
    """Only the accepted prefix and first rejection have an observed label."""
    if not rows:
        return
    for position, row in enumerate(rows):
        candidate = offset + position
        if pair:
            row.update(proposer=pair[0], verifier=pair[1], temperature=0)
        reached = not result.skipped and candidate <= result.accepted_count
        row.update(
            stage=stage,
            position=position,
            candidate_offset=offset,
            candidate_position=candidate,
            reached=reached,
            accepted=int(candidate < result.accepted_count) if reached else None,
        )
    with open(path, "a", encoding="utf-8") as stream:
        stream.write("\n".join(json.dumps(row, allow_nan=False) for row in rows) + "\n")


class CeeSdMixin:
    """CEE-SD main entry, stage seams, policy/trace hooks and wrappers."""

    @Register.register_decoding("tridecoding")
    @torch.no_grad()
    def tridecoding(
        self,
        prefix,
        transfer_top_k=300,
        use_precise_comm_sim=False,
        use_stochastic_comm: bool = False,
        ntt_ms_edge_cloud: float = 10,
        ntt_ms_edge_end: float = 1,
        use_early_stopping: bool = False,
        stop_sequences: Optional[List[str]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, DecodingMetrics]:
        """Table VIII Static 消融：CEE-SD 关 ARP/DRA，固定 γ 与 top-k。

        实现上转发到 ``adaptive_tridecoding(_ablation="static")``，不再维护
        第二套三级循环——消融只允许"关模块"，不允许换实现
        （判定标准见 docs/modes_inventory.md §3）。

        与主方法的差异（都在 ``_ablation="static"`` 分支里表达）：
        - 不驱动 ARP head：``MODE_FEATURES["tridecoding"]`` 是 no-RL/no-head，
          草稿按固定 γ1/γ2 生成，没有 accept 预测早停；
        - 不跑 RL/DRA：top-k 由调用方固定传入（Table VIII 用 1024）；
        - 验证/回滚/计费仍与 ``adaptive_tridecoding`` 走完全相同的路径。

        历史提示：2026-10-19 之前这是独立实现（旧 verify/rollback API），
        Table VIII 的旧数字来自那份代码；改成本 wrapper 后数字会变，需要
        重跑该表并重新收割 golden。
        """
        return self.adaptive_tridecoding(
            prefix,
            transfer_top_k=transfer_top_k,
            use_precise_comm_sim=use_precise_comm_sim,
            use_stochastic_comm=use_stochastic_comm,
            ntt_ms_edge_cloud=ntt_ms_edge_cloud,
            ntt_ms_edge_end=ntt_ms_edge_end,
            use_early_stopping=use_early_stopping,
            stop_sequences=stop_sequences,
            _ablation="static",
            **kwargs,
        )

    @Register.register_decoding("cee_sd_no_arp")
    @torch.no_grad()
    def cee_sd_no_arp(
        self,
        prefix,
        transfer_top_k=300,
        use_precise_comm_sim=False,
        use_stochastic_comm: bool = False,
        ntt_ms_edge_cloud: float = 10,
        ntt_ms_edge_end: float = 1,
        use_early_stopping: bool = False,
        stop_sequences: Optional[List[str]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, DecodingMetrics]:
        """CEE-SD "无 ARP"消融（当前实现，推荐用于论文消融）。

        与 ``tridecoding``（static）的区别：保留 RL/DRA 的 top-k 选择，只是
        不挂 ARP 验收头、不用接受率提前停；验证/回滚/计费仍走
        ``adaptive_tridecoding`` 同一条路径，因此和 CEE-SD 主结果只差 ARP
        这一个模块。

        ``ceesd_without_arp`` 是旧血缘实现，只用于复现历史 run；新的消融
        实验请用本模式。
        """
        return self.adaptive_tridecoding(
            prefix,
            transfer_top_k=transfer_top_k,
            use_precise_comm_sim=use_precise_comm_sim,
            use_stochastic_comm=use_stochastic_comm,
            ntt_ms_edge_cloud=ntt_ms_edge_cloud,
            ntt_ms_edge_end=ntt_ms_edge_end,
            use_early_stopping=use_early_stopping,
            stop_sequences=stop_sequences,
            _ablation="no_arp",
            **kwargs,
        )

    @Register.register_decoding("adaptive_tridecoding")
    @Register.register_decoding("cee_sd")
    @torch.no_grad()
    def adaptive_tridecoding(
        self,
        prefix,
        transfer_top_k=300,
        use_precise_comm_sim=False,
        use_stochastic_comm: bool = False,
        ntt_ms_edge_cloud=10,
        ntt_ms_edge_end=1,
        use_early_stopping: bool = False,
        stop_sequences: Optional[List[str]] = None,
        _opportunistic_first_stage: bool = False,
        _ablation: str | None = None,
        _round_credit=None,
        _proposal_observer=None,
        **kwargs,
    ) -> Tuple[torch.Tensor, DecodingMetrics]:
        """Little→draft correction followed by draft→target verification.

        Only target-verified tokens are committed. The default rejection protocol
        captures proposal rows before policy changes; lossy uplinks verify against
        the dequantized approximation. ID-only verification needs no proposal rows.
        """
        if prefix.dtype != torch.long:
            prefix = prefix.long()
        if prefix.ndim != 2 or prefix.shape[0] != 1 or prefix.shape[1] < 1:
            raise ValueError(
                "adaptive_tridecoding requires a nonempty batch_size=1 prefix"
            )
        if _ablation not in (None, "static", "no_arp"):
            raise ValueError(
                f"adaptive_tridecoding: 未知 _ablation={_ablation!r}"
                "（只支持 None/static/no_arp）"
            )
        static = _ablation == "static"
        no_arp = _ablation == "no_arp"
        # A temperature policy controls only the NEXT threshold. The generic
        # same-round reward below would credit unused terminal actions as well.
        if (getattr(self.args, "rl_temperature_state", False)
                and not getattr(self.args, "disable_rl_update", False)
                and _round_credit is None):
            raise ValueError(
                "Train temperature policies with tools/cee_temperature.py train "
                "(committed round credit), or use --disable_rl_update for evaluation"
            )
        # Read once per request. Ablations never populate the adapters' histories.
        calib_path = os.getenv("ARP_CALIB_TRACE") if _ablation is None else None
        fit_path = os.getenv("ARP_FIT_TRACE") if _ablation is None else None
        if fit_path:
            if self.args.temp != 0:
                raise ValueError("ARP_FIT_TRACE requires greedy decoding (temp=0)")
            if calib_path and os.path.realpath(fit_path) == os.path.realpath(
                calib_path
            ):
                raise ValueError(
                    "ARP_FIT_TRACE and ARP_CALIB_TRACE need separate files"
                )
            prompt_ids = prefix[0].cpu().numpy().astype("<i8", copy=False)
            prompt_id = hashlib.sha256(prompt_ids.tobytes()).hexdigest()
            little_pair = model_pair(self.args, "little")
            draft_pair = model_pair(self.args, "draft")
        # These are real consumers: protocol introspection visits this method.
        accounting = self.comm_config
        verification = getattr(self.args, "cee_verification", "rejection")
        matcher = None
        if verification in ID_VERIFIERS:
            if _opportunistic_first_stage or calib_path:
                raise ValueError(f"{verification} does not support CUHLM or ARP_CALIB_TRACE")
            validate_token_match(self.args, accounting)
            matcher = _TokenMatch(
                self.args.temp, shared=verification == "shared_match", prompt_length=prefix.shape[1]
            )
            transfer_top_k = None
        elif verification != "rejection":
            raise ValueError(f"Unknown CEE verification: {verification}")
        if accounting.force_full_vocab_transfer:
            transfer_top_k = int(getattr(self, "vocab_size", 0) or 32000)
        charge_residual = accounting.charge_residual_payload
        prob_payload_bits = accounting.prob_payload_bits
        topk_cap = accounting.transfer_top_k_cap
        batch_delay = self.comm_env.batch_delay
        prompt_len = prefix.shape[1]
        max_tokens = prompt_len + self.args.max_tokens
        little_device = self.get_model_input_device(self.little_model)
        draft_device = self.get_model_input_device(self.draft_model)
        target_device = self.get_model_input_device(self.target_model)
        draft_top_k = (
            transfer_top_k
            if transfer_top_k is not None and transfer_top_k > 0
            else self.args.top_k
        )
        graph_kw = _graph_mode_cache_kwargs(
            self.args, cap=int(self.args.gamma1) + int(self.args.gamma2) + 4
        )
        # Capacity belongs to cache construction, not the graph reuse switch.
        probe_length = getattr(self.args, "probe_cache_max_length", None)
        cache_kwargs = {"max_length": probe_length} if probe_length is not None else {}
        caches = self._acquire_three_layer_caches(
            "_adaptive_tridecoding_caches",
            graph_kw,
            draft_top_k,
            cache_kwargs=cache_kwargs,
            target_sampling=(self.args.top_k, self.args.top_p) if matcher else (0, 0),
        )
        little_cache, draft_cache, target_cache = (
            caches["little"],
            caches["draft"],
            caches["target"],
        )
        comm = _make_comm_simulator(
            self.comm_env,
            precise=use_precise_comm_sim,
            use_stochastic_comm=use_stochastic_comm,
            ntt_ms_edge_cloud=ntt_ms_edge_cloud,
            ntt_ms_edge_end=ntt_ms_edge_end,
            edge_end=self.comm_env.edge_end_bandwidth,
            cloud_end=self.comm_env.cloud_end_bandwidth,
            transfer_top_k=transfer_top_k,
            mode=getattr(self.args, "comm_trace_mode", "static"),
        )
        comm.coalesce_rounds = accounting.comm_round_trip_mode == "per_round"
        if not accounting.force_full_vocab_transfer:
            transfer_top_k = apply_transfer_top_k_cap(transfer_top_k, topk_cap)
        if accounting.force_full_vocab_transfer or topk_cap > 0:
            comm.transfer_top_k = transfer_top_k

        uncertainty_sim = None
        if _opportunistic_first_stage:
            _, threshold = self._select_cuhlm_stage_config(
                stage="little_to_draft",
                transfer_top_k=transfer_top_k,
                uncertainty_threshold=getattr(self.args, "uncertainty_threshold", 0.8),
            )
            uncertainty_sim = CUHLM(
                min_bandwidth_mbps=self.comm_env.min_bandwidth_mbps,
                bw_model=self.comm_env.comm_bw_model,
                bandwidth_edge_cloud=self.comm_env.edge_cloud_bandwidth,
                bandwidth_edge_end=self.comm_env.edge_end_bandwidth,
                bandwidth_cloud_end=self.comm_env.cloud_end_bandwidth,
                uncertainty_threshold=threshold,
                vocab_size=self.vocab_size,
                dimension="Mbps",
                ntt_ms_edge_cloud=ntt_ms_edge_cloud,
                ntt_ms_edge_end=ntt_ms_edge_end,
                use_stochastic=use_stochastic_comm,
                stochastic_ntt=self.comm_env.stochastic_ntt,
            )
        use_summary = (
            getattr(self.args, "rl_arp_summary", False) and not static and not no_arp
        )
        if _round_credit is not None and (
            not use_summary
            or _opportunistic_first_stage
            or getattr(self.args, "disable_rl_update", False)
            or getattr(self.args, "rl_team_reward", False)
        ):
            raise ValueError(
                "Round credit requires standard two-policy summary training"
            )
        if _proposal_observer is not None and (
            not matcher or static or no_arp or fit_path or self.rl_adapter is not None
        ):
            raise ValueError("Sampling traces require ID verification with ARP and no RL")
        if use_summary:
            self.little_rl_adapter.acceptance_ema = self.rl_adapter.acceptance_ema = 0.5
            if getattr(self.args, "rl_temperature_state", False):
                # Match mixed training even when a generic evaluator reuses
                # the decoder. The final threshold of the last request is inert.
                self.little_rl_adapter.reset_state_history()
                self.rl_adapter.reset_state_history()
                self.small_draft_adapter.threshold = self.args.small_draft_threshold
                self.draft_target_adapter.threshold = self.args.draft_target_threshold
        stats = _CeeDecodeStats()
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(stream=torch.cuda.current_stream())
        if matcher and matcher.seed_bytes:
            comm.simulate_transfer(prefix.nbytes + matcher.seed_bytes, "edge_end")
        else:
            comm.transfer(prefix, None, "edge_end")
        round_index = 0
        while prefix.shape[1] < max_tokens:
            round_index += 1
            comm.set_round(round_index)
            prefix_len = prefix.shape[1]
            proposal_k = proposal_top_k(transfer_top_k)
            step_start = time.time()
            end_energy_start = comm.total_comm_energy
            gamma2 = getattr(self, "_next_gamma2", None)
            gamma2 = self.args.gamma2 if gamma2 is None else gamma2
            adapter = None
            if not static and not no_arp:
                self.small_draft_adapter.reset_step()
                adapter = self.small_draft_adapter
                assert adapter.device != torch.device("cpu")
            little = self._cee_propose(
                little_cache,
                _move_token_tensor(prefix, little_device),
                1 if _opportunistic_first_stage else gamma2,
                proposal_k,
                adapter,
                matcher=matcher,
            )
            stats.little_computation_time += little.computation_time
            stats.little_forward_times += little.count
            stats.little_generated_tokens += little.count
            little_entropy = state_entropy(little.entropy_source, little_cache)
            if self.little_rl_adapter is not None and not static:
                selection_start = time.time()
                self._select_adaptive_little_config(
                    comm_simulator=comm,
                    little_entropy=little_entropy,
                    gamma2_used=gamma2,
                    no_arp=no_arp,
                )
                stats.dra_overhead_time += time.time() - selection_start
                if uncertainty_sim is not None and not no_arp:
                    uncertainty_sim.uncertainty_threshold = float(
                        self.small_draft_adapter.threshold
                    )
            first, draft_verify_time = self._cee_first_stage(
                little,
                little_cache,
                draft_cache,
                comm,
                uncertainty_sim=uncertainty_sim,
                prob_payload_bits=prob_payload_bits,
                charge_residual=charge_residual,
                proposal_top_k=proposal_k,
                matcher=matcher,
            )
            if fit_path:
                _append_arp_trace(
                    fit_path,
                    _arp_fit_rows(adapter, little.count, prompt_id),
                    "little",
                    0,
                    first,
                    pair=little_pair,
                )
            if _proposal_observer is not None:
                _proposal_observer("little", adapter, little.count, 0, first)
            stats.draft_computation_time += draft_verify_time
            stats.draft_forward_times += int(not first.skipped)
            stats.little_accepted_tokens += first.accepted_count
            if use_summary and not first.skipped:
                self.little_rl_adapter.observe_acceptance(
                    first.accepted_count, little.count
                )
            # Keep the historical pre-reply cutpoint unless the experiment
            # explicitly takes ownership of both agents' completed round.
            if (
                self.little_rl_adapter is not None
                and not static
                and _round_credit is None
            ):
                reward = self.little_rl_adapter.compute_reward(
                    accepted=first.accepted_count,
                    generated=little.count,
                    comm_s=_reward_comm_s(self.args, comm, "edge_end"),
                    compute_s=time.time() - step_start,
                    energy_j=comm.total_comm_energy - end_energy_start,
                    forward_counts={"little": float(little.count)},
                    opportunistic=_opportunistic_first_stage,
                )
                if getattr(self.args, "rl_team_reward", False):
                    team = getattr(self, "_team_reward_buffer", None)
                    if team is not None:
                        reward = team
                if not getattr(self.args, "disable_rl_update", False):
                    self.little_rl_adapter.step(reward)
            if not first.skipped:
                rejection_bytes = 0.0
                if not matcher and not first.all_accepted:
                    rejection_bytes = 6.0 + self._adaptive_rejection_prob_bytes(
                        prob_data=first.wire_probabilities[:, first.accepted_count, :],
                        transfer_top_k=transfer_top_k,
                    )
                comm.simulate_transfer(
                    INT_SIZE
                    + first.token.element_size() * first.token.numel()
                    + rejection_bytes,
                    "edge_end",
                )
            _validate_token_range(
                first.token,
                vocab_size=self.vocab_size,
                label="adaptive_tridecoding.edge_end.sampled_token",
            )
            prefix = torch.cat(
                (little.tokens[:, : first.accepted_end + 1], first.token), dim=1
            )
            _validate_token_range(
                prefix,
                vocab_size=self.vocab_size,
                label="adaptive_tridecoding.edge_end.prefix_after_concat",
            )
            # Inner EOS is only a proposal; target may reject it.
            forwarded_tokens = prefix[:, prefix_len:]
            cloud_energy_start = comm.total_comm_energy
            cloud_bytes_start = comm.edge_cloud_data
            step_start = time.time()
            gamma1 = getattr(self, "_next_gamma1", None)
            gamma1 = self.args.gamma1 if gamma1 is None else gamma1
            adapter = None
            if not static and not no_arp:
                self.draft_target_adapter.reset_step()
                adapter = self.draft_target_adapter
                assert adapter.device != torch.device("cpu")
            draft = self._cee_propose(
                draft_cache,
                _move_token_tensor(prefix, draft_device),
                gamma1,
                proposal_k,
                adapter,
                matcher=matcher,
            )
            stats.draft_computation_time += draft.computation_time
            proposal = self._cee_target_proposal(first, draft, prefix_len)
            if matcher:
                # The cloud owns the committed prefix after the first round.
                # Carried IDs are already included in the outer candidates.
                uplink = proposal.tokens[:, 0 if round_index == 1 else prefix_len :]
                seed_bytes = matcher.seed_bytes if round_index == 1 else 0
                comm.simulate_transfer(uplink.nbytes + seed_bytes, "edge_cloud", draft_len=proposal.count)
            else:
                comm.transfer(
                    prefix if round_index == 1 else forwarded_tokens, None, "edge_cloud"
                )
            stats.queuing_time += batch_delay
            target_start = time.time()
            target_cache.forward_context(
                _move_token_tensor(proposal.tokens, target_device)
            )
            stats.target_computation_time += time.time() - target_start
            # Preserve CPU observation AFTER WAN transfer and target launch.
            draft_entropy = state_entropy(draft.entropy_source, draft_cache)
            if self.rl_adapter is not None and not static:
                selection_start = time.time()
                transfer_top_k = self._select_adaptive_main_config(
                    comm_simulator=comm,
                    draft_entropy=draft_entropy,
                    gamma1_used=gamma1,
                    topk_cap=topk_cap,
                    no_arp=no_arp,
                )
                if matcher:
                    # Existing policies still control thresholds / next depth, never k.
                    transfer_top_k = None
                stats.dra_overhead_time += time.time() - selection_start
            stats.draft_forward_times += draft.count
            stats.target_forward_times += 1
            stats.draft_generated_tokens += proposal.count
            # Even gamma1=0 has the first stage's candidate window to verify.
            wire_probs = None
            if not matcher:
                wire_probs, selected_wire = _send_probability_proposal(
                    proposal, comm, "edge_cloud", prob_payload_bits
                )
            self._trace_adaptive_cache_preverify(
                x=proposal.tokens,
                prefix_len=prefix_len,
                draft_model_cache=draft_cache,
                target_model_cache=target_cache,
                actual_gamma1=draft.count,
            )
            if calib_path or fit_path:
                offset = draft.prefix_len - proposal.prefix_len
            if calib_path:
                calib_rows = _arp_calibration_rows(
                    draft, target_cache, selected_wire, offset, adapter
                )
            second = self._cee_verify_proposal(
                proposal,
                draft_cache,
                target_cache,
                wire_probabilities=wire_probs,
                output_device=draft_device,
                matcher=matcher,
            )
            if not matcher and charge_residual and not second.all_accepted:
                comm.simulate_transfer(
                    self._residual_payload_bytes(wire_probs, proposal_k), "edge_cloud"
                )
            if calib_path:
                try:
                    _append_arp_trace(calib_path, calib_rows, "draft", offset, second)
                except OSError:
                    pass  # A missing diagnostics directory must not break decoding.
            if fit_path:
                _append_arp_trace(
                    fit_path,
                    _arp_fit_rows(adapter, draft.count, prompt_id),
                    "draft",
                    offset,
                    second,
                    pair=draft_pair,
                )
            if _proposal_observer is not None:
                _proposal_observer(
                    "draft", adapter, draft.count, draft.prefix_len - proposal.prefix_len, second
                )
            self._trace_adaptive_calibration(
                x=proposal.tokens,
                prefix_len=prefix_len,
                draft_model_cache=draft_cache,
                target_model_cache=target_cache,
                draft_accepted_this_iter=second.accepted_count,
            )
            stats.draft_accepted_tokens += second.accepted_count
            if use_summary:
                # Count only this adapter's own extension, never carried tokens.
                # A rejection before the extension yields zero useful proposals.
                extension = max(0, second.accepted_count - forwarded_tokens.shape[1])
                self.rl_adapter.observe_acceptance(extension, draft.count)
            if self.rl_adapter is not None and not static and _round_credit is None:
                reward = self.rl_adapter.compute_reward(
                    accepted=second.accepted_count,
                    generated=draft.count,
                    comm_s=_reward_comm_s(self.args, comm, "edge_cloud"),
                    compute_s=time.time() - step_start,
                    energy_j=comm.total_comm_energy - cloud_energy_start,
                    transferred_bytes=(
                        comm.round_bytes("edge_cloud")
                        if getattr(self.args, "rl_comm_cost_mode", "nominal")
                        == "nominal"
                        else comm.edge_cloud_data - cloud_bytes_start
                    ),
                    forward_counts={
                        "little": float(little.count),
                        "draft": float(draft.count),
                        "target": 1.0,
                    },
                    queue_s=float(self.comm_env.batch_delay),
                )
                if getattr(self.args, "rl_team_reward", False):
                    self._team_reward_buffer = reward
                if not getattr(self.args, "disable_rl_update", False):
                    self.rl_adapter.step(reward)
            prefix = proposal.tokens[:, : second.accepted_end + 1]
            if second.accepted_end <= little_cache.current_length:
                little_cache.rollback(second.accepted_end + 1)
            rejection_bytes = reply_prob_bytes = 0.0
            if not matcher and not second.all_accepted:
                reply_prob_bytes = self._adaptive_rejection_prob_bytes(
                    prob_data=wire_probs[:, second.accepted_count, :],
                    transfer_top_k=transfer_top_k,
                )
                rejection_bytes = 6.0 + reply_prob_bytes
            prefix = torch.cat((prefix, second.token), dim=1)
            comm.simulate_transfer(
                INT_SIZE
                + second.token.element_size() * second.token.numel()
                + rejection_bytes,
                "edge_cloud",
                topk=0 if matcher else transfer_top_k,
                draft_len=0 if matcher else proposal.count,
            )
            if not matcher:
                _send_downlink_token(comm, second.token, "edge_end")
            prefix, eos_hit = self._stop_at_eos(prefix, prompt_len)
            if matcher:
                # Little knows the inner reply, but not Draft's new extension.
                # Piggyback only committed extension IDs on the final reply.
                end = min(second.accepted_end + 1, prefix.shape[1], max_tokens)
                missing = prefix[:, draft.prefix_len : end]
                comm.simulate_transfer(
                    INT_SIZE + second.token.nbytes + missing.nbytes, "edge_end"
                )
            if _round_credit is not None:
                # Pay for every forward and transfer, but reward only the output
                # retained by _cee_finalize, including the Target token if it fits.
                _round_credit.settle(
                    comm,
                    little.count,
                    first.accepted_count,
                    draft.count,
                    second.accepted_count,
                    reply_prob_bytes,
                    batch_delay,
                    committed=min(prefix.shape[1], max_tokens) - prefix_len,
                )
            if eos_hit:
                break
            if use_early_stopping and self._check_stopping_criteria(
                prefix, stop_sequences
            ):
                break
        # Pending per-round bytes/NTT must exist before every derived time metric.
        comm.flush_round()
        end_event.record(stream=torch.cuda.current_stream())
        torch.cuda.synchronize()
        elapsed_time = start_event.elapsed_time(end_event) / 1000.0
        if _round_credit is not None:
            _round_credit.learn()
        return self._cee_finalize(
            prefix, prompt_len, max_tokens, stats, comm, elapsed_time
        )

    def _cee_propose(
        self,
        cache,
        prefix,
        gamma,
        top_k,
        adapter=None,
        *,
        matcher: _TokenMatch | None = None,
    ) -> _CeeProposal:
        """Snapshot just the generated positions, before policy or wire changes.

        A zero extension must not forward or sample a token. Entropy remains a
        tensor reference here: its CPU observation belongs to the caller's stage
        ordering, after target launch for the outer stage.
        """
        if gamma < 0:
            raise ValueError("CEE proposal gamma must be nonnegative")
        if matcher:
            started = time.time()
            tokens, row = prefix, None
            for _ in range(gamma):
                row = cache.forward_context(tokens)
                token = matcher.draw(row, tokens.shape[1])
                tokens = torch.cat((tokens, token), dim=1)
                if adapter is not None and predict_from_cache(
                    adapter, cache, sample=(row, token, self.args.temp)
                ):
                    break
            return _CeeProposal(
                tokens, None, prefix.shape[1], row, time.time() - started if gamma else 0.0
            )
        if gamma == 0:
            return _CeeProposal(
                prefix,
                torch.empty((1, 0, self.vocab_size), device=prefix.device),
                prefix.shape[1],
            )
        started = time.time()
        tokens, rebuilt, _, entropy_source = (
            self._generate_with_optional_rebuilt_proposal(
                cache,
                prefix,
                gamma,
                top_k,
                adapter=adapter,
            )
        )
        elapsed = time.time() - started
        start = prefix.shape[1] - 1
        count = tokens.shape[1] - prefix.shape[1]
        if rebuilt is None:
            probabilities = cache.prob_history[
                :, start : start + count, : self.vocab_size
            ]
        else:
            probabilities = rebuilt[:, :count, : self.vocab_size]
        if count < 0 or probabilities.shape != (1, count, self.vocab_size):
            raise ValueError("CEE sampled proposal rows do not cover generated tokens")
        return _CeeProposal(
            tokens,
            probabilities.clone(),
            prefix.shape[1],
            entropy_source,
            elapsed,
        )

    def _cee_first_stage(
        self,
        proposal,
        little_cache,
        draft_cache,
        comm,
        *,
        uncertainty_sim,
        prob_payload_bits,
        charge_residual,
        proposal_top_k,
        matcher: _TokenMatch | None = None,
    ) -> Tuple[_CeeVerification, float]:
        """Decide opportunistic forwarding or correct little's proposal at draft.

        Skipping preserves little's actual proposal rows for outer verification;
        it never fabricates draft probability history. Normal correction carries
        raw verifier rows, without rebuilding them at a new policy top-k.
        """
        little_device = proposal.tokens.device
        if uncertainty_sim is not None and proposal.count > 0:
            logits = little_cache.logits_history
            if logits is None:
                raise ValueError(
                    "Little model logits history is required for opportunistic CEE-SD"
                )
            proposal_token = int(proposal.tokens[:, proposal.prefix_len].item())
            uncertainty = uncertainty_sim.calculate_uncertainty(
                logits[:, proposal.prefix_len - 1, : self.vocab_size],
                M=20,
                theta_max=2.0,
                draft_token=proposal_token,
            )
            should_transfer, _ = uncertainty_sim.determine_transfer_strategy(
                uncertainty,
                proposal.probabilities[:, 0, :],
                draft_token=proposal_token,
            )
            if not should_transfer:
                comm.simulate_transfer(8, "edge_end")
                comm.send_accept_message("edge_end")
                return _CeeVerification(
                    proposal.count,
                    proposal.tokens.shape[1] - 1,
                    torch.empty((1, 0), dtype=torch.long, device=little_device),
                    True,
                    proposal.probabilities,
                    proposal.probabilities,
                    True,
                ), 0.0
        started = time.time()
        draft_cache.forward_context(
            _move_token_tensor(proposal.tokens, draft_cache.device)
        )
        elapsed = time.time() - started
        if matcher:
            wire_probs = None
            if proposal.count:
                comm.transfer(proposal.tokens[:, proposal.prefix_len :], None, "edge_end")
        else:
            wire_probs, _ = _send_probability_proposal(
                proposal, comm, "edge_end", prob_payload_bits
            )
        result = self._cee_verify_proposal(
            proposal,
            little_cache,
            draft_cache,
            wire_probabilities=wire_probs,
            output_device=little_device,
            matcher=matcher,
        )
        if not matcher and charge_residual and not result.all_accepted:
            comm.simulate_transfer(
                self._residual_payload_bytes(wire_probs, proposal_top_k), "edge_end"
            )
        return result, elapsed

    def _cee_target_proposal(
        self,
        first: _CeeVerification,
        draft: _CeeProposal,
        prefix_len: int,
    ) -> _CeeProposal:
        """Join the corrected/forwarded inner law with newly sampled draft rows.

        Prefix rows are raw draft verifier rows after normal correction, or
        little proposal rows on the skip path. They are NOT reinterpreted using
        the new top-k, and remain present when the draft extension is empty.
        """
        if draft.probabilities is None and first.carried_probabilities is None:
            # IDs already include the corrected inner prefix. No q to concatenate.
            return _CeeProposal(draft.tokens, None, prefix_len)
        if draft.probabilities is None or first.carried_probabilities is None:
            raise ValueError("Cannot mix ID-only and probability proposals")
        carried = first.carried_probabilities.to(draft.probabilities.device)
        if carried.shape != (1, draft.prefix_len - prefix_len, self.vocab_size):
            raise ValueError(
                "CEE forwarded probability rows do not cover the inner output"
            )
        probabilities = (
            torch.cat((carried, draft.probabilities), dim=1) if draft.count else carried
        )
        return _CeeProposal(
            draft.tokens,
            probabilities,
            prefix_len,
            draft.entropy_source,
            draft.computation_time,
        )

    def _cee_verify_proposal(
        self,
        proposal: _CeeProposal,
        proposer_cache,
        verifier_cache,
        *,
        wire_probabilities: torch.Tensor | None,
        output_device,
        matcher: _TokenMatch | None = None,
    ) -> _CeeVerification:
        """Verify a complete candidate window and settle its real cache endpoints.

        Wire probabilities are the SAME law for acceptance and residual sampling,
        independent of the residual *billing* flag. At <16 bits this is the
        explicitly lossy wire approximation, not the exact sampled proposal law.
        The bonus row has an absolute context index; sampled bonus/correction
        tokens themselves have not been forwarded through either cache.
        """
        tokens = proposal.tokens
        gamma = proposal.count
        history = verifier_cache.prob_history
        if (
            tokens.ndim != 2
            or tokens.shape[0] != 1
            or proposal.prefix_len < 1
            or gamma < 0
            or (wire_probabilities is None) != (matcher is not None)
            or (
                wire_probabilities is not None
                and wire_probabilities.shape != (1, gamma, self.vocab_size)
            )
        ):
            raise ValueError("CEE proposal token/probability window is inconsistent")
        if (
            history is None
            or history.ndim != 3
            or history.shape[0] != 1
            or history.shape[1] != tokens.shape[1]
            or history.shape[2] < self.vocab_size
        ):
            raise ValueError(
                "CEE verifier history must cover exactly the candidate "
                "and bonus context"
            )
        rows = history[:, proposal.prefix_len - 1 :, : self.vocab_size]
        if not torch.isfinite(rows).all() or (rows < 0).any():
            raise ValueError(
                "CEE verifier probabilities must be finite and nonnegative"
            )
        candidates = tokens[:, proposal.prefix_len :]
        if matcher:
            # Compare on the verifier. Only the continuation ID crosses back.
            accepted, token = matcher.verify(candidates, rows, proposal.prefix_len)
            token = token.to(output_device)
            carried = None
        else:
            assert wire_probabilities is not None
            if (
                not torch.isfinite(wire_probabilities).all()
                or (wire_probabilities < 0).any()
            ):
                raise ValueError("CEE wire probabilities must be finite and nonnegative")
            rows = rows.to(output_device)
            wire = wire_probabilities.to(output_device)
            index = candidates.to(output_device).unsqueeze(-1)
            selected_q = torch.gather(wire, 2, index).squeeze(-1)
            if (selected_q <= 0).any():
                raise ValueError("CEE wire proposal has non-positive selected support")
            selected_p = torch.gather(rows[:, :gamma, :], 2, index).squeeze(-1)
            draws = torch.rand((1, gamma), device=output_device)
            continuous = (
                (draws < selected_p / selected_q).to(torch.int8).cummin(dim=1).values
            )
            accepted = int(continuous.sum().item())
            if accepted == gamma:
                token = sample_accept_token(rows[:, gamma, :], output_device=output_device)
            else:
                token = sample_reject_token(
                    rows[:, accepted, :], wire[:, accepted, :], output_device=output_device
                )
            carried = rows[:, : accepted + 1, :].clone()
        accepted_end = proposal.prefix_len + accepted - 1
        all_accepted = accepted == gamma
        # Both caches retain only context that has really been forwarded. Cache
        # implementations clamp a proposer endpoint beyond its last sampled row.
        apply_rollback(
            proposer_cache,
            verifier_cache,
            _CeeRollbackPlan(
                draft_end_pos=accepted_end + 1,
                target_end_pos_reject=accepted_end + 1,
                target_end_pos_accept=accepted_end + 1,
                all_accepted=all_accepted,
            ),
        )
        return _CeeVerification(
            accepted,
            accepted_end,
            token,
            all_accepted,
            carried,
            wire_probabilities,
        )

    def _cee_finalize(
        self,
        prefix,
        prompt_len,
        max_tokens,
        stats: _CeeDecodeStats,
        comm,
        elapsed_time,
    ) -> Tuple[torch.Tensor, DecodingMetrics]:
        """Publish run aggregates after the final communication round is settled."""
        prefix, _ = self._stop_at_eos(prefix, prompt_len)
        prefix = prefix[:, :max_tokens]
        metrics = get_empty_metrics()
        for key in (
            "little_forward_times",
            "draft_forward_times",
            "target_forward_times",
            "little_computation_time",
            "draft_computation_time",
            "target_computation_time",
            "little_generated_tokens",
            "draft_generated_tokens",
            "little_accepted_tokens",
            "draft_accepted_tokens",
            "queuing_time",
            "dra_overhead_time",
        ):
            metrics[key] = getattr(stats, key)
        comm_time = comm.edge_cloud_comm_time + comm.edge_end_comm_time
        metrics["generated_tokens"] = prefix.shape[1] - prompt_len
        metrics["wall_time"] = elapsed_time + comm_time + stats.queuing_time
        metrics["throughput"] = (
            metrics["generated_tokens"] / metrics["wall_time"]
            if metrics["wall_time"] > 0
            else 0
        )
        _add_per_model_wall_time(
            metrics,
            elapsed_time=elapsed_time,
            comm_time=comm_time,
            queuing_time=stats.queuing_time,
            little_comp_time=stats.little_computation_time,
            draft_comp_time=stats.draft_computation_time,
            target_comp_time=stats.target_computation_time,
        )
        metrics["communication_time"] = comm_time
        metrics["computation_time"] = elapsed_time
        metrics["edge_end_comm_time"] = comm.edge_end_comm_time
        metrics["edge_cloud_data_bytes"] = comm.edge_cloud_data
        metrics["edge_end_data_bytes"] = comm.edge_end_data
        metrics["cloud_end_data_bytes"] = comm.cloud_end_data
        metrics["comm_energy"] = comm.total_comm_energy
        metrics["connect_times"] = comm.connect_times
        metrics["arp_overhead_time"] = 0.0
        checkpoint_start = time.time()
        self._save_adaptive_rl_checkpoints(metrics["throughput"])
        metrics["dra_overhead_time"] += time.time() - checkpoint_start
        _finalize_comm_metrics(metrics, comm, self.args)
        return prefix, metrics

    def _adaptive_rejection_prob_bytes(
        self,
        *,
        prob_data: torch.Tensor,
        transfer_top_k: Optional[int],
    ) -> float:
        """两层共用的拒绝概率载荷字节；不包含索引、token 或拒绝报文开销。

        保留先按元素宽度/top-k 估算、再做原子量化并按位宽覆盖的顺序。
        量化张量仅局部用于计数、不回传；验证/上行载荷仍由调用方处理。
        调用方选择概率行并负责计费；这里不移动任何通信或 EOS 点位。
        """
        prob_bytes = prob_data.element_size() * prob_data.numel()
        if transfer_top_k is not None and transfer_top_k > 0:
            prob_bytes = transfer_top_k * prob_data.element_size()
        # B15：实际量化与位宽计费保持原子决策，不只改变计费数字。
        prob_data, _pb_bits = _uplink_prob_payload(
            prob_data, self.comm_config.prob_payload_bits
        )
        if _pb_bits is not None:
            _n = (
                transfer_top_k
                if (transfer_top_k is not None and transfer_top_k > 0)
                else prob_data.numel()
            )
            prob_bytes = int(_n) * _pb_bits / 8.0
        return prob_bytes

    def _select_adaptive_little_config(
        self,
        *,
        comm_simulator: CommunicationSimulator,
        little_entropy: float,
        gamma2_used: int,
        no_arp: bool,
    ) -> None:
        """生成后选择 little 动作；只应用阈值/下一轮 gamma，不应用 top-k。

        调用方保留 RL/static 门控与计时，机会门控在本次阈值写回之后运行。
        固定深度及通信口径不在此读取；训练开关仍随 select_config 原点读取。
        """
        bandwidth = comm_simulator.bandwidth_edge_end_mbps
        latency = comm_simulator.ntt_edge_end_ms
        _little_adapter = getattr(self, "small_draft_adapter", None)
        acc_probs = policy_probabilities(_little_adapter)

        task_name = getattr(self, "task", "unknown")
        next_topk, next_threshold = self.little_rl_adapter.select_config(
            bandwidth,
            latency,
            acc_probs,
            little_entropy,
            task_name,
            training=not getattr(self.args, "disable_rl_update", False),
            **_sampling_state(self.little_rl_adapter, _little_adapter),
        )
        # 小模型层面的 top-k 压缩（如果需要）和 ARP 阈值
        # transfer_top_k = next_topk  # edge-end 通常不压缩
        if not no_arp and _little_adapter is not None:
            _little_adapter.threshold = next_threshold
        # 同主适配器：只有动作空间含 gamma 时才覆盖（本路径下第一级被
        # opportunistic 接管，gamma2 实际恒为 1，见诊断文档 F7）。
        if getattr(self.little_rl_adapter, "gamma_dim", 1) > 1:
            self._next_gamma2 = int(
                getattr(self.little_rl_adapter, "last_gamma", None) or gamma2_used
            )

    def _select_adaptive_main_config(
        self,
        *,
        comm_simulator: CommunicationSimulator,
        draft_entropy: float,
        gamma1_used: int,
        topk_cap: int,
        no_arp: bool,
    ) -> Optional[int]:
        """生成后选择主级动作：top-k 本轮结算用，gamma/ARP 留待后续生成。

        调用方持有 RL/static 门控与计时；这里不推进缓存、不做 token 采样或计费。
        仅训练开关 disable_rl_update 随 select_config 在原点读取；通信口径与
        固定深度留在调用方，勿在此新增这些读取（协议内省不跟随普通 helper）。
        """
        bandwidth = comm_simulator.bandwidth_edge_cloud_mbps
        latency = comm_simulator.ntt_edge_cloud_ms
        _main_adapter = getattr(self, "draft_target_adapter", None)
        acc_probs = policy_probabilities(_main_adapter)

        # q 可能为 None（未开 top-k 压缩）；RL 的熵特征已在上面由
        # state_entropy(q, draft_model_cache) 取到，这里不需要 q。
        task_name = getattr(self, "task", "unknown")
        next_topk, next_threshold = self.rl_adapter.select_config(
            bandwidth,
            latency,
            acc_probs,
            draft_entropy,
            task_name,
            training=not getattr(self.args, "disable_rl_update", False),
            **_sampling_state(self.rl_adapter, _main_adapter),
        )
        # 更新 top-k 压缩参数和 ARP 阈值
        transfer_top_k = next_topk
        if topk_cap > 0 and transfer_top_k is not None:
            transfer_top_k = min(int(transfer_top_k), topk_cap)
        if not no_arp and _main_adapter is not None:
            _main_adapter.threshold = next_threshold
        # 只有动作空间真的包含 gamma 时才覆盖固定超参。legacy 适配器
        # （gamma_dim == 1）的 last_gamma 只是 gamma_candidates[0]（默认 2），
        # 无条件赋值会把 --gamma1 悄悄改掉 —— 这个 bug 曾让 A/B 的基线全部
        # 跑在 gamma=2 上，从而虚增了扩展动作空间的收益（诊断文档 F14）。
        if getattr(self.rl_adapter, "gamma_dim", 1) > 1:
            self._next_gamma1 = int(
                getattr(self.rl_adapter, "last_gamma", None) or gamma1_used
            )
        return transfer_top_k

    def _trace_adaptive_cache_preverify(
        self,
        *,
        x: torch.Tensor,
        prefix_len: int,
        draft_model_cache: KVCacheModel,
        target_model_cache: KVCacheModel,
        actual_gamma1: int,
    ) -> None:
        """CACHE_CHECK_TRACE 启用时追加验证前缓存长度诊断。"""
        # 缓存一致性自检（CACHE_CHECK_TRACE）：验证者 cache 里应当恰好有
        # prefix_len 个 token（= 已确认的上下文）。若实际长度与之不符，
        # 说明此前的 rollback 截断位置错了，后续前向会在错误的上下文上
        # 计算 logits —— 恒等检验里"模型把 prompt 又写一遍"的分歧就是
        # 这种失配的典型症状。
        _cache_trace = os.environ.get("CACHE_CHECK_TRACE")
        if _cache_trace:
            try:
                with open(_cache_trace, "a") as _fh:
                    _fh.write(
                        json.dumps(
                            {
                                "where": "pre_verify",
                                "x_len": int(x.shape[1]),
                                "prefix_len": int(prefix_len),
                                "target_cache_len": int(
                                    target_model_cache.current_length
                                ),
                                "draft_cache_len": int(
                                    draft_model_cache.current_length
                                ),
                                "actual_gamma1": int(actual_gamma1),
                            }
                        )
                        + "\n"
                    )
            except Exception:
                pass

    def _trace_adaptive_calibration(
        self,
        *,
        x: torch.Tensor,
        prefix_len: int,
        draft_model_cache: KVCacheModel,
        target_model_cache: KVCacheModel,
        draft_accepted_this_iter: int,
    ) -> None:
        """Keep the legacy TOPK_TRACE hook and its window separate from ARP."""
        _topk_path = os.environ.get("TOPK_TRACE")
        if not _topk_path:
            return
        _calib_adapter = getattr(self, "draft_target_adapter", None)
        _acc_probs_calib = getattr(_calib_adapter, "step_acc_probs", None)
        if _acc_probs_calib:
            try:
                _kg = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
                _rows_tk = []
                for _i in range(len(_acc_probs_calib)):
                    _tok = int(x[0, prefix_len + _i].item())
                    # 优先取真实分布（logits→softmax）；prob_history 在该
                    # 路径可能已被重建/截断对象覆盖（传输侧视图），降级时标记。
                    _lh_tk = draft_model_cache.logits_history
                    if _lh_tk is not None:
                        _rd = torch.softmax(
                            _lh_tk[0, prefix_len - 1 + _i, : self.vocab_size].float(),
                            dim=-1,
                        )
                        _obj_tk = "true"
                    else:
                        _rd = draft_model_cache.prob_history[0, prefix_len - 1 + _i]
                        _obj_tk = "rebuilt"
                    _rt = target_model_cache.prob_history[0, prefix_len - 1 + _i]
                    _srt, _ord = _rd.sort(descending=True)
                    _cum = torch.cumsum(_srt, 0)[
                        [k - 1 for k in _kg if k <= _srt.numel()]
                    ]
                    _tok_rank = int((_rd > _rd[_tok]).sum().item()) + 1
                    _tam = int(_rt.argmax().item())
                    _tam_rank = int((_rd > _rd[_tam]).sum().item()) + 1
                    _ent = float(-(_rd[_rd > 0] * _rd[_rd > 0].log()).sum().item())
                    _rows_tk.append(
                        json.dumps(
                            {
                                "k_grid": _kg[: len(_cum)],
                                "cum_mass": [round(float(v), 5) for v in _cum],
                                "tok": _tok,
                                "tok_rank": _tok_rank,
                                "tok_pd": float(_rd[_tok]),
                                "t_argmax": _tam,
                                "t_argmax_rank": _tam_rank,
                                "gmatch": int(_tam == _tok),
                                "acc": int(_i < draft_accepted_this_iter),
                                "obj": _obj_tk,
                                "entropy": round(_ent, 4),
                                "top20": [round(float(v), 5) for v in _srt[:20]],
                            }
                        )
                    )
                with open(_topk_path, "a") as _fh:
                    _fh.write("\n".join(_rows_tk) + "\n")
            except Exception:
                pass

    @Register.register_decoding("cee_sd_opportunistic")
    @torch.no_grad()
    def cee_sd_opportunistic(
        self,
        prefix: torch.Tensor,
        transfer_top_k: int | None = 300,
        use_precise_comm_sim: bool = False,
        use_stochastic_comm: bool = False,
        ntt_ms_edge_cloud: float = 10,
        ntt_ms_edge_end: float = 1,
        use_early_stopping: bool = False,
        stop_sequences: list[str] | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, DecodingMetrics]:
        return self.adaptive_tridecoding(
            prefix,
            transfer_top_k=transfer_top_k,
            use_precise_comm_sim=use_precise_comm_sim,
            use_stochastic_comm=use_stochastic_comm,
            ntt_ms_edge_cloud=ntt_ms_edge_cloud,
            ntt_ms_edge_end=ntt_ms_edge_end,
            use_early_stopping=use_early_stopping,
            stop_sequences=stop_sequences,
            _opportunistic_first_stage=True,
            **kwargs,
        )
