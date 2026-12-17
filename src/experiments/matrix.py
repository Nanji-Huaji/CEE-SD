"""Environment-tunable sweep and staged, fixed-protocol paper rerun (both lazy)."""

import os
from itertools import product

from src.protocols import TABLE5_WAN_MBPS, paper_bandwidth_floor

from .config import EvalDataset, EvalMode, ExpConfig, create_config, pin_fluid_v3

# Ordered axes: series (little, draft, target), dataset, mode, WAN bandwidth, delay.
llama_series = ("llama-68m", "tiny-llama-1.1b", "llama-2-13b")
qwen_1_5_series = (
    "Qwen/Qwen1.5-0.5B-Chat",
    "Qwen/Qwen1.5-1.8B-Chat",
    "Qwen/Qwen1.5-7B-Chat",
)
qwen_series = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-14B")
paper_table5_series = (llama_series, qwen_1_5_series, qwen_series)
paper_table5_datasets = (
    EvalDataset.mt_bench_noeval,
    EvalDataset.gsm8k,
    EvalDataset.humaneval,
)
paper_table5_modes = (
    EvalMode.dsd,
    EvalMode.dssd,
    EvalMode.cuhlm,
    EvalMode.tk_slt,
    EvalMode.ceesd,
)

# The 46 Mbps reference is opt-in, never part of the Table V bandwidth ladder.
_LOW_BW = (10.0, 5.0)
edge_cloud_bandwidth = [TABLE5_WAN_MBPS, *_LOW_BW]
batch_delay_values = [50e-3]  # seconds per cloud request
NTT_MS_EDGE_CLOUD = 50
NTT_MS_EDGE_END = 0.317

# Pick the speed sweep's CUHLM operating point. Check quality separately:
# a Llama/GSM8K threshold sweep is not evidence of accuracy parity on all tasks.
UNCERTAINTY_THRESHOLD_CUHLM = 0.08
UNCERTAINTY_THRESHOLD_DEFAULT = 0.8
# k=0: DSD uploads full rows; DSSD uploads a token and one probability per
# candidate, with a full target row on rejection. CUHLM's wire k* is separate.
TRANSFER_TOP_K_PAPER = 0
TRANSFER_TOP_K_OURS = 300
TRANSFER_TOP_K_TKSLT = 320
TRANSFER_TOP_K_STATIC = 1024
_TOP_K_BY_MODE = {
    EvalMode.ceesd: TRANSFER_TOP_K_OURS,
    EvalMode.cuhlm: TRANSFER_TOP_K_OURS,
    EvalMode.tk_slt: TRANSFER_TOP_K_TKSLT,
    EvalMode.tridecoding: TRANSFER_TOP_K_STATIC,
}
# All four Table V baselines use Little + Target. CEE-DSSD is a separate tri-model arm.
_USE_MIDDLE_DRAFT = {
    EvalMode.specedge,
    EvalMode.ceesd,
    EvalMode.tridecoding,
    EvalMode.adaptive_decoding,
    EvalMode.cee_cuhlm,
    EvalMode.cee_dsd,
    EvalMode.cee_dssd,
}

# Table V keeps the fixed-method windows at 20 Mbps. DSD changes only on lowbw.
GAMMA_SINGLE = 3
GAMMA_BY_MODE_BANDWIDTH = {
    "dist_spec": {20.0: 3, 10.0: 1, 5.0: 1, 46.0: 3},
    "dist_split_spec": {20.0: 8, 10.0: 8, 5.0: 8, 46.0: 8},
    "tk_slt": {20.0: 8, 10.0: 8, 5.0: 8, 46.0: 8},
    "uncertainty_decoding": {20.0: 3, 10.0: 3, 5.0: 3, 46.0: 3},
}
_FAMILY_CAP = {llama_series: 16, qwen_1_5_series: 5, qwen_series: 16}
_SERIES_GAMMA_SUFFIX = {
    llama_series[-1]: "LLAMA",
    qwen_1_5_series[-1]: "QWEN15",
    qwen_series[-1]: "QWEN3",
}


def _paper_gamma(mode_value: str, bw: float) -> int:
    # Tri-model methods read gamma1/gamma2, not this placeholder. Never silently
    # fall back to 3 for a fixed baseline when adding another bandwidth.
    if mode_value not in paper_table5_modes or mode_value == EvalMode.ceesd:
        return GAMMA_SINGLE
    try:
        return GAMMA_BY_MODE_BANDWIDTH[mode_value][bw]
    except KeyError:
        raise ValueError(f"Missing gamma for {mode_value} at {bw:g} Mbps") from None


def gamma_for_matrix(mode_value: str, edge_cloud_bw: float) -> int:
    """Tunable sweep only: opt in to the historical uniform γ with 'legacy'."""
    schedule = os.environ.get("EXP_GAMMA_SCHEDULE", "by_mode").strip().lower()
    if schedule == "legacy":
        return GAMMA_SINGLE
    if schedule == "by_mode":
        return _paper_gamma(mode_value, float(edge_cloud_bw))
    raise ValueError(f"EXP_GAMMA_SCHEDULE 只接受 legacy / by_mode，收到 {schedule!r}")


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{name} 需要整数，收到 {value!r}") from None


def _tri_windows(series: tuple[str, str, str]) -> tuple[int, int]:
    """Family override > CEESD_GAMMA1/2 > paper family cap, sweep only."""
    suffix = _SERIES_GAMMA_SUFFIX[series[-1]]

    def window(which: int) -> int:
        key = f"CEESD_GAMMA{which}"
        default = _env_int(key, _FAMILY_CAP[series])
        return _env_int(f"{key}_{suffix}", default)

    return window(1), window(2)


def _tokens(csv: str | None) -> list[str]:
    return [token for item in (csv or "").split(",") if (token := item.strip())]


def _matrix_modes(extra_modes: str | None) -> list[EvalMode]:
    modes = list(paper_table5_modes)
    for token in _tokens(extra_modes):
        try:
            mode = EvalMode.__members__.get(token) or EvalMode(token)
        except ValueError:
            raise ValueError(
                f"--extra-modes 里有未知方法 {token!r}；"
                f"可用: {sorted(EvalMode.__members__)}"
            ) from None
        if mode in modes:
            raise ValueError(f"--extra-modes 里 {token!r} 重复或已属主表")
        modes.append(mode)
    return modes


def _matrix_cell(series, dataset, mode, bw, delay, gamma, windows) -> ExpConfig:
    little, middle, target = series
    cfg = create_config(
        eval_mode=mode,
        eval_dataset=dataset,
        little_model=little,
        draft_model=middle if mode in _USE_MIDDLE_DRAFT else little,
        target_model=target,
        gamma=gamma,
        gamma1=windows[0],
        gamma2=windows[1],
        transfer_top_k=_TOP_K_BY_MODE.get(mode, TRANSFER_TOP_K_PAPER),
        uncertainty_threshold=(
            UNCERTAINTY_THRESHOLD_CUHLM
            if mode == EvalMode.cuhlm
            else UNCERTAINTY_THRESHOLD_DEFAULT
        ),
        small_draft_threshold=0.6,
        draft_target_threshold=0.7,
        use_rl_adapter=mode == EvalMode.ceesd,
        disable_rl_update=mode == EvalMode.ceesd,
        ntt_ms_edge_cloud=NTT_MS_EDGE_CLOUD,
        ntt_ms_edge_end=NTT_MS_EDGE_END,
        batch_delay=delay,
        edge_end_bandwidth=563,
        edge_cloud_bandwidth=bw,
        cloud_end_bandwidth=bw,
        min_bandwidth_mbps=paper_bandwidth_floor(bw),
        comm_bw_model="fluid",
        use_stochastic_comm=True,
        use_precise=False,
        max_tokens=128,
        num_shots=3,
        eval_data_num=80,
        run_full_dataset=False,
        random_sample=True,
        sample_seed=1234,
        use_early_stopping=False,
        use_cuda_graph=True,
    )
    cfg.update(
        protocol="paper_table5",
        seed=1234,
        comm_trace_mode="static",
        model_source="local",
        model_dtype="bf16",
        little_quantization="none",
        draft_quantization="none",
        target_quantization="none",
    )
    if dataset == EvalDataset.humaneval:
        cfg["humaneval_generate_only"] = True
    if mode == EvalMode.ceesd:
        pin_fluid_v3(cfg)
    if mode == EvalMode.cee_cuhlm:
        # The active outer gate reads draft_target_threshold, NOT just
        # uncertainty_threshold. Match native draft filtering as well.
        cfg.update(
            transfer_top_k=_TOP_K_BY_MODE[EvalMode.cuhlm],
            uncertainty_threshold=UNCERTAINTY_THRESHOLD_CUHLM,
            draft_target_threshold=UNCERTAINTY_THRESHOLD_CUHLM,
        )
    return cfg


def build_matrix(extra_modes: str | None = None) -> list[ExpConfig]:
    """Tunable sweep; without overrides its Table V rows match main20 + lowbw."""
    modes = _matrix_modes(extra_modes)
    configs = []
    for series in paper_table5_series:
        tri_windows = _tri_windows(series)
        for dataset, mode, bw, delay in product(
            paper_table5_datasets, modes, edge_cloud_bandwidth, batch_delay_values
        ):
            windows = (
                tri_windows
                if mode in (EvalMode.ceesd, EvalMode.tridecoding)
                else (GAMMA_SINGLE, GAMMA_SINGLE)
            )
            configs.append(
                _matrix_cell(
                    series,
                    dataset,
                    mode,
                    bw,
                    delay,
                    gamma_for_matrix(mode.value, bw),
                    windows,
                )
            )
    return configs


# Stages are increments, not whole tables. In particular VI reuses 12 Llama
# controls from V; VIII reuses V's nine full configurations (or three at cap 5).
# New VI design, not recovered settings: in the two block protocols the WAN
# proposal contains <= gamma2 accepted Little + one continuation + gamma1 fresh
# Draft tokens. Match the native maximum of 3 (DSD) / 8 (DSSD) at 20 and 46 Mbps.
# CUHLM gates *one token at a time*: these 1/1 caps change only prefetching.
_CEE_PLUS_WINDOWS = {
    EvalMode.cee_dsd: (1, 1),
    EvalMode.cee_dssd: (4, 3),
    EvalMode.cee_cuhlm: (1, 1),
}
_QUALITY_MODES = (
    EvalMode.autoregression,
    EvalMode.cuhlm,
    EvalMode.cee_cuhlm,
    EvalMode.ceesd,
)


def _matched_stages(bw: float) -> dict:
    """Main methods, CEE+ and Static must reuse controls at the same WAN rate."""
    return {
        f"main{bw:g}": (
            paper_table5_series,
            paper_table5_datasets,
            paper_table5_modes,
            (bw,),
        ),
        f"cee-plus{bw:g}": (
            (llama_series,),
            paper_table5_datasets,
            tuple(_CEE_PLUS_WINDOWS),
            (bw,),
        ),
        f"static{bw:g}": (
            paper_table5_series,
            paper_table5_datasets,
            (EvalMode.tridecoding,),
            (bw,),
        ),
    }


_CORE = _matched_stages(TABLE5_WAN_MBPS)
_RERUN_AXES = {  # families, tasks, methods, WAN Mbps
    **_CORE,
    # 5 denotes a window cap here, NOT the lowbw 5 Mbps link. Qwen1.5's
    # matched 5/5 Full control already belongs to main20.
    "static5": (
        paper_table5_series,
        paper_table5_datasets,
        (EvalMode.tridecoding,),
        (TABLE5_WAN_MBPS,),
    ),
    "full5": (
        (llama_series, qwen_series),
        paper_table5_datasets,
        (EvalMode.ceesd,),
        (TABLE5_WAN_MBPS,),
    ),
    "lowbw": (paper_table5_series, paper_table5_datasets, paper_table5_modes, _LOW_BW),
    **_matched_stages(46.0),  # explicit reference stages, never in core/performance
    "quality": (
        paper_table5_series,
        (EvalDataset.gsm8k, EvalDataset.cnndm),
        _QUALITY_MODES,
        (46,),
    ),
}
_RERUN_BUNDLES = {"core": tuple(_CORE), "performance": (*_CORE, "lowbw")}
RERUN_STAGES = (*_RERUN_AXES, *_RERUN_BUNDLES)


def build_rerun_matrix(stage: str = "core") -> list[ExpConfig]:
    """Proposed current-code measurements. No EXP_*/CEESD_* environment overrides."""
    if stage not in RERUN_STAGES:
        raise ValueError(f"Unknown rerun stage {stage!r}; choose from {RERUN_STAGES}")
    configs = []
    for part in _RERUN_BUNDLES.get(stage, (stage,)):
        for series, dataset, mode, bw in product(*_RERUN_AXES[part]):
            gamma = _paper_gamma(mode.value, bw)
            if part in ("static5", "full5"):
                windows = (5, 5)  # original Static recipe and its matched full control
            elif mode in (EvalMode.ceesd, EvalMode.tridecoding):
                windows = (_FAMILY_CAP[series],) * 2
            else:
                windows = _CEE_PLUS_WINDOWS.get(mode, (GAMMA_SINGLE, GAMMA_SINGLE))
            cfg = _matrix_cell(series, dataset, mode, float(bw), 0.05, gamma, windows)
            if part == "quality":
                # Proposed paired Table VII, NOT speed metrics or the old May
                # protocol. In particular large only checks EOS if early stop is on.
                cfg.update(
                    protocol="honest",
                    eval_data_num=500,
                    max_tokens=1024 if dataset == EvalDataset.gsm8k else 160,
                    use_early_stopping=True,
                )
            configs.append(cfg)
    return configs


def filter_configs_by_mode(
    configs: list[ExpConfig], only_modes: str | None = None
) -> list[ExpConfig]:
    """Select from this matrix by enum name or value, preserving its order."""
    if not only_modes:
        return list(configs)
    wanted = set(_tokens(only_modes))
    aliases_by_value = {mode.value: {mode.name, mode.value} for mode in EvalMode}
    available = set()
    selected = []
    for config in configs:
        value = config["eval_mode"]
        # Unknown string modes still match their literal value.
        aliases = aliases_by_value.get(value, {value})
        available.update(aliases)
        if not aliases.isdisjoint(wanted):
            selected.append(config)
    unknown = wanted - available
    if unknown:
        raise ValueError(
            f"--only-modes 里有未知方法 {sorted(unknown)}；可用: {sorted(available)}"
        )
    return selected
