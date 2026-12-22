"""Local CPU smoke tests for Phase 3 GRPO training pipeline (0 GPU, 0 CU).

Verifies:
1. `GRPORewardWrapper` batching, TRL `__name__` attribute, primed prefix reconstruction,
   chat-format handling, and `\nEND` truncation.
2. Mandatory experimental control plumbing: `symbol_swap`, `random_reward`, `parsimony_weight`.
3. Mandatory 25-step JSONL logging schema (including `unique_equation_ratio`, `kl`,
   `pass_at_1`, `pass_at_16`, `top_samples`) and Google Drive mirroring.
4. `parse_args` supports every required CLI flag.
5. `build_grpo_prompt_rows` enforces zero post-1913 prompt leakage.
6. `notebooks/colab_runner.ipynb` enforces Phase 3 preflight checks (Drive writability +
   Option B adapter presence before pip/model load) and `drive.flush_and_unmount()` strictly
   BEFORE `runtime.unassign()`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oracles import get_oracle
from scripts.train_grpo import (
    GRPORewardWrapper,
    GRPOWatchdog,
    JSONLMetricLogger,
    TRAIN_GRPO_VERSION,
    assert_single_bos,
    build_grpo_prompt_rows,
    format_grpo_completion,
    get_code_version_info,
    parse_args,
    tokenizer_auto_adds_bos,
)

REQUIRED_JSONL_FIELDS: set[str] = {
    "train_grpo_version",
    "step",
    "model_id",
    "target",
    "seed",
    "kl_beta",
    "symbol_swap",
    "random_reward",
    "parsimony_weight",
    "mean_reward",
    "std_reward",
    "max_reward",
    "syntax_rate",
    "dim_ok_rate",
    "mean_completion_tokens",
    "eos_stop_rate",
    "mean_ast_nodes",
    "mean_prior_distance",
    "extrap_mse",
    "pass_at_1",
    "pass_at_16",
    "unique_equation_ratio",
    "kl",
    "grad_norm",
    "learning_rate",
    "top_samples",
}


def test_grpo_reward_wrapper_batching_and_primed_prefix() -> None:
    oracle = get_oracle("mercury")
    wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        adapter_init="/mock/option_b_coldstart/adapter",
        seed=42,
        kl_beta=0.03,
        symbol_swap=False,
        random_reward=False,
        parsimony_weight=0.02,
    )
    # TRL inspects __name__ on callable reward_funcs.
    assert wrapper.__name__ == "oracle_mercury"

    # Mix plain primed strings (without CURRENT_ASSUMPTION: prefix), chat format, Unicode minus, and errors.
    completions = [
        " Exact non-Newtonian precession.\nEQUATION: 6 * pi * G * M / (c^2 * a * (1 \u2212 e^2))\nEND\nextra prose",
        [{"role": "assistant", "content": " No eccentricity.\nEQUATION: 6 * pi * G * M / (c^2 * a)\nEND"}],
        " Wrong-unit guess.\nEQUATION: G * M / (c * a)\nEND",
        " Stopped after line 1.",
    ]
    rewards = wrapper(completions)
    assert len(rewards) == 4
    assert rewards[0] == pytest.approx(1.05, abs=1e-4)  # True law (1.0 + 0.2 + 0.05 - 0.20)
    assert rewards[1] > rewards[2] > 0.0
    assert rewards[2] == pytest.approx(0.05)
    assert rewards[3] == -1.0

    # Verify assumption extraction worked even though raw completions omitted `CURRENT_ASSUMPTION:`.
    assert wrapper.last_batch_scores[0]["assumption"] == "Exact non-Newtonian precession."
    assert wrapper.last_batch_scores[0]["is_solved"] is True
    assert wrapper.last_batch_scores[1]["assumption"] == "No eccentricity."

    # Verify format helper keeps inline EQUATION intact when only \nEND is truncated.
    formatted = format_grpo_completion(" Idea.\nEQUATION: G * M / a\nEND\nignored")
    assert "ignored" not in formatted
    assert formatted.startswith("CURRENT_ASSUMPTION:")


def test_grpo_controls_symbol_swap_random_reward_and_parsimony() -> None:
    oracle = get_oracle("mercury")

    # 1. symbol_swap=True accepts neutral law and rejects standard symbols.
    swap_wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        symbol_swap=True,
    )
    swap_rewards = swap_wrapper(
        [
            " Neutral law.\nEQUATION: 6 * pi * k0 * x1 / (k1^2 * x2 * (1 - x3^2))\nEND",
            " Leaked standard symbols.\nEQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2))\nEND",
        ]
    )
    assert swap_rewards[0] == pytest.approx(1.05, abs=1e-4)
    assert swap_rewards[1] == -1.0

    # 2. random_reward=True is deterministic per seed and preserves true verifier_reward diagnostics.
    rand_w1 = GRPORewardWrapper(oracle=oracle, model_id="m", seed=7, random_reward=True)
    rand_w2 = GRPORewardWrapper(oracle=oracle, model_id="m", seed=7, random_reward=True)
    batch = [
        " True law.\nEQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2))\nEND",
        " Broken.\nEQUATION: 1 / 0\nEND",
    ]
    r1 = rand_w1(batch)
    r2 = rand_w2(batch)
    assert r1 == r2
    assert all(-1.0 <= v <= 1.0 for v in r1)
    assert rand_w1.last_batch_scores[0]["verifier_reward"] == pytest.approx(1.05, abs=1e-4)
    assert rand_w1.last_batch_scores[1]["verifier_reward"] == -1.0

    # 3. parsimony_weight=0.0 vs 0.02 cleanly toggles Occam penalty on 10-term Taylor cheat.
    taylor_10 = "(6 * pi * G * M / (c^2 * a)) * (1 + " + " + ".join(
        [f"e^{2 * k}" for k in range(1, 10)]
    ) + ")"
    comp = [f" Ten-term expansion.\nEQUATION: {taylor_10}\nEND"]
    rew_occam_on = GRPORewardWrapper(oracle=oracle, model_id="m", parsimony_weight=0.02)(comp)[0]
    rew_occam_off = GRPORewardWrapper(oracle=oracle, model_id="m", parsimony_weight=0.0)(comp)[0]
    assert rew_occam_off > rew_occam_on + 0.4


def test_jsonl_schema_collapse_metric_and_drive_mirror(tmp_path: Path) -> None:
    oracle = get_oracle("mercury")
    wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id="typewriter-ai/typewriter-1913-7B-base",
        adapter_init="/drive/option_b_coldstart/adapter",
        seed=42,
        kl_beta=0.03,
    )

    # Simulate a 16-sample group with partial repetition to verify unique_equation_ratio & pass@16.
    group = (
        [" True law.\nEQUATION: 6 * pi * G * M / (c^2 * a * (1 - e^2))\nEND"]
        + [" Repeated guess.\nEQUATION: G * M / (c^2 * a)\nEND"] * 7
        + [" Missing eq."] * 8
    )
    wrapper(group)
    scores = wrapper.pop_recent_scores()
    rec = wrapper.build_log_record(
        step=25,
        scores=scores,
        kl=0.014,
        grad_norm=0.42,
        learning_rate=9.5e-6,
        loss=0.11,
        peak_vram_gb=24.3,
    )

    assert REQUIRED_JSONL_FIELDS.issubset(set(rec.keys()))
    assert rec["train_grpo_version"] == TRAIN_GRPO_VERSION
    assert rec["step"] == 25
    assert rec["syntax_rate"] == pytest.approx(0.5)
    assert rec["max_reward"] == pytest.approx(1.05, abs=1e-4)
    assert rec["mean_completion_tokens"] > 0.0
    assert 0.0 <= rec["eos_stop_rate"] <= 1.0
    assert rec["grad_norm"] == pytest.approx(0.42)
    assert rec["learning_rate"] == pytest.approx(9.5e-6)
    assert rec["pass_at_1"] == pytest.approx(1.0 / 16.0)
    assert rec["pass_at_16"] == pytest.approx(1.0)
    # 8 syntax_ok completions collapsed into only 2 unique expressions -> ratio = 2/8 = 0.25.
    assert rec["unique_equation_count"] == 2
    assert rec["unique_equation_ratio"] == pytest.approx(0.25)
    assert rec["kl"] == pytest.approx(0.014)
    assert len(rec["top_samples"]) == 3
    # Step 25 is a milestone step -> raw verbatim completions must be persisted.
    assert "raw_samples" in rec and len(rec["raw_samples"]) >= 3
    assert rec["raw_samples"][0]["raw_completion"] is not None

    local_jsonl = tmp_path / "local" / "grpo_metrics.jsonl"
    drive_dir = tmp_path / "mock_drive" / "phase3_mercury_pilot"
    drive_dir.parent.mkdir(parents=True, exist_ok=True)
    logger = JSONLMetricLogger(local_jsonl_path=local_jsonl, drive_dir=drive_dir)
    logger.append(rec)

    assert local_jsonl.is_file()
    mirrored = drive_dir / "grpo_metrics.jsonl"
    assert mirrored.is_file()
    loaded = json.loads(mirrored.read_text(encoding="utf-8").strip())
    assert loaded["step"] == 25
    assert loaded["unique_equation_ratio"] == pytest.approx(0.25)


def test_cli_flags_and_prompt_dataset_zero_leakage() -> None:
    args = parse_args(
        [
            "--target", "mercury",
            "--symbol-swap",
            "--random-reward",
            "--parsimony-weight", "0.0",
            "--kl-beta", "0.04",
            "--group-size", "16",
            "--max-steps", "200",
            "--seed", "123",
            "--temperature", "0.95",
            "--resume-from-checkpoint", "/tmp/ckpt-100",
            "--backend", "peft_bf16",
        ]
    )
    assert args.target == "mercury"
    assert args.symbol_swap is True
    assert args.random_reward is True
    assert args.parsimony_weight == 0.0
    assert args.kl_beta == 0.04
    assert args.group_size == 16
    assert args.max_steps == 200
    assert args.seed == 123
    assert args.temperature == 0.95
    assert args.resume_from_checkpoint == "/tmp/ckpt-100"
    assert args.backend == "peft_bf16"
    assert args.max_prompt_length == 1024
    assert args.max_completion_length == 128

    for name in ("hubble", "mercury", "de_broglie"):
        rows = build_grpo_prompt_rows(get_oracle(name), symbol_swap=False, num_rows=4)
        assert len(rows) == 4 and "prompt" in rows[0]
        rows_bos = build_grpo_prompt_rows(
            get_oracle(name), symbol_swap=False, num_rows=2, bos_token="<|begin_of_text|>"
        )
        assert rows_bos[0]["prompt"].startswith("<|begin_of_text|>")
        assert not rows_bos[0]["prompt"].startswith("<|begin_of_text|><|begin_of_text|>")


def test_colab_notebook_phase3_preflight_and_safe_teardown() -> None:
    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "colab_runner.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_sources = [
        "".join(cell.get("source", []))
        for cell in nb["cells"]
        if cell.get("cell_type") == "code"
    ]
    full_source = "\n".join(cell_sources)

    assert "phase3_mercury_pilot" in full_source
    assert "phase4a_v1_hubble_de_broglie" in full_source
    assert "phase4a_{tgt}_v1" in full_source
    assert "https://github.com/mmarzc/discovery-1913-rlvr" in full_source
    assert "scripts.train_grpo" in full_source
    assert "option_b_coldstart" in full_source
    assert "adapter_model.safetensors" in full_source
    assert "files.download" not in full_source

    # Verify Option B adapter preflight & STAGE_4C_V5 code parity happen strictly BEFORE pip install.
    cell2 = cell_sources[1]
    assert "STAGE_4C_V5" in cell2
    assert cell2.index("adapter_model.safetensors") < cell2.index('"pip"')
    assert cell2.index("STAGE_4C_V5") < cell2.index('"pip"')

    # Verify Cell 3 streams stdout/stderr to train_grpo.log AND Drive flush precedes runtime.unassign().
    cell3 = cell_sources[2]
    assert "run_and_tee" in cell3 and "train_grpo.log" in cell3
    assert cell3.index("drive.flush_and_unmount()") < cell3.index("runtime.unassign()")


def test_single_bos_guard_prevents_missing_and_double_bos() -> None:
    class _AutoBosTokenizer:
        """Simulates standard Llama-3 tokenizer whose post-processor auto-adds BOS."""
        bos_token = "<|begin_of_text|>"
        bos_token_id = 0

        def __call__(self, texts: list[str], add_special_tokens: bool = True) -> dict[str, list[list[int]]]:
            out: list[list[int]] = []
            for t in texts:
                ids: list[int] = [0] if add_special_tokens else []
                rem = t
                while rem.startswith(self.bos_token):
                    ids.append(0)
                    rem = rem[len(self.bos_token):]
                ids.extend([10, 20, 30])
                out.append(ids)
            return {"input_ids": out}

    class _NoAutoBosTokenizer:
        """Simulates typewriter-1913-7B-base whose TemplateProcessing never auto-adds BOS."""
        bos_token = "<|begin_of_text|>"
        bos_token_id = 0

        def __call__(self, texts: list[str], add_special_tokens: bool = True) -> dict[str, list[list[int]]]:
            out: list[list[int]] = []
            for t in texts:
                ids: list[int] = []
                rem = t
                while rem.startswith(self.bos_token):
                    ids.append(0)
                    rem = rem[len(self.bos_token):]
                ids.extend([10, 20, 30])
                out.append(ids)
            return {"input_ids": out}

    tok = _AutoBosTokenizer()
    assert tokenizer_auto_adds_bos(tok) is True
    oracle = get_oracle("mercury")
    grpo_prompt = build_grpo_prompt_rows(
        oracle, symbol_swap=False, num_rows=1, bos_token=tok.bos_token
    )[0]["prompt"]

    # TRL path (`add_special_tokens=False`) on BOS-embedded prompt -> exact single BOS.
    ids_ok = assert_single_bos(tok, grpo_prompt, add_special_tokens=False, context="trl")
    assert ids_ok[0] == 0 and ids_ok[1] != 0

    # Eval path (`add_special_tokens=True`) on raw prompt -> exact single BOS.
    raw_prompt = oracle.get_prompt(symbol_swap=False)
    ids_eval = assert_single_bos(tok, raw_prompt, add_special_tokens=True, context="eval")
    assert ids_eval[0] == 0 and ids_eval[1] != 0

    # Missing BOS (`add_special_tokens=False` on raw prompt) -> fails fast!
    with pytest.raises(RuntimeError, match="Single-BOS check failed"):
        assert_single_bos(tok, raw_prompt, add_special_tokens=False, context="missing_bos")

    # Double BOS (`add_special_tokens=True` on already-BOS prompt) -> fails fast!
    with pytest.raises(RuntimeError, match="Double-BOS bug detected"):
        assert_single_bos(tok, grpo_prompt, add_special_tokens=True, context="double_bos")

    # Typewriter-1913 tokenizer (no auto-BOS in post-processor): must NOT inject foreign BOS!
    tok_1913 = _NoAutoBosTokenizer()
    assert tokenizer_auto_adds_bos(tok_1913) is False
    ids_1913 = assert_single_bos(tok_1913, raw_prompt, add_special_tokens=False, context="1913_trl")
    assert ids_1913[0] != 0
    with pytest.raises(RuntimeError, match="Unexpected BOS injected"):
        assert_single_bos(tok_1913, grpo_prompt, add_special_tokens=False, context="1913_bad_bos")


def test_grpo_watchdog_circuit_breakers_and_version_banner() -> None:
    ver = get_code_version_info()
    assert ver["version"] == "STAGE_4C_V5"
    assert len(ver["train_grpo_sha256"]) == 12
    assert len(ver["oracles_base_sha256"]) == 12

    # 1. NaN/Inf loss triggers immediate abort.
    wd = GRPOWatchdog()
    assert wd.check_metrics(step=3, loss=float("nan"), kl=0.02, std_reward=0.3) is not None
    assert "non_finite_loss" in str(wd.abort_reason)

    wd_inf = GRPOWatchdog()
    assert wd_inf.check_metrics(step=4, loss=float("inf"), kl=0.02, std_reward=0.3) is not None

    # 2. KL explosion (> 10.0) triggers immediate abort.
    wd_kl = GRPOWatchdog(max_kl=10.0)
    assert wd_kl.check_metrics(step=12, loss=0.1, kl=10.5, std_reward=0.2) is not None
    assert "kl_explosion" in str(wd_kl.abort_reason)

    # 3. 15 consecutive zero-variance steps trigger abort (resets when variance returns).
    wd_zero = GRPOWatchdog(max_zero_std_steps=15)
    for s in range(1, 10):
        assert wd_zero.check_metrics(step=s, loss=0.0, kl=0.01, std_reward=0.0) is None
    # Non-zero step resets counter.
    assert wd_zero.check_metrics(step=10, loss=0.1, kl=0.01, std_reward=0.45) is None
    assert wd_zero.consecutive_zero_std_steps == 0
    for s in range(11, 25):
        assert wd_zero.check_metrics(step=s, loss=0.0, kl=0.01, std_reward=0.0) is None
    reason = wd_zero.check_metrics(step=25, loss=0.0, kl=0.01, std_reward=0.0)
    assert reason is not None and "sustained_zero_reward_variance" in reason

    # 4. Frozen KL == 0.0 at Step 25 triggers abort (ignored before Step 25 and in random_reward).
    wd_frozen = GRPOWatchdog(frozen_kl_check_step=25)
    assert wd_frozen.check_metrics(step=24, loss=0.0, kl=0.0, std_reward=0.2) is None
    reason_frozen = wd_frozen.check_metrics(step=25, loss=0.0, kl=0.0, std_reward=0.2)
    assert reason_frozen is not None and "frozen_policy_zero_kl" in reason_frozen

    wd_rand = GRPOWatchdog(random_reward=True)
    assert wd_rand.check_metrics(step=25, loss=0.0, kl=0.0, std_reward=0.0) is None
