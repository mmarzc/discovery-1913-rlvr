"""Phase 3 & 4: Deterministic-Oracle GRPO Trainer (`discovery-1913-rlvr`).

Trains a time-frozen 1913 base model (`typewriter-ai/typewriter-1913-7B-base`) using
TRL `GRPOTrainer` wired strictly to deterministic Python/SymPy physics oracles.

Key Scientific & Engineering Safeguards:
1. KL Reference Anchoring: Loads `typewriter-1913-7B-base`, loads & merges the Option B
   cold-start syntax LoRA (`option_b_coldstart/adapter/`) via `merge_and_unload()` so the
   frozen reference policy (`ref_model` / `disable_adapter()`) IS the Option B checkpoint
   — never pulling KL back toward 0%-syntax raw base weights — then attaches a fresh GRPO
   LoRA (`r=16, alpha=32`) on top.
2. Mandatory Experimental Controls: `--symbol-swap`, `--random-reward`, `--parsimony-weight`,
   `--kl-beta`, `--group-size`, `--max-steps`, `--seed`, `--temperature`,
   `--resume-from-checkpoint`.
3. Mandatory 25-Step JSONL Schema + Collapse Guards: logs `step`, `model_id`, `target`,
   `seed`, `kl_beta`, `symbol_swap`, `random_reward`, `parsimony_weight`, `mean_reward`,
   `std_reward`, `syntax_rate`, `dim_ok_rate`, `mean_ast_nodes`, `mean_prior_distance`,
   `extrap_mse`, `pass_at_1`, `pass_at_16`, `unique_equation_ratio`, `kl`,
   `peak_vram_gb`, and top-3 `(assumption, equation, reward)` samples to Drive.
4. Checkpointing <= 100 steps (plus final step 200) + post-training `pass@1` & `pass@16`
   evaluation synced directly to Google Drive.
5. Backend Resilience: Supports `--backend peft_bf16` (exact BF16 on A100 40GB/80GB with
   zero Unsloth/TRL version conflicts), `--backend unsloth` (4-bit QLoRA), and `--backend auto`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import math
from pathlib import Path
import shutil
from typing import Any, Sequence

import numpy as np

from audits.bpb_canary import DEFAULT_MODEL_ID, validate_base_model_id
from audits.zero_shot_baseline import (
    estimate_pass_at_k,
    evaluate_completions_for_target,
    truncate_at_stop,
)
from oracles import ORACLES, get_oracle
from oracles.base import (
    DEFAULT_PARSIMONY_WEIGHT,
    VALID_REWARD_VERSIONS,
    PhysicsOracle,
    find_banned_terms,
)

# Version tag & milestone steps for code-parity verification and raw-sample forensics.
TRAIN_GRPO_VERSION: str = "STAGE_4C_V5"
RAW_SAMPLE_MILESTONE_STEPS: frozenset[int] = frozenset(
    {0, 1, 25, 50, 100, 150, 200, 250, 300, 350}
)

VALID_LOSS_TYPES: tuple[str, ...] = ("grpo", "bnpo", "dr_grpo")
VALID_LR_SCHEDULERS: tuple[str, ...] = ("cosine", "cosine_with_min_lr", "constant")

# During GRPO rollouts, truncate only at explicit END markers (never stripping a second line
# before checking EQUATION:).
GRPO_STOP_STRINGS: tuple[str, ...] = ("\nEND", "\n\nEND")
DEFAULT_COLDSTART_ADAPTER = "/content/drive/MyDrive/discovery-1913-rlvr/option_b_coldstart/adapter"
DEFAULT_DRIVE_PHASE3_DIR = "/content/drive/MyDrive/discovery-1913-rlvr/phase3_mercury_pilot"


def _file_sha256_prefix(path: Path, n_chars: int = 12) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:n_chars]


def get_code_version_info() -> dict[str, str]:
    """Return code-version banner metadata (version tag + SHA-256 prefixes)."""
    train_path = Path(__file__).resolve()
    base_oracle_path = train_path.parent.parent / "oracles" / "base.py"
    return {
        "version": TRAIN_GRPO_VERSION,
        "train_grpo_sha256": _file_sha256_prefix(train_path),
        "oracles_base_sha256": _file_sha256_prefix(base_oracle_path),
    }


def tokenizer_auto_adds_bos(tokenizer: Any) -> bool:
    """Return True iff `tokenizer(..., add_special_tokens=True)` actually prepends `bos_token_id`.

    Note: `typewriter-ai/typewriter-1913-7B-base` defines `bos_token='<|begin_of_text|>'` in
    `tokenizer_config.json`, but its `tokenizer.json` `TemplateProcessing` post-processor does
    NOT insert BOS on `add_special_tokens=True`. Checking empirically guarantees exact parity
    with pretraining and Phase 2c Option B SFT across both 1913 and modern Llama-3/Qwen controls.
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    enc_with = tokenizer(["hello"], add_special_tokens=True)["input_ids"][0]
    enc_without = tokenizer(["hello"], add_special_tokens=False)["input_ids"][0]
    ids_with = [int(x) for x in (enc_with.tolist() if hasattr(enc_with, "tolist") else enc_with)]
    ids_without = [
        int(x) for x in (enc_without.tolist() if hasattr(enc_without, "tolist") else enc_without)
    ]
    return bool(
        ids_with
        and ids_with[0] == int(bos_id)
        and (not ids_without or ids_without[0] != int(bos_id))
    )


def assert_single_bos(
    tokenizer: Any,
    prompt_text: str,
    add_special_tokens: bool,
    context: str = "prompt",
    expect_bos: bool | None = None,
) -> list[int]:
    """Tokenize `prompt_text` and assert exact BOS parity (no missing, unexpected, or double BOS)."""
    enc = tokenizer([prompt_text], add_special_tokens=add_special_tokens)
    raw_ids = enc["input_ids"][0]
    prompt_ids = [int(x) for x in (raw_ids.tolist() if hasattr(raw_ids, "tolist") else raw_ids)]
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if expect_bos is None:
        expect_bos = tokenizer_auto_adds_bos(tokenizer)
    if bos_id is not None:
        if len(prompt_ids) >= 2 and prompt_ids[0] == int(bos_id) and prompt_ids[1] == int(bos_id):
            raise RuntimeError(
                f"Double-BOS bug detected ({context}): input_ids[:5]={prompt_ids[:5]} "
                f"(bos_token_id={bos_id})"
            )
        if expect_bos:
            if not prompt_ids or prompt_ids[0] != int(bos_id):
                raise RuntimeError(
                    f"Single-BOS check failed ({context}): expected input_ids[0]=={bos_id}, "
                    f"got {prompt_ids[:5]}"
                )
        else:
            if prompt_ids and prompt_ids[0] == int(bos_id):
                raise RuntimeError(
                    f"Unexpected BOS injected ({context}): tokenizer post-processor does not "
                    f"prepend BOS, yet input_ids[0]=={bos_id} ({prompt_ids[:5]})"
                )
    return prompt_ids


class GRPOWatchdog:
    """Mid-run circuit breaker protecting Colab CU against NaN loss, KL blowup, or collapse."""

    def __init__(
        self,
        max_kl: float = 10.0,
        max_zero_std_steps: int = 15,
        frozen_kl_check_step: int = 25,
        random_reward: bool = False,
    ) -> None:
        self.max_kl = float(max_kl)
        self.max_zero_std_steps = int(max_zero_std_steps)
        self.frozen_kl_check_step = int(frozen_kl_check_step)
        self.random_reward = bool(random_reward)
        self.consecutive_zero_std_steps: int = 0
        self.abort_reason: str | None = None

    def check_metrics(
        self,
        step: int,
        loss: float | None = None,
        kl: float | None = None,
        std_reward: float | None = None,
    ) -> str | None:
        """Evaluate circuit-breaker conditions; return abort reason string or None if healthy."""
        if loss is not None and (math.isnan(loss) or math.isinf(loss)):
            self.abort_reason = f"non_finite_loss (step={step}, loss={loss})"
            return self.abort_reason

        if kl is not None:
            if math.isnan(kl) or math.isinf(kl):
                self.abort_reason = f"non_finite_kl (step={step}, kl={kl})"
                return self.abort_reason
            if kl > self.max_kl:
                self.abort_reason = f"kl_explosion (step={step}, kl={kl:.4f} > {self.max_kl})"
                return self.abort_reason

        if not self.random_reward and std_reward is not None:
            if abs(std_reward) <= 1e-12:
                self.consecutive_zero_std_steps += 1
            else:
                self.consecutive_zero_std_steps = 0
            if self.consecutive_zero_std_steps >= self.max_zero_std_steps:
                self.abort_reason = (
                    f"sustained_zero_reward_variance "
                    f"(step={step}, consecutive_zero_std_steps={self.consecutive_zero_std_steps})"
                )
                return self.abort_reason

        if (
            not self.random_reward
            and step >= self.frozen_kl_check_step
            and kl is not None
            and abs(kl) <= 1e-12
        ):
            self.abort_reason = (
                f"frozen_policy_zero_kl (step={step}, kl={kl}; zero gradient drift from reference)"
            )
            return self.abort_reason

        return None


def _extract_completion_text(item: Any) -> str:
    """Normalize TRL completion item (plain string or chat message list) into a string."""
    if isinstance(item, str):
        return item
    if isinstance(item, list) and item:
        last = item[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    return str(item)


def format_grpo_completion(raw_completion: str, prompt_primed_assumption: bool = True) -> str:
    """Reconstruct complete structured text from a raw GRPO rollout completion."""
    cleaned = truncate_at_stop(raw_completion, GRPO_STOP_STRINGS)
    if prompt_primed_assumption and "CURRENT_ASSUMPTION:" not in cleaned:
        return f"CURRENT_ASSUMPTION:{cleaned}"
    return cleaned


def build_grpo_prompt_rows(
    oracle: PhysicsOracle,
    symbol_swap: bool = False,
    num_rows: int = 800,
    bos_token: str | None = None,
    shuffle_prompt_rows: bool = False,
    seed: int = 42,
    seed_offset: int = 0,
) -> list[dict[str, str]]:
    """Build deterministic era-pure prompt rows for GRPOTrainer, checking zero leakage.

    TRL's `GRPOTrainer._generate_and_score_completions` tokenizes prompts with
    `add_special_tokens=False`, assuming chat templates already embedded BOS.
    For raw Llama-3 base models (like `typewriter-1913-7B-base`), stripping
    `<|begin_of_text|>` destroys position-0 attention sinks and causes instant
    token-repetition collapse. Passing `bos_token=tokenizer.bos_token` preserves
    the exact single BOS token that pretraining and Option B SFT used.

    When `shuffle_prompt_rows=True`, each row deterministically permutes the
    visible observation table rows (`shuffle_seed = seed + seed_offset + idx`)
    while keeping the held-out extrapolation split 100% fixed.
    """
    n = max(1, int(num_rows))
    if not shuffle_prompt_rows:
        prompt = oracle.get_prompt(symbol_swap=symbol_swap)
        leaks = find_banned_terms(prompt)
        if leaks:
            raise RuntimeError(f"Post-1913 prompt leakage detected in {oracle.name}: {leaks}")
        if bos_token and not prompt.startswith(bos_token):
            prompt = f"{bos_token}{prompt}"
        return [{"prompt": prompt} for _ in range(n)]

    rows: list[dict[str, str]] = []
    base_shuffle_seed = int(seed) + int(seed_offset)
    for idx in range(n):
        prompt = oracle.get_prompt(symbol_swap=symbol_swap, shuffle_seed=base_shuffle_seed + idx)
        if idx < 2:
            leaks = find_banned_terms(prompt)
            if leaks:
                raise RuntimeError(f"Post-1913 prompt leakage detected in {oracle.name}: {leaks}")
        if bos_token and not prompt.startswith(bos_token):
            prompt = f"{bos_token}{prompt}"
        rows.append({"prompt": prompt})
    return rows


class GRPORewardWrapper:
    """Deterministic SymPy oracle reward callable compatible with TRL `GRPOTrainer`."""

    def __init__(
        self,
        oracle: PhysicsOracle,
        model_id: str,
        adapter_init: str | None = None,
        init_adapter: str | None = None,
        seed: int = 42,
        step_offset: int = 0,
        prompt_shuffle_seed_offset: int = 0,
        kl_beta: float = 0.03,
        symbol_swap: bool = False,
        random_reward: bool = False,
        parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
        reward_version: str = "v1",
        scale_rewards: bool = True,
        loss_type: str = "grpo",
        lr_scheduler: str = "cosine",
        shuffle_prompt_rows: bool = False,
        prompt_primed_assumption: bool = True,
        tokenizer: Any | None = None,
        max_completion_length: int = 128,
    ) -> None:
        if reward_version not in VALID_REWARD_VERSIONS:
            raise ValueError(f"Unsupported reward_version {reward_version!r}")
        self.oracle = oracle
        self.model_id = model_id
        self.adapter_init = adapter_init
        self.init_adapter = init_adapter
        self.seed = int(seed)
        self.step_offset = int(step_offset)
        self.prompt_shuffle_seed_offset = int(prompt_shuffle_seed_offset)
        self.kl_beta = float(kl_beta)
        self.symbol_swap = bool(symbol_swap)
        self.random_reward = bool(random_reward)
        self.parsimony_weight = float(parsimony_weight)
        self.reward_version = str(reward_version)
        self.scale_rewards = bool(scale_rewards)
        self.loss_type = str(loss_type)
        self.lr_scheduler = str(lr_scheduler)
        self.shuffle_prompt_rows = bool(shuffle_prompt_rows)
        self.prompt_primed_assumption = bool(prompt_primed_assumption)
        self.tokenizer = tokenizer
        self.max_completion_length = int(max_completion_length)
        self.__name__ = f"oracle_{oracle.name}"

        self.call_count: int = 0
        self.last_batch_scores: list[dict[str, Any]] = []
        self.recent_scores: list[dict[str, Any]] = []

    def _measure_completion_length(self, raw_text: str) -> tuple[int, bool]:
        """Return `(num_tokens, eos_stopped)` for completion-length & truncation monitoring."""
        if self.tokenizer is not None:
            try:
                tok_ids = self.tokenizer.encode(raw_text, add_special_tokens=False)
                tok_len = len(tok_ids)
            except Exception:
                tok_len = len(raw_text.split())
        else:
            tok_len = len(raw_text.split())
        has_end = (
            "\nEND" in raw_text
            or "\r\nEND" in raw_text
            or raw_text.rstrip().endswith("END")
        )
        eos_stopped = bool(has_end or tok_len < self.max_completion_length)
        return int(tok_len), eos_stopped

    def __call__(self, completions: Sequence[Any], **kwargs: Any) -> list[float]:
        """Score a TRL GRPO completion batch and record full diagnostic dicts."""
        self.call_count += 1
        batch_scores: list[dict[str, Any]] = []
        rewards: list[float] = []

        for idx, item in enumerate(completions):
            raw_text = _extract_completion_text(item)
            tok_len, eos_stopped = self._measure_completion_length(raw_text)
            full_text = format_grpo_completion(
                raw_text, prompt_primed_assumption=self.prompt_primed_assumption
            )
            # Derive deterministic per-call seed for random_reward control reproducibility.
            call_seed = self.seed + (self.step_offset + self.call_count) * 10000 + idx
            scored = self.oracle.score_completion(
                full_text,
                symbol_swap=self.symbol_swap,
                random_reward=self.random_reward,
                seed=call_seed,
                parsimony_weight=self.parsimony_weight,
                reward_version=self.reward_version,
            )
            scored["raw_completion"] = raw_text
            scored["completion_tokens"] = tok_len
            scored["eos_stopped"] = eos_stopped
            batch_scores.append(scored)
            rewards.append(float(scored["reward"]))

        self.last_batch_scores = batch_scores
        self.recent_scores.extend(batch_scores)
        return rewards

    def pop_recent_scores(self) -> list[dict[str, Any]]:
        """Drain accumulated score dicts since the last logging step (fallback to last batch)."""
        if self.recent_scores:
            drained = list(self.recent_scores)
            self.recent_scores.clear()
            return drained
        return list(self.last_batch_scores)

    def build_log_record(
        self,
        step: int,
        scores: Sequence[dict[str, Any]],
        kl: float | None = None,
        grad_norm: float | None = None,
        learning_rate: float | None = None,
        loss: float | None = None,
        peak_vram_gb: float | None = None,
        include_raw_samples: bool = False,
        abort_reason: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate scored completions into the mandatory AGENTS.md JSONL schema."""
        n = len(scores)
        if n == 0:
            raise ValueError("Cannot build GRPO log record from empty score list")

        rewards = [float(s["reward"]) for s in scores]
        verifier_rewards = [float(s["verifier_reward"]) for s in scores]
        syntax_rows = [s for s in scores if s["syntax_ok"]]
        solved_count = sum(1 for s in scores if s["is_solved"])

        unique_exprs = {s["parsed_expr"] for s in syntax_rows if s.get("parsed_expr") is not None}
        unique_eq_ratio = float(len(unique_exprs) / len(syntax_rows)) if syntax_rows else 0.0
        div_rate = (
            float(np.mean([1.0 if s.get("has_div_op") else 0.0 for s in syntax_rows]))
            if syntax_rows
            else 0.0
        )
        pow_rate = (
            float(np.mean([1.0 if s.get("has_pow_op") else 0.0 for s in syntax_rows]))
            if syntax_rows
            else 0.0
        )

        comp_tokens = [
            int(s["completion_tokens"]) for s in scores if s.get("completion_tokens") is not None
        ]
        eos_flags = [
            1.0 if s["eos_stopped"] else 0.0 for s in scores if s.get("eos_stopped") is not None
        ]

        pass_at_1 = estimate_pass_at_k(n, solved_count, 1)
        pass_at_16 = estimate_pass_at_k(n, solved_count, min(16, n))

        top_sorted = sorted(scores, key=lambda s: float(s["reward"]), reverse=True)[:3]
        top_samples = [
            {
                "assumption": s["assumption"],
                "equation": s["equation"],
                "reward": float(s["reward"]),
                "redundancy_nodes": s.get("redundancy_nodes"),
            }
            for s in top_sorted
        ]

        redund_vals = [
            int(s["redundancy_nodes"])
            for s in syntax_rows
            if s.get("redundancy_nodes") is not None
        ]
        solved_rows = [s for s in scores if s["is_solved"]]
        solved_redund_flags = [
            1.0 if (s.get("redundancy_nodes") or 0) > 0 else 0.0 for s in solved_rows
        ]

        def _finite_or_none(val: float | None) -> float | None:
            return float(val) if (val is not None and np.isfinite(val)) else None

        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "train_grpo_version": TRAIN_GRPO_VERSION,
            "reward_version": self.reward_version,
            "scale_rewards": self.scale_rewards,
            "loss_type": self.loss_type,
            "lr_scheduler": self.lr_scheduler,
            "shuffle_prompt_rows": self.shuffle_prompt_rows,
            "prompt_shuffle_seed_offset": self.prompt_shuffle_seed_offset,
            "step": int(step),
            "step_offset": self.step_offset,
            "cumulative_step": int(step) + self.step_offset,
            "model_id": self.model_id,
            "adapter_init": self.adapter_init,
            "init_adapter": self.init_adapter,
            "target": self.oracle.name,
            "seed": self.seed,
            "kl_beta": self.kl_beta,
            "symbol_swap": self.symbol_swap,
            "random_reward": self.random_reward,
            "parsimony_weight": self.parsimony_weight,
            "num_scored": n,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "max_reward": float(np.max(rewards)),
            "mean_verifier_reward": float(np.mean(verifier_rewards)),
            "syntax_rate": float(len(syntax_rows) / n),
            "dim_ok_rate": float(np.mean([1.0 if s["dim_ok"] else 0.0 for s in scores])),
            "div_rate": div_rate,
            "pow_rate": pow_rate,
            "mean_completion_tokens": float(np.mean(comp_tokens)) if comp_tokens else None,
            "eos_stop_rate": float(np.mean(eos_flags)) if eos_flags else None,
            "mean_ast_nodes": (
                float(np.mean([int(s["ast_nodes"]) for s in syntax_rows]))
                if syntax_rows
                else None
            ),
            "mean_raw_ast_nodes": (
                float(
                    np.mean(
                        [
                            int(s["raw_ast_nodes"])
                            for s in syntax_rows
                            if s.get("raw_ast_nodes") is not None
                        ]
                    )
                )
                if syntax_rows and any(s.get("raw_ast_nodes") is not None for s in syntax_rows)
                else None
            ),
            "mean_redundancy_nodes": float(np.mean(redund_vals)) if redund_vals else None,
            "redundancy_rate": (
                float(np.mean([1.0 if v > 0 else 0.0 for v in redund_vals]))
                if redund_vals
                else 0.0
            ),
            "solved_redundancy_rate": (
                float(np.mean(solved_redund_flags)) if solved_redund_flags else None
            ),
            "mean_prior_distance": (
                float(np.mean([int(s["prior_distance"]) for s in syntax_rows]))
                if syntax_rows
                else None
            ),
            "extrap_mse": (
                float(np.mean([float(s["extrap_mse"]) for s in syntax_rows]))
                if syntax_rows
                else None
            ),
            "pass_at_1": pass_at_1,
            "pass_at_16": pass_at_16,
            "unique_equation_count": len(unique_exprs),
            "unique_equation_ratio": unique_eq_ratio,
            "kl": _finite_or_none(kl),
            "grad_norm": _finite_or_none(grad_norm),
            "learning_rate": _finite_or_none(learning_rate),
            "loss": _finite_or_none(loss),
            "peak_vram_gb": _finite_or_none(peak_vram_gb),
            "top_samples": top_samples,
        }
        if include_raw_samples or step in RAW_SAMPLE_MILESTONE_STEPS or abort_reason is not None:
            record["raw_samples"] = [
                {
                    "raw_completion": s.get("raw_completion"),
                    "assumption": s.get("assumption"),
                    "equation": s.get("equation"),
                    "reward": float(s["reward"]),
                    "verifier_reward": float(s["verifier_reward"]),
                    "syntax_ok": bool(s["syntax_ok"]),
                    "dim_ok": bool(s["dim_ok"]),
                    "raw_ast_nodes": s.get("raw_ast_nodes"),
                    "redundancy_nodes": s.get("redundancy_nodes"),
                    "completion_tokens": s.get("completion_tokens"),
                    "eos_stopped": s.get("eos_stopped"),
                }
                for s in top_sorted + list(scores[:3])
            ][:6]
        if abort_reason is not None:
            record["abort_reason"] = abort_reason
        return record


class JSONLMetricLogger:
    """Append-only JSONL metric logger with immediate Google Drive mirroring."""

    def __init__(self, local_jsonl_path: Path, drive_dir: Path | None = None) -> None:
        self.local_jsonl_path = local_jsonl_path
        self.drive_dir = drive_dir
        self.local_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        with self.local_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if self.drive_dir is not None and self.drive_dir.parent.exists():
            self.drive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.local_jsonl_path, self.drive_dir / self.local_jsonl_path.name)


def _assert_non_empty_adapter(adapter_dir: Path) -> Path:
    for fname in ("adapter_model.safetensors", "adapter_model.bin"):
        cand = adapter_dir / fname
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    raise FileNotFoundError(
        f"Expected non-empty adapter_model.safetensors or adapter_model.bin in {adapter_dir}"
    )


def _peak_vram_gb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 3))
    except Exception:
        pass
    return None


def verify_peft_kl_reference_anchor(peft_model: Any) -> dict[str, int]:
    """Assert trainable LoRA weights are active while frozen reference base weights are untouched.

    Ensures that when `--init-adapter` loads an existing GRPO adapter (e.g., Step-200
    de_broglie LoRA) on top of the frozen Option B merged base model:
      1. `disable_adapter()` is available so TRL evaluates KL strictly against frozen Option B base.
      2. Trainable LoRA parameters exist (`trainable_lora_params > 0`).
      3. Zero non-LoRA base parameters are trainable (`trainable_base_params == 0`).
    """
    if not hasattr(peft_model, "disable_adapter"):
        raise RuntimeError(
            "Loaded --init-adapter model lacks `disable_adapter()`; cannot anchor KL to Option B reference."
        )
    trainable_lora = 0
    trainable_base = 0
    frozen_base = 0
    for name, param in peft_model.named_parameters():
        numel = int(param.numel()) if hasattr(param, "numel") else int(getattr(param, "size", 1))
        is_lora = "lora_" in name
        if bool(getattr(param, "requires_grad", False)):
            if is_lora:
                trainable_lora += numel
            else:
                trainable_base += numel
        else:
            if not is_lora:
                frozen_base += numel

    if trainable_lora <= 0:
        raise RuntimeError(
            "Loaded --init-adapter has 0 trainable LoRA parameters (`is_trainable=True` failed)."
        )
    if trainable_base > 0:
        raise RuntimeError(
            f"Frozen Option B reference base weights became trainable ({trainable_base} params)!"
        )
    return {
        "trainable_lora_params": trainable_lora,
        "trainable_base_params": trainable_base,
        "frozen_base_params": frozen_base,
    }


def attach_trainable_init_adapter(
    merged_base_model: Any,
    init_adapter_dir: Path,
    peft_from_pretrained_fn: Any | None = None,
) -> tuple[Any, dict[str, int]]:
    """Attach an existing GRPO LoRA adapter as trainable weights on top of frozen Option B base."""
    _assert_non_empty_adapter(init_adapter_dir)
    if not (init_adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {init_adapter_dir}")

    # Explicitly freeze every merged Option B base parameter before attaching trainable LoRA.
    for param in merged_base_model.parameters():
        param.requires_grad = False

    if peft_from_pretrained_fn is None:
        from peft import PeftModel

        peft_from_pretrained_fn = PeftModel.from_pretrained

    peft_model = peft_from_pretrained_fn(
        merged_base_model, str(init_adapter_dir), is_trainable=True
    )
    if hasattr(peft_model, "config"):
        peft_model.config.use_cache = False
    if hasattr(peft_model, "enable_input_require_grads"):
        peft_model.enable_input_require_grads()

    stats = verify_peft_kl_reference_anchor(peft_model)
    return peft_model, stats


def _load_merged_reference_and_fresh_lora(
    model_id: str,
    init_adapter_path: str | None,
    init_adapter: str | None,
    backend: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    max_seq_length: int,
) -> tuple[Any, Any, Any, str]:
    """Load base weights, merge Option B cold-start adapter as frozen KL reference, attach LoRA.

    Returns `(model, tokenizer, peft_config_or_none, resolved_backend)`.
    - Default (`init_adapter is None`): returns `peft_config = LoraConfig(...)` so `GRPOTrainer`
      wraps a fresh GRPO LoRA on top of the frozen Option B merged base (`disable_adapter()` ==
      Option B reference).
    - Continuation (`init_adapter` set, e.g., Step-200 GRPO adapter): attaches that adapter via
      `PeftModel.from_pretrained(merged_model, init_adapter, is_trainable=True)` with
      `peft_config = None`. Because `is_peft_model(model)` is True, TRL sets `ref_model = None`
      and computes KL via `disable_adapter()` — keeping KL strictly anchored to the original
      frozen Option B merged base weights (NOT the Step-200 adapter).
    """
    import torch
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if init_adapter:
        init_grpo_dir = Path(init_adapter)
        _assert_non_empty_adapter(init_grpo_dir)
        if not (init_grpo_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter_config.json in {init_grpo_dir}")
        if backend == "unsloth":
            raise ValueError(
                "--init-adapter continuation requires --backend peft_bf16 (not unsloth)."
            )

    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    print(f"[GRPO] Loading base weights {model_id!r} in {dtype}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=False,
    )

    if init_adapter_path:
        ap = Path(init_adapter_path)
        _assert_non_empty_adapter(ap)
        if not (ap / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Missing adapter_config.json in {ap}")
        print(f"[GRPO] Merging cold-start adapter {ap} into frozen KL reference weights...")
        peft_init = PeftModel.from_pretrained(base_model, str(ap))
        merged_model = peft_init.merge_and_unload()
        del peft_init
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[GRPO] Cold-start adapter merged; KL reference is now anchored to Option B policy.")
    else:
        merged_model = base_model
        print("[GRPO] No --init-adapter-path set; KL reference anchored directly to base model.")

    # Continuation path: attach pre-trained GRPO LoRA as trainable weights on frozen Option B base.
    if init_adapter:
        init_grpo_dir = Path(init_adapter)
        print(
            f"[GRPO] Loading trainable continuation LoRA from {init_grpo_dir} "
            "on top of frozen Option B KL reference base..."
        )
        peft_model, stats = attach_trainable_init_adapter(
            merged_model, init_grpo_dir, peft_from_pretrained_fn=PeftModel.from_pretrained
        )
        print(
            f"[GRPO] Continuation LoRA attached cleanly: "
            f"trainable_lora={stats['trainable_lora_params']:,} | "
            f"trainable_base={stats['trainable_base_params']} | "
            f"frozen_base={stats['frozen_base_params']:,} "
            "(KL reference strictly anchored to Option B via disable_adapter()).",
            flush=True,
        )
        return peft_model, tokenizer, None, "peft_bf16_continued"

    # Optional Unsloth 4-bit QLoRA path (with automatic safe fallback to PEFT BF16 when backend='auto').
    if backend in ("unsloth", "auto"):
        try:
            from unsloth import FastLanguageModel

            merged_tmp = Path("/tmp/merged_option_b_ref")
            if merged_tmp.exists():
                shutil.rmtree(merged_tmp)
            merged_tmp.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(merged_tmp), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_tmp))
            del merged_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            u_model, u_tok = FastLanguageModel.from_pretrained(
                model_name=str(merged_tmp),
                max_seq_length=max_seq_length,
                load_in_4bit=True,
                dtype=dtype,
            )
            if u_tok.pad_token_id is None:
                u_tok.pad_token = u_tok.eos_token
            u_tok.padding_side = "left"

            u_model = FastLanguageModel.get_peft_model(
                u_model,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.0,
                target_modules=target_modules,
                use_gradient_checkpointing="unsloth",
                random_state=42,
            )
            print("[GRPO] Initialized Unsloth 4-bit QLoRA on merged Option B reference weights.")
            return u_model, u_tok, None, "unsloth_4bit"
        except Exception as exc:
            if backend == "unsloth":
                raise RuntimeError(f"--backend unsloth requested but failed: {exc}") from exc
            print(f"[GRPO] Unsloth unavailable/incompatible ({exc}); using clean PEFT+TRL BF16.")

    # Clean PEFT + TRL BF16 path (ideal for Colab A100 40GB/80GB; zero quantization error).
    merged_model.config.use_cache = False
    if hasattr(merged_model, "enable_input_require_grads"):
        merged_model.enable_input_require_grads()
    fresh_lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    print(
        f"[GRPO] Initialized PEFT+TRL BF16 with fresh GRPO LoRA (r={lora_r}, alpha={lora_alpha}) "
        "on frozen merged reference."
    )
    return merged_model, tokenizer, fresh_lora_cfg, "peft_bf16"


def _run_post_training_eval(
    model: Any,
    tokenizer: Any,
    target_name: str,
    model_id: str,
    symbol_swap: bool,
    parsimony_weight: float,
    seed: int,
    num_samples: int = 16,
    max_new_tokens: int = 128,
    eval_temps: Sequence[float] = (0.8,),
    reward_version: str = "v1",
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, dict[str, Any]]]:
    """Run clean multi-temperature post-training pass@k evaluation with fresh rollouts."""
    import torch

    oracle = get_oracle(target_name)
    prompt = oracle.get_prompt(symbol_swap=symbol_swap)
    bos_tok = getattr(tokenizer, "bos_token", None)
    use_add_special = not (bool(bos_tok) and prompt.startswith(str(bos_tok)))
    assert_single_bos(
        tokenizer,
        prompt,
        add_special_tokens=use_add_special,
        context="post_training_eval",
    )

    temps = [float(t) for t in eval_temps] if eval_temps else [0.8]
    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    all_records: list[dict[str, Any]] = []
    summaries_by_temp: dict[str, dict[str, Any]] = {}

    for t_idx, temp in enumerate(temps):
        t_seed = int(seed) + t_idx * 1000
        torch.manual_seed(t_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(t_seed)

        completions: list[str] = []
        batch_size = 4
        remaining = int(num_samples)
        while remaining > 0:
            cur_bs = min(batch_size, remaining)
            inputs = tokenizer(
                [prompt] * cur_bs,
                return_tensors="pt",
                padding=True,
                add_special_tokens=use_add_special,
            ).to(device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gen_ids = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=max(float(temp), 1e-5),
                    top_p=0.95,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for row in gen_ids:
                raw = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
                completions.append(format_grpo_completion(raw, prompt_primed_assumption=True))
            remaining -= cur_bs

        t_records, t_summary = evaluate_completions_for_target(
            target_name=target_name,
            completions=completions,
            model_id=model_id,
            symbol_swap=symbol_swap,
            parsimony_weight=parsimony_weight,
            seed=t_seed,
            prime_prefix=True,
            use_few_shot=False,
            reward_version=reward_version,
        )
        t_summary["eval_temperature"] = float(temp)
        for rec in t_records:
            rec["eval_temperature"] = float(temp)
        all_records.extend(t_records)
        summaries_by_temp[f"{temp:.2f}"] = t_summary

    model.config.use_cache = prev_cache
    primary_summary = summaries_by_temp[f"{temps[0]:.2f}"]
    return all_records, primary_summary, summaries_by_temp


def _install_eval_cache_generate_guard(model: Any) -> None:
    """Ensure `model.generate()` runs in eval mode with KV cache enabled during GRPO rollouts.

    TRL 0.15-0.19 `GRPOTrainer` with `gradient_checkpointing=True` can invoke `model.generate()`
    while `model.training=True` and `use_cache=False`, which clashes with activation checkpointing
    and triggers single-token repetition loops (observed in Phase 3 Run #1) and slow rollouts.
    """
    orig_generate = model.generate

    def _guarded_generate(*args: Any, **kwargs: Any) -> Any:
        was_training = bool(model.training)
        prev_cache = getattr(model.config, "use_cache", False)
        prev_gc = bool(getattr(model, "is_gradient_checkpointing", False))
        try:
            model.eval()
            model.config.use_cache = True
            if prev_gc and hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            kwargs.pop("token_type_ids", None)
            kwargs.setdefault("use_cache", True)
            return orig_generate(*args, **kwargs)
        finally:
            if prev_gc and hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            model.config.use_cache = prev_cache
            model.train(was_training)

    model.generate = _guarded_generate


def _run_step0_preflight_check(
    model: Any,
    tokenizer: Any,
    oracle: PhysicsOracle,
    grpo_prompt: str,
    symbol_swap: bool,
    parsimony_weight: float,
    temperature: float,
    max_completion_length: int,
    seed: int,
    num_samples: int = 16,
    expect_bos: bool | None = None,
    reward_version: str = "v1",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Verify TRL-exact tokenization parity + live Step-0 syntax health (caller persists before abort)."""
    import torch

    prompt_ids = assert_single_bos(
        tokenizer,
        grpo_prompt,
        add_special_tokens=False,
        context="grpo_step0_preflight",
        expect_bos=expect_bos,
    )
    bos_id = getattr(tokenizer, "bos_token_id", None)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model.eval()
    prev_cache = getattr(model.config, "use_cache", True)
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device

    scored_rows: list[dict[str, Any]] = []
    batch_size = 4
    remaining = num_samples
    prompt_len = len(prompt_ids)
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        inputs = tokenizer(
            [grpo_prompt] * cur_bs,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_completion_length,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for row in gen_ids:
            gen_slice = row[prompt_len:]
            raw = tokenizer.decode(gen_slice, skip_special_tokens=True)
            tok_len = len(tokenizer.encode(raw, add_special_tokens=False))
            has_end = "\nEND" in raw or "\r\nEND" in raw or raw.rstrip().endswith("END")
            full = format_grpo_completion(raw, prompt_primed_assumption=True)
            scored = oracle.score_completion(
                full,
                symbol_swap=symbol_swap,
                random_reward=False,
                seed=seed,
                parsimony_weight=parsimony_weight,
                reward_version=reward_version,
            )
            scored["raw_completion"] = raw
            scored["completion_tokens"] = int(tok_len)
            scored["eos_stopped"] = bool(has_end or tok_len < max_completion_length)
            scored_rows.append(scored)
        remaining -= cur_bs

    model.config.use_cache = prev_cache
    model.train()

    rewards = [float(s["reward"]) for s in scored_rows]
    syntax_rows = [s for s in scored_rows if s["syntax_ok"]]
    syntax_rate = float(len(syntax_rows) / len(scored_rows))
    div_rate = (
        float(np.mean([1.0 if s.get("has_div_op") else 0.0 for s in syntax_rows]))
        if syntax_rows
        else 0.0
    )
    pow_rate = (
        float(np.mean([1.0 if s.get("has_pow_op") else 0.0 for s in syntax_rows]))
        if syntax_rows
        else 0.0
    )
    std_rew = float(np.std(rewards))
    mean_rew = float(np.mean(rewards))
    print(
        f"[PREFLIGHT] prompt_tokens={prompt_len} | expect_bos={expect_bos} | "
        f"first_ids={prompt_ids[:3]} | n={num_samples} | reward_version={reward_version} | "
        f"syntax_rate={syntax_rate:.2f} | div={div_rate:.2f} pow={pow_rate:.2f} | "
        f"rew={mean_rew:+.3f}+/-{std_rew:.3f}",
        flush=True,
    )
    for idx, s in enumerate(sorted(scored_rows, key=lambda x: float(x["reward"]), reverse=True)[:3], 1):
        print(
            f"  [preflight top{idx}] rew={s['reward']:+.3f} | eq={s['equation']} | "
            f"assump={str(s['assumption'])[:85]}",
            flush=True,
        )

    return (
        {
            "prompt_tokens": prompt_len,
            "syntax_rate": syntax_rate,
            "mean_reward": mean_rew,
            "std_reward": std_rew,
        },
        scored_rows,
    )


def resolve_grpo_config_kwargs(
    valid_params: set[str],
    param_defaults: dict[str, Any],
    output_dir: Path,
    max_steps: int,
    group_size: int,
    kl_beta: float,
    temperature: float,
    lr: float,
    save_steps: int,
    max_prompt_length: int,
    max_completion_length: int,
    seed: int,
    use_cuda: bool = False,
    use_bf16: bool = False,
    scale_rewards: bool = True,
    loss_type: str = "grpo",
    lr_scheduler: str = "cosine",
    min_lr_ratio: float = 0.3,
) -> dict[str, Any]:
    """Build version-adaptive TRL `GRPOConfig` kwargs (testable on CPU without TRL installed)."""
    if loss_type not in VALID_LOSS_TYPES:
        raise ValueError(f"Unsupported loss_type {loss_type!r}. Expected one of {VALID_LOSS_TYPES}")
    if lr_scheduler not in VALID_LR_SCHEDULERS:
        raise ValueError(
            f"Unsupported lr_scheduler {lr_scheduler!r}. Expected one of {VALID_LR_SCHEDULERS}"
        )

    per_device_bs = min(8, group_size)
    while group_size % per_device_bs != 0 and per_device_bs > 1:
        per_device_bs -= 1
    grad_accum = max(1, group_size // per_device_bs)

    # Adapt `scale_rewards` across TRL 0.15–0.19 (bool) and TRL 0.19+/0.20+ (str enum).
    scale_default = param_defaults.get("scale_rewards", True)
    if isinstance(scale_default, str):
        resolved_scale_rewards: Any = "group" if scale_rewards else "none"
    else:
        resolved_scale_rewards = bool(scale_rewards)

    candidate_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "max_steps": int(max_steps),
        "per_device_train_batch_size": per_device_bs,
        "gradient_accumulation_steps": grad_accum,
        "num_generations": int(group_size),
        "generation_batch_size": int(group_size),
        "beta": float(kl_beta),
        "temperature": float(temperature),
        "top_p": 0.95,
        "learning_rate": float(lr),
        "lr_scheduler_type": str(lr_scheduler),
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "max_prompt_length": int(max_prompt_length),
        "max_completion_length": int(max_completion_length),
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": int(save_steps),
        "save_total_limit": 3,
        "bf16": bool(use_bf16),
        "fp16": bool(use_cuda and not use_bf16),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "report_to": "none",
        "seed": int(seed),
        "use_vllm": False,
        "remove_unused_columns": False,
        "scale_rewards": resolved_scale_rewards,
        "loss_type": str(loss_type),
    }
    if lr_scheduler == "cosine_with_min_lr":
        candidate_kwargs["lr_scheduler_kwargs"] = {"min_lr_rate": float(min_lr_ratio)}

    return {k: v for k, v in candidate_kwargs.items() if k in valid_params}


def _build_grpo_config(
    output_dir: Path,
    max_steps: int,
    group_size: int,
    kl_beta: float,
    temperature: float,
    lr: float,
    save_steps: int,
    max_prompt_length: int,
    max_completion_length: int,
    seed: int,
    scale_rewards: bool = True,
    loss_type: str = "grpo",
    lr_scheduler: str = "cosine",
    min_lr_ratio: float = 0.3,
) -> Any:
    """Construct TRL `GRPOConfig` cleanly across TRL 0.14–0.20+ API versions."""
    import torch
    import trl
    from trl import GRPOConfig

    trl_ver = getattr(trl, "__version__", "unknown")
    use_cuda = bool(torch.cuda.is_available())
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    sig_params = inspect.signature(GRPOConfig.__init__).parameters
    valid_params = set(sig_params.keys())
    param_defaults = {
        k: p.default
        for k, p in sig_params.items()
        if p.default is not inspect.Parameter.empty
    }
    filtered_kwargs = resolve_grpo_config_kwargs(
        valid_params=valid_params,
        param_defaults=param_defaults,
        output_dir=output_dir,
        max_steps=max_steps,
        group_size=group_size,
        kl_beta=kl_beta,
        temperature=temperature,
        lr=lr,
        save_steps=save_steps,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        seed=seed,
        use_cuda=use_cuda,
        use_bf16=use_bf16,
        scale_rewards=scale_rewards,
        loss_type=loss_type,
        lr_scheduler=lr_scheduler,
        min_lr_ratio=min_lr_ratio,
    )
    # Fail-fast zero-silent-fallback checks for Dr. GRPO / scheduler parameters.
    if not scale_rewards and "scale_rewards" not in valid_params:
        raise RuntimeError(
            f"Installed trl=={trl_ver} GRPOConfig lacks `scale_rewards`; cannot disable std scaling."
        )
    if loss_type != "grpo" and "loss_type" not in valid_params:
        raise RuntimeError(
            f"Installed trl=={trl_ver} GRPOConfig lacks `loss_type`; requested {loss_type!r}."
        )
    if lr_scheduler == "cosine_with_min_lr" and "lr_scheduler_kwargs" not in valid_params:
        raise RuntimeError(
            f"Installed trl=={trl_ver} GRPOConfig lacks `lr_scheduler_kwargs` for cosine_with_min_lr."
        )

    cfg = GRPOConfig(**filtered_kwargs)
    print(
        f"[GRPO CONFIG] trl={trl_ver} | "
        f"GRPOConfig.scale_rewards={getattr(cfg, 'scale_rewards', None)!r} | "
        f"GRPOConfig.loss_type={getattr(cfg, 'loss_type', None)!r} | "
        f"GRPOConfig.lr_scheduler_type={getattr(cfg, 'lr_scheduler_type', None)!r} | "
        f"GRPOConfig.lr_scheduler_kwargs={getattr(cfg, 'lr_scheduler_kwargs', None)!r} | "
        f"beta={getattr(cfg, 'beta', kl_beta)} | temp={getattr(cfg, 'temperature', temperature)}",
        flush=True,
    )
    return cfg


def run_grpo_training(
    target: str = "mercury",
    model_id: str = DEFAULT_MODEL_ID,
    init_adapter_path: str | None = DEFAULT_COLDSTART_ADAPTER,
    init_adapter: str | None = None,
    backend: str = "peft_bf16",
    symbol_swap: bool = False,
    random_reward: bool = False,
    parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
    reward_version: str = "v1",
    scale_rewards: bool | None = None,
    loss_type: str | None = None,
    lr_scheduler: str | None = None,
    min_lr_ratio: float = 0.3,
    shuffle_prompt_rows: bool = False,
    step_offset: int = 0,
    prompt_shuffle_seed_offset: int = 0,
    kl_beta: float | None = None,
    group_size: int = 16,
    max_steps: int = 200,
    log_every: int = 25,
    save_steps: int = 100,
    seed: int = 42,
    temperature: float = 0.95,
    lr: float = 1e-5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    max_prompt_length: int = 1024,
    max_completion_length: int = 128,
    eval_k: int | None = None,
    eval_temps: Sequence[float] | None = None,
    resume_from_checkpoint: str | None = None,
    output_dir: Path = Path("results/phase3_mercury_pilot"),
    drive_dir: Path | None = Path(DEFAULT_DRIVE_PHASE3_DIR),
    allow_non_base: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end GRPO training with Drive checkpointing and post-training pass@k eval."""
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOTrainer

    validate_base_model_id(model_id, allow_non_base=allow_non_base)
    if target not in ORACLES:
        raise KeyError(f"Unsupported GRPO target {target!r}. Available: {sorted(ORACLES)}")
    if reward_version not in VALID_REWARD_VERSIONS:
        raise ValueError(f"Unsupported reward_version {reward_version!r}")
    if save_steps > 200 or save_steps < 1:
        raise ValueError(f"save_steps must satisfy 1 <= save_steps <= 200 (got {save_steps})")

    resolved = resolve_stage4b_defaults(
        reward_version=reward_version,
        scale_rewards=scale_rewards,
        loss_type=loss_type,
        lr_scheduler=lr_scheduler,
        kl_beta=kl_beta,
        eval_k=eval_k,
        eval_temps=eval_temps,
    )
    eff_scale_rewards: bool = resolved["scale_rewards"]
    eff_loss_type: str = resolved["loss_type"]
    eff_lr_scheduler: str = resolved["lr_scheduler"]
    eff_kl_beta: float = resolved["kl_beta"]
    eff_eval_k: int = resolved["eval_k"]
    eff_eval_temps: list[float] = resolved["eval_temps"]

    ver_info = get_code_version_info()
    print(
        f"[VERSION] scripts/train_grpo.py version={ver_info['version']} "
        f"sha256={ver_info['train_grpo_sha256']} | "
        f"oracles/base.py sha256={ver_info['oracles_base_sha256']}",
        flush=True,
    )

    oracle = get_oracle(target)
    output_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt_dir = output_dir / "checkpoints"
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Archive any previous non-resumed metrics log so fresh restarts never mix runs.
    local_jsonl_path = output_dir / "grpo_metrics.jsonl"
    if not resume_from_checkpoint:
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if local_jsonl_path.is_file():
            local_jsonl_path.rename(output_dir / f"grpo_metrics_prev_{ts_tag}.jsonl")
        if drive_dir is not None and (drive_dir / "grpo_metrics.jsonl").is_file():
            (drive_dir / "grpo_metrics.jsonl").rename(
                drive_dir / f"grpo_metrics_prev_{ts_tag}.jsonl"
            )

    init_adapter_clean = init_adapter_path if (init_adapter_path and str(init_adapter_path).strip()) else None
    init_grpo_adapter_clean = init_adapter if (init_adapter and str(init_adapter).strip()) else None
    model, tokenizer, peft_config, resolved_backend = _load_merged_reference_and_fresh_lora(
        model_id=model_id,
        init_adapter_path=init_adapter_clean,
        init_adapter=init_grpo_adapter_clean,
        backend=backend,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        max_seq_length=max_prompt_length + max_completion_length,
    )

    adds_bos = tokenizer_auto_adds_bos(tokenizer)
    bos_token = getattr(tokenizer, "bos_token", None) if adds_bos else None
    raw_prompt = oracle.get_prompt(symbol_swap=symbol_swap)
    eff_shuffle_offset = int(prompt_shuffle_seed_offset)
    if eff_shuffle_offset == 0 and step_offset > 0:
        eff_shuffle_offset = int(step_offset) * 10
    prompt_rows = build_grpo_prompt_rows(
        oracle,
        symbol_swap=symbol_swap,
        num_rows=max(max_steps * 4, 256),
        bos_token=bos_token,
        shuffle_prompt_rows=shuffle_prompt_rows,
        seed=seed,
        seed_offset=eff_shuffle_offset,
    )
    grpo_prompt_canonical = f"{bos_token}{raw_prompt}" if (bos_token and not raw_prompt.startswith(bos_token)) else raw_prompt
    grpo_ids = tokenizer(grpo_prompt_canonical, add_special_tokens=False)["input_ids"]
    ref_ids = tokenizer(raw_prompt, add_special_tokens=True)["input_ids"]
    if grpo_ids != ref_ids:
        raise RuntimeError(
            f"Prompt token-ID parity mismatch between TRL (add_special_tokens=False) and "
            f"SFT/Eval (add_special_tokens=True): grpo[:5]={grpo_ids[:5]} vs ref[:5]={ref_ids[:5]}"
        )
    sampled_lens = [
        len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"])
        for r in prompt_rows[:32]
    ]
    prompt_tok_len = max(len(grpo_ids), max(sampled_lens))
    effective_max_prompt_length = max(int(max_prompt_length), prompt_tok_len + 64)
    print(
        f"[GRPO] Prompt length={prompt_tok_len} tokens (max_prompt_length={effective_max_prompt_length}, "
        f"tokenizer_auto_adds_bos={adds_bos}, shuffle_prompt_rows={shuffle_prompt_rows}, "
        f"shuffle_seed_offset={eff_shuffle_offset}, step_offset={step_offset}, first_ids={grpo_ids[:3]})",
        flush=True,
    )

    reward_wrapper = GRPORewardWrapper(
        oracle=oracle,
        model_id=model_id,
        adapter_init=init_adapter_clean,
        init_adapter=init_grpo_adapter_clean,
        seed=seed,
        step_offset=step_offset,
        prompt_shuffle_seed_offset=eff_shuffle_offset,
        kl_beta=eff_kl_beta,
        symbol_swap=symbol_swap,
        random_reward=random_reward,
        parsimony_weight=parsimony_weight,
        reward_version=reward_version,
        scale_rewards=eff_scale_rewards,
        loss_type=eff_loss_type,
        lr_scheduler=eff_lr_scheduler,
        shuffle_prompt_rows=shuffle_prompt_rows,
        prompt_primed_assumption=True,
        tokenizer=tokenizer,
        max_completion_length=max_completion_length,
    )
    metric_logger = JSONLMetricLogger(
        local_jsonl_path=local_jsonl_path,
        drive_dir=drive_dir,
    )

    # Step-0 preflight generation sanity gate (persists step=0 to Drive BEFORE any fail-fast abort!).
    preflight_stats, preflight_scores = _run_step0_preflight_check(
        model=model,
        tokenizer=tokenizer,
        oracle=oracle,
        grpo_prompt=grpo_prompt_canonical,
        symbol_swap=symbol_swap,
        parsimony_weight=parsimony_weight,
        temperature=temperature,
        max_completion_length=max_completion_length,
        seed=seed,
        num_samples=16,
        expect_bos=adds_bos,
        reward_version=reward_version,
    )
    require_nonzero = bool(init_adapter_clean and not random_reward)
    preflight_abort = (
        "step0_preflight_zero_syntax (0/16 valid syntax before GRPO)"
        if (require_nonzero and preflight_stats["syntax_rate"] <= 0.0)
        else None
    )
    step0_record = reward_wrapper.build_log_record(
        step=0,
        scores=preflight_scores,
        kl=0.0,
        peak_vram_gb=_peak_vram_gb(),
        include_raw_samples=True,
        abort_reason=preflight_abort,
    )
    metric_logger.append(step0_record)
    if preflight_abort is not None:
        raise RuntimeError(f"[PREFLIGHT ABORT] {preflight_abort}")

    train_dataset = Dataset.from_list(prompt_rows)

    watchdog = GRPOWatchdog(
        max_kl=10.0,
        max_zero_std_steps=15,
        frozen_kl_check_step=25,
        random_reward=random_reward,
    )

    class GRPOAuditCallback(TrainerCallback):
        def __init__(self) -> None:
            self.latest_kl: float | None = None
            self.latest_grad_norm: float | None = None
            self.latest_lr: float | None = None
            self.latest_loss: float | None = None
            self.logged_steps: set[int] = set()

        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kw: Any) -> None:
            if not logs:
                return
            for key in ("kl", "objective/kl", "train/kl"):
                if key in logs and logs[key] is not None:
                    self.latest_kl = float(logs[key])
                    break
            for key in ("grad_norm", "train/grad_norm"):
                if key in logs and logs[key] is not None:
                    self.latest_grad_norm = float(logs[key])
                    break
            for key in ("learning_rate", "train/learning_rate"):
                if key in logs and logs[key] is not None:
                    self.latest_lr = float(logs[key])
                    break
            for key in ("loss", "train/loss"):
                if key in logs and logs[key] is not None:
                    self.latest_loss = float(logs[key])
                    break

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            step = int(state.global_step)
            # Check mid-run circuit breakers on EVERY step using the latest rollout batch.
            last_batch = reward_wrapper.last_batch_scores
            step_std = (
                float(np.std([float(s["reward"]) for s in last_batch]))
                if last_batch
                else None
            )
            abort_reason = watchdog.check_metrics(
                step=step,
                loss=self.latest_loss,
                kl=self.latest_kl,
                std_reward=step_std,
            )
            if abort_reason is not None:
                scores = reward_wrapper.pop_recent_scores() or last_batch
                if scores:
                    rec = reward_wrapper.build_log_record(
                        step=step,
                        scores=scores,
                        kl=self.latest_kl,
                        grad_norm=self.latest_grad_norm,
                        learning_rate=self.latest_lr,
                        loss=self.latest_loss,
                        peak_vram_gb=_peak_vram_gb(),
                        include_raw_samples=True,
                        abort_reason=abort_reason,
                    )
                    metric_logger.append(rec)
                abort_payload = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "step": step,
                    "abort_reason": abort_reason,
                    "train_grpo_version": TRAIN_GRPO_VERSION,
                    "latest_kl": self.latest_kl,
                    "latest_loss": self.latest_loss,
                    "latest_grad_norm": self.latest_grad_norm,
                }
                abort_path = output_dir / "abort_report.json"
                abort_path.write_text(json.dumps(abort_payload, indent=2), encoding="utf-8")
                if drive_dir is not None and drive_dir.parent.exists():
                    drive_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(abort_path, drive_dir / abort_path.name)
                control.should_training_stop = True
                raise RuntimeError(f"[WATCHDOG ABORT] {abort_reason}")

            should_log = (
                step == 1
                or (step > 0 and step % log_every == 0)
                or step >= max_steps
            )
            if not should_log or step in self.logged_steps:
                return
            scores = reward_wrapper.pop_recent_scores()
            if not scores:
                return
            rec = reward_wrapper.build_log_record(
                step=step,
                scores=scores,
                kl=self.latest_kl,
                grad_norm=self.latest_grad_norm,
                learning_rate=self.latest_lr,
                loss=self.latest_loss,
                peak_vram_gb=_peak_vram_gb(),
                include_raw_samples=(step in RAW_SAMPLE_MILESTONE_STEPS or step >= max_steps),
            )
            metric_logger.append(rec)
            self.logged_steps.add(step)
            kl_s = f"{rec['kl']:.4f}" if rec["kl"] is not None else "n/a"
            vram_s = f"{rec['peak_vram_gb']:.1f}GB" if rec["peak_vram_gb"] is not None else "n/a"
            tok_s = f"{rec['mean_completion_tokens']:.1f}" if rec["mean_completion_tokens"] is not None else "n/a"
            eos_s = f"{rec['eos_stop_rate']:.2f}" if rec["eos_stop_rate"] is not None else "n/a"
            print(
                f"[GRPO step {step:3d}/{max_steps}] "
                f"rew={rec['mean_reward']:+.3f}+/-{rec['std_reward']:.3f} (max={rec['max_reward']:+.3f}) | "
                f"syn={rec['syntax_rate']:.2f} | dim={rec['dim_ok_rate']:.2f} | "
                f"div={rec['div_rate']:.2f} pow={rec['pow_rate']:.2f} | "
                f"uniq={rec['unique_equation_ratio']:.2f} | tok={tok_s} eos={eos_s} | "
                f"p@1={rec['pass_at_1']:.3f} p@16={rec['pass_at_16']:.3f} | "
                f"kl={kl_s} | vram={vram_s}",
                flush=True,
            )

        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            step = int(state.global_step)
            ckpt_name = f"checkpoint-{step}"
            src = local_ckpt_dir / ckpt_name
            if drive_dir is not None and drive_dir.parent.exists() and src.is_dir():
                dst = drive_dir / "checkpoints" / ckpt_name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                print(f"[CKPT] Synced {ckpt_name} -> {dst}", flush=True)

    grpo_config = _build_grpo_config(
        output_dir=local_ckpt_dir,
        max_steps=max_steps,
        group_size=group_size,
        kl_beta=eff_kl_beta,
        temperature=temperature,
        lr=lr,
        save_steps=save_steps,
        max_prompt_length=effective_max_prompt_length,
        max_completion_length=max_completion_length,
        seed=seed,
        scale_rewards=eff_scale_rewards,
        loss_type=eff_loss_type,
        lr_scheduler=eff_lr_scheduler,
        min_lr_ratio=min_lr_ratio,
    )

    trainer_sig = inspect.signature(GRPOTrainer.__init__).parameters
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": [reward_wrapper],
        "args": grpo_config,
        "train_dataset": train_dataset,
        "callbacks": [GRPOAuditCallback()],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer
    if peft_config is not None and "peft_config" in trainer_sig:
        trainer_kwargs["peft_config"] = peft_config

    trainer = GRPOTrainer(**trainer_kwargs)
    if init_grpo_adapter_clean:
        if getattr(trainer, "ref_model", None) is not None:
            raise RuntimeError(
                "GRPOTrainer allocated a standalone ref_model on --init-adapter instead of "
                "using disable_adapter() against the frozen Option B merged base!"
            )
        verify_peft_kl_reference_anchor(trainer.model)
        print(
            "[GRPO] Verified trainer.ref_model is None (KL anchored strictly to frozen Option B base).",
            flush=True,
        )
    _install_eval_cache_generate_guard(trainer.model)
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Save final GRPO LoRA adapter locally & to Google Drive.
    final_adapter_dir = output_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))
    local_weights = _assert_non_empty_adapter(final_adapter_dir)

    # Post-training pass@k evaluation across all configured eval temperatures.
    eval_records, eval_summary, eval_by_temp = _run_post_training_eval(
        model=trainer.model,
        tokenizer=tokenizer,
        target_name=target,
        model_id=model_id,
        symbol_swap=symbol_swap,
        parsimony_weight=parsimony_weight,
        seed=seed + 9999,
        num_samples=eff_eval_k,
        max_new_tokens=max_completion_length,
        eval_temps=eff_eval_temps,
        reward_version=reward_version,
    )
    eval_jsonl = output_dir / "post_train_eval.jsonl"
    eval_jsonl.write_text(
        "\n".join(json.dumps(r) for r in eval_records) + "\n", encoding="utf-8"
    )
    eval_summary_path = output_dir / "post_train_eval.json"
    eval_summary_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_grpo_version": TRAIN_GRPO_VERSION,
        "model_id": model_id,
        "adapter_init": init_adapter_clean,
        "init_adapter": init_grpo_adapter_clean,
        "step_offset": int(step_offset),
        "prompt_shuffle_seed_offset": eff_shuffle_offset,
        "backend": resolved_backend,
        "target": target,
        "reward_version": reward_version,
        "scale_rewards": eff_scale_rewards,
        "loss_type": eff_loss_type,
        "lr_scheduler": eff_lr_scheduler,
        "min_lr_ratio": float(min_lr_ratio),
        "shuffle_prompt_rows": bool(shuffle_prompt_rows),
        "max_steps": max_steps,
        "group_size": group_size,
        "kl_beta": eff_kl_beta,
        "temperature": temperature,
        "lr": lr,
        "seed": seed,
        "symbol_swap": symbol_swap,
        "random_reward": random_reward,
        "parsimony_weight": parsimony_weight,
        "eval_k": eff_eval_k,
        "eval_temps": eff_eval_temps,
        "peak_vram_gb": _peak_vram_gb(),
        "final_adapter_weights": local_weights.name,
        "final_adapter_bytes": local_weights.stat().st_size,
        "post_train_eval": eval_summary,
        "post_train_eval_by_temp": eval_by_temp,
    }
    eval_summary_path.write_text(json.dumps(eval_summary_payload, indent=2), encoding="utf-8")

    # Mirror final adapter + eval artifacts to Google Drive.
    if drive_dir is not None and drive_dir.parent.exists():
        drive_dir.mkdir(parents=True, exist_ok=True)
        drive_final_adapter = drive_dir / "final_adapter"
        if drive_final_adapter.exists():
            shutil.rmtree(drive_final_adapter)
        shutil.copytree(final_adapter_dir, drive_final_adapter)
        _assert_non_empty_adapter(drive_final_adapter)
        shutil.copy2(eval_jsonl, drive_dir / eval_jsonl.name)
        shutil.copy2(eval_summary_path, drive_dir / eval_summary_path.name)
        if (output_dir / "grpo_metrics.jsonl").is_file():
            shutil.copy2(output_dir / "grpo_metrics.jsonl", drive_dir / "grpo_metrics.jsonl")
        print(f"[SAVED] Final GRPO adapter + post-train eval synced to {drive_dir}")

    for temp_key, t_sum in eval_by_temp.items():
        p32_str = (
            f" | pass@32={t_sum['pass_at_32']:.3f}" if t_sum.get("pass_at_32") is not None else ""
        )
        print(
            f"\n[POST-GRPO EVAL T={temp_key} k={t_sum['num_samples']}] {target} "
            f"(v={reward_version}, swap={symbol_swap}, rand={random_reward}, "
            f"parsimony={parsimony_weight}) | "
            f"pass@1={t_sum['pass_at_1']:.3f} | pass@16={t_sum['pass_at_16']:.3f}{p32_str} | "
            f"syntax={t_sum['syntax_rate']:.2f} | dim_ok={t_sum['dim_ok_rate']:.2f} | "
            f"div={t_sum['div_rate']:.2f} pow={t_sum['pow_rate']:.2f} | "
            f"rew={t_sum['mean_reward']:+.3f}+/-{t_sum['std_reward']:.3f}"
        )
    return eval_summary_payload


def resolve_stage4b_defaults(
    reward_version: str = "v1",
    scale_rewards: bool | None = None,
    loss_type: str | None = None,
    lr_scheduler: str | None = None,
    kl_beta: float | None = None,
    eval_k: int | None = None,
    eval_temps: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Resolve opt-in Stage 4b defaults while keeping v1 100% bit-identical to Stage 4a."""
    if reward_version not in VALID_REWARD_VERSIONS:
        raise ValueError(f"Unsupported reward_version {reward_version!r}")
    is_v2 = reward_version == "v2"
    return {
        "scale_rewards": (False if is_v2 else True) if scale_rewards is None else bool(scale_rewards),
        "loss_type": ("dr_grpo" if is_v2 else "grpo") if loss_type is None else str(loss_type),
        "lr_scheduler": (
            ("cosine_with_min_lr" if is_v2 else "cosine")
            if lr_scheduler is None
            else str(lr_scheduler)
        ),
        "kl_beta": (0.02 if is_v2 else 0.03) if kl_beta is None else float(kl_beta),
        "eval_k": (32 if is_v2 else 16) if eval_k is None else int(eval_k),
        "eval_temps": (
            ([0.8, 0.95] if is_v2 else [0.8])
            if not eval_temps
            else [float(t) for t in eval_temps]
        ),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 3/4 GRPO RLVR Trainer wired to deterministic SymPy physics oracles."
    )
    parser.add_argument("--target", choices=sorted(ORACLES.keys()), default="mercury")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--init-adapter-path",
        default=DEFAULT_COLDSTART_ADAPTER,
        help="Cold-start LoRA merged into frozen KL reference (pass empty string for raw base).",
    )
    parser.add_argument(
        "--init-adapter",
        default=None,
        help=(
            "Optional existing GRPO LoRA adapter loaded as trainable weights on top of the "
            "frozen Option B merged reference base (for clean continuation runs)."
        ),
    )
    parser.add_argument(
        "--step-offset",
        type=int,
        default=0,
        help="Cumulative step offset logged alongside local step for continuation runs (e.g. 200).",
    )
    parser.add_argument(
        "--prompt-shuffle-seed-offset",
        type=int,
        default=0,
        help="Seed offset for --shuffle-prompt-rows so continuation runs avoid replaying Step 0 rows.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "peft_bf16", "unsloth"),
        default="peft_bf16",
        help="peft_bf16 (clean A100 BF16 + fresh LoRA), unsloth (4-bit QLoRA), or auto.",
    )
    parser.add_argument(
        "--reward-version",
        choices=VALID_REWARD_VERSIONS,
        default="v1",
        help="v1 (exact Phase 1-4a verifier) or v2 (Stage 4b softened cliff + Fourier L1 + log-mag + raw AST).",
    )
    scale_group = parser.add_mutually_exclusive_group()
    scale_group.add_argument(
        "--scale-rewards",
        dest="scale_rewards",
        action="store_true",
        default=None,
        help="Divide GRPO group advantages by group std (default under v1).",
    )
    scale_group.add_argument(
        "--no-scale-rewards",
        dest="scale_rewards",
        action="store_false",
        default=None,
        help="Disable group std reward scaling (Dr. GRPO unscaled advantages; default under v2).",
    )
    parser.add_argument(
        "--loss-type",
        choices=VALID_LOSS_TYPES,
        default=None,
        help="TRL GRPO loss formulation: grpo (default v1), bnpo, or dr_grpo (default v2).",
    )
    parser.add_argument(
        "--lr-scheduler",
        choices=VALID_LR_SCHEDULERS,
        default=None,
        help="LR schedule: cosine (default v1), cosine_with_min_lr (default v2), or constant.",
    )
    parser.add_argument(
        "--min-lr-ratio",
        type=float,
        default=0.3,
        help="Minimum LR fraction for cosine_with_min_lr (default: 0.3).",
    )
    parser.add_argument(
        "--shuffle-prompt-rows",
        action="store_true",
        help="Deterministically permute visible prompt calibration table rows per step.",
    )
    parser.add_argument("--symbol-swap", action="store_true")
    parser.add_argument("--random-reward", action="store_true")
    parser.add_argument("--parsimony-weight", type=float, default=DEFAULT_PARSIMONY_WEIGHT)
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=None,
        help="KL penalty beta (defaults to 0.03 for v1, 0.02 for v2).",
    )
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=128)
    parser.add_argument(
        "--eval-k",
        type=int,
        default=None,
        help="Post-training evaluation sample count per temperature (defaults to 16 for v1, 32 for v2).",
    )
    parser.add_argument(
        "--eval-temps",
        type=float,
        nargs="+",
        default=None,
        help="Post-training evaluation temperatures (defaults to [0.8] for v1, [0.8, 0.95] for v2).",
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--output-dir", default="results/phase3_mercury_pilot")
    parser.add_argument("--drive-dir", default=DEFAULT_DRIVE_PHASE3_DIR)
    parser.add_argument("--allow-non-base", action="store_true")
    args = parser.parse_args(argv)
    resolved = resolve_stage4b_defaults(
        reward_version=args.reward_version,
        scale_rewards=args.scale_rewards,
        loss_type=args.loss_type,
        lr_scheduler=args.lr_scheduler,
        kl_beta=args.kl_beta,
        eval_k=args.eval_k,
        eval_temps=args.eval_temps,
    )
    args.scale_rewards = resolved["scale_rewards"]
    args.loss_type = resolved["loss_type"]
    args.lr_scheduler = resolved["lr_scheduler"]
    args.kl_beta = resolved["kl_beta"]
    args.eval_k = resolved["eval_k"]
    args.eval_temps = resolved["eval_temps"]
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_grpo_training(
        target=args.target,
        model_id=args.model_id,
        init_adapter_path=args.init_adapter_path,
        init_adapter=args.init_adapter,
        backend=args.backend,
        symbol_swap=args.symbol_swap,
        random_reward=args.random_reward,
        parsimony_weight=args.parsimony_weight,
        reward_version=args.reward_version,
        scale_rewards=args.scale_rewards,
        loss_type=args.loss_type,
        lr_scheduler=args.lr_scheduler,
        min_lr_ratio=args.min_lr_ratio,
        shuffle_prompt_rows=args.shuffle_prompt_rows,
        step_offset=args.step_offset,
        prompt_shuffle_seed_offset=args.prompt_shuffle_seed_offset,
        kl_beta=args.kl_beta,
        group_size=args.group_size,
        max_steps=args.max_steps,
        log_every=args.log_every,
        save_steps=args.save_steps,
        seed=args.seed,
        temperature=args.temperature,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        eval_k=args.eval_k,
        eval_temps=args.eval_temps,
        resume_from_checkpoint=args.resume_from_checkpoint,
        output_dir=Path(args.output_dir),
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        allow_non_base=args.allow_non_base,
    )


if __name__ == "__main__":
    main()
