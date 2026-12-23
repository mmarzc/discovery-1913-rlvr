"""Core deterministic physics oracle engine for discovery-1913-rlvr.

Implements:
- Structured output extraction (`CURRENT_ASSUMPTION:` and `EQUATION:`)
- Strict Python AST allowlist + restricted `sympy.sympify` parsing gate
- Exact rational `[M, L, T]` SI dimensional exponent propagation (decoupled from lambdify)
- Scale-invariant held-out extrapolation scoring (`1 / (1 + scale * rmsre)`)
- Occam's razor AST parsimony penalty
- Exact deterministic Zhang-Shasha AST tree edit distance from the 1913 classical prior
- Mandatory experimental controls: `symbol_swap`, `random_reward`, `parsimony_weight`
- Automated post-1913 leakage scanner
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import math
import random
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import sympy

# Exact rational [Mass, Length, Time] dimensional exponents.
Dim = tuple[Fraction, Fraction, Fraction]
DIMLESS: Dim = (Fraction(0), Fraction(0), Fraction(0))
_DIM_ANY = object()  # Additive identity (exact 0) matches any physical dimension.

# Guardrail 1: Banned post-1913 names and concepts (case-insensitive check).
BANNED_POST_1913_TERMS: tuple[str, ...] = (
    "einstein",
    "general relativity",
    "special relativity",
    "spacetime",
    "space-time",
    "schwarzschild",
    "hubble",
    "de broglie",
    "schrödinger",
    "schrodinger",
    "heisenberg",
    "dirac",
    "quantum mechanics",
    "wave-particle duality",
    "expanding universe",
    "matter waves",
    "matter wave",
    "big bang",
    "redshift",
    "uncertainty principle",
    "wavefunction",
    "wave function",
    "photon",
)

ALLOWED_FUNCTIONS: dict[str, Any] = {
    "sqrt": sympy.sqrt,
    "Abs": sympy.Abs,
    "abs": sympy.Abs,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "exp": sympy.exp,
    "log": sympy.log,
}

_TRANSCENDENTAL_FUNCS = (sympy.sin, sympy.cos, sympy.tan, sympy.exp, sympy.log)

_ASSUMPTION_RE = re.compile(r"(?mi)(?:^|\s)CURRENT_ASSUMPTION\s*:\s*([^\r\n]*)")
_EQUATION_RE = re.compile(r"(?mi)(?:^|\s)EQUATION\s*:\s*([^\r\n]*)")
_EQUATION_V3_RE = re.compile(r"(?mi)(?:^|\s|[.;])EQUATION\s*:\s*([^\r\n]*)")
_PREDICTION_CHECK_RE = re.compile(r"(?mi)(?:^|\s|[.;])PREDICTION_CHECK\s*:\s*([^\r\n]*)")
_INLINE_EQ_TAIL_RE = re.compile(r"(?i)\s*\bEQUATION\s*:.*$")
_STANDALONE_END_SPLIT_RE = re.compile(r"(?i)(?:\r?\n)\s*END(?:\b|$)")
_TRAILING_END_RE = re.compile(r"\s+END(?:\b.*)?$")
_UNICODE_MINUS_TRANS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})

MAX_EQUATION_CHARS = 600
MAX_AST_NODES_RAW = 250
MAX_LITERAL_EXPONENT = 50.0
REL_ERR_CLIP = 1e9
NON_CONSTANT_REWARD_FLOOR = 0.02
CONSTANT_REWARD_FLOOR = 0.0
SYNTAX_FAIL_REWARD = -1.0
SYNTAX_FAIL_REWARD_V2 = -0.25
VALID_REWARD_VERSIONS: tuple[str, ...] = ("v1", "v2", "v3")
V2_LOG_MAG_WEIGHT = 0.40
V2_LOG_MAG_DECAY = 0.50
V2_RMSRE_WEIGHT = 0.60
V3_SHAPE_WEIGHT = 0.25
V3_SHAPE_MAG_WEIGHT = 0.15
V3_RMSRE_WEIGHT = 0.60
V3_SHAPE_DECAY = 3.0
V3_SOFT_MAG_DECAY = 0.20
V3_SOFT_MAG_FLOOR = 0.20
V3_FRAC_DIM_PENALTY = 2.0
DIM_BONUS = 0.20
NON_CONSTANT_BONUS = 0.05
DEFAULT_ERROR_SCALE = 5.0
DEFAULT_BASELINE_NODES = 10
DEFAULT_PARSIMONY_WEIGHT = 0.02
SOLVED_RMSRE_THRESHOLD = 1e-3
SOLVED_RMSRE_THRESHOLD_V3 = 1e-4


def dim(m: int | Fraction = 0, l: int | Fraction = 0, t: int | Fraction = 0) -> Dim:
    """Construct an exact rational [M, L, T] dimensional vector."""
    return (Fraction(m), Fraction(l), Fraction(t))


def append_unit_covariant_rows(
    extrap_data: Mapping[str, np.ndarray],
    extrap_target: np.ndarray,
    symbol_dims: Mapping[str, Dim],
    target_dim: Dim,
    unit_scales: Sequence[tuple[float, float, float]] = (
        (1.0, 1.0, 0.1),
        (2.0, 10.0, 5.0),
        (5.0, 0.1, 0.2),
    ),
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Append coherently unit-rescaled copies of held-out rows to enforce dimensional covariance.

    Every physically valid symbolic law is invariant under rescaling the base units
    `(alpha_M, alpha_L, alpha_T)`, whereas hardcoded numeric constants (e.g. `70.0 * d`
    or `1.399e-26 * M / (a * (1 - e**2))`) violate covariance and fail extrapolation.
    """
    n = len(extrap_target)
    if n == 0:
        raise ValueError("extrap_target must be non-empty")

    def _factor(d: Dim, alpha_m: float, alpha_l: float, alpha_t: float) -> float:
        return (
            (alpha_m ** float(d[0]))
            * (alpha_l ** float(d[1]))
            * (alpha_t ** float(d[2]))
        )

    out_data: dict[str, list[np.ndarray]] = {
        k: [np.asarray(v, dtype=np.float64)] for k, v in extrap_data.items()
    }
    out_target: list[np.ndarray] = [np.asarray(extrap_target, dtype=np.float64)]

    for idx, (am, al, at) in enumerate(unit_scales):
        row_idx = idx % n
        for k, d in symbol_dims.items():
            base_val = float(extrap_data[k][row_idx])
            out_data[k].append(np.array([base_val * _factor(d, am, al, at)], dtype=np.float64))
        base_y = float(extrap_target[row_idx])
        out_target.append(np.array([base_y * _factor(target_dim, am, al, at)], dtype=np.float64))

    merged_data = {k: np.concatenate(parts) for k, parts in out_data.items()}
    merged_target = np.concatenate(out_target)
    return merged_data, merged_target


def find_banned_terms(text: str) -> list[str]:
    """Return any banned post-1913 terms found in `text` (case-insensitive)."""
    lowered = text.lower()
    found: list[str] = []
    for term in BANNED_POST_1913_TERMS:
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered):
            found.append(term)
    return found


def extract_structured_fields(text: str) -> tuple[str | None, str | None]:
    """Extract `CURRENT_ASSUMPTION:` and `EQUATION:` strictly before any `END` stop marker."""
    if not isinstance(text, str):
        return None, None
    # Slice strictly before the first standalone `\nEND` block so trailing post-END
    # generations or repeated templates can never overwrite the valid answer.
    bounded = _STANDALONE_END_SPLIT_RE.split(text, maxsplit=1)[0]
    assumption_matches = _ASSUMPTION_RE.findall(bounded)
    equation_matches = _EQUATION_RE.findall(bounded)
    assumption: str | None = None
    if assumption_matches:
        cleaned_a = _INLINE_EQ_TAIL_RE.sub("", assumption_matches[-1]).strip()
        cleaned_a = _TRAILING_END_RE.sub("", cleaned_a).strip()
        assumption = cleaned_a if cleaned_a else None
    equation: str | None = None
    if equation_matches:
        cleaned_e = _TRAILING_END_RE.sub("", equation_matches[-1]).strip()
        equation = cleaned_e if cleaned_e else None
    return assumption, equation


def extract_structured_fields_strict(
    text: str,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Strict Reward v3 parser rejecting multi-EQUATION spam and trailing garbage before END.

    Returns `(assumption, equation, prediction_check, structural_error)`.
    """
    if not isinstance(text, str):
        return None, None, None, "non_string_input"
    bounded = _STANDALONE_END_SPLIT_RE.split(text, maxsplit=1)[0]
    assumption_matches = _ASSUMPTION_RE.findall(bounded)
    eq_iter = list(_EQUATION_V3_RE.finditer(bounded))
    pred_matches = _PREDICTION_CHECK_RE.findall(bounded)

    assumption: str | None = None
    if assumption_matches:
        cleaned_a = _INLINE_EQ_TAIL_RE.sub("", assumption_matches[0]).strip()
        cleaned_a = _TRAILING_END_RE.sub("", cleaned_a).strip()
        assumption = cleaned_a if cleaned_a else None

    pred_check: str | None = None
    if pred_matches:
        cleaned_p = _TRAILING_END_RE.sub("", pred_matches[0]).strip()
        pred_check = cleaned_p if cleaned_p else None

    if len(assumption_matches) > 1:
        return assumption, None, pred_check, "multiple_assumption_lines"
    if len(eq_iter) == 0:
        return assumption, None, pred_check, "missing_equation_line"
    if len(eq_iter) > 1:
        return assumption, None, pred_check, "multiple_equation_lines"
    if len(pred_matches) > 1:
        return assumption, None, pred_check, "multiple_prediction_check_lines"

    eq_match = eq_iter[0]
    cleaned_e = _TRAILING_END_RE.sub("", eq_match.group(1)).strip()
    equation = cleaned_e if cleaned_e else None
    if equation is None:
        return assumption, None, pred_check, "empty_equation_line"

    # Reject extra non-empty trailing lines after EQUATION: (except optional PREDICTION_CHECK:).
    after_eq = bounded[eq_match.end() :]
    for raw_line in after_eq.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.upper() == "END":
            continue
        if re.match(r"(?i)^PREDICTION_CHECK\s*:", stripped):
            continue
        return assumption, None, pred_check, "trailing_lines_after_equation"

    return assumption, equation, pred_check, None


def _strip_optional_lhs(
    equation_str: str, accepted_lhs_names: set[str]
) -> tuple[str | None, str | None]:
    """Strip optional `<target_lhs> =` prefix if LHS matches an active target symbol."""
    cleaned = equation_str.strip()
    if (
        len(cleaned) >= 2
        and cleaned.startswith("`")
        and cleaned.endswith("`")
        and "`" not in cleaned[1:-1]
    ):
        cleaned = cleaned[1:-1].strip()
    if not cleaned:
        return None, "empty_equation"

    for bad_op in ("==", "!=", "<=", ">=", ":="):
        if bad_op in cleaned:
            return None, f"disallowed_operator:{bad_op}"

    if "=" in cleaned:
        parts = cleaned.split("=")
        if len(parts) != 2:
            return None, "multiple_equals"
        lhs, rhs = parts[0].strip(), parts[1].strip()
        if lhs not in accepted_lhs_names:
            return None, f"unexpected_lhs:{lhs}"
        cleaned = rhs

    if not cleaned:
        return None, "empty_rhs"
    return cleaned, None


def _safe_const_eval(node: ast.AST) -> float | None:
    """Safely evaluate a purely constant arithmetic subtree, returning None if non-constant.

    Raises OverflowError / ValueError if constant evaluation exceeds safe bounds.
    """
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if not math.isfinite(val) or abs(val) > 1e100:
            raise OverflowError("constant_out_of_bounds")
        return val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _safe_const_eval(node.operand)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.BinOp):
        left = _safe_const_eval(node.left)
        right = _safe_const_eval(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            if right == 0.0:
                raise ValueError("const_div_by_zero")
            res = left / right
        elif isinstance(node.op, ast.Pow):
            if abs(right) > MAX_LITERAL_EXPONENT:
                raise OverflowError("const_exponent_too_large")
            if left == 0.0 and right < 0.0:
                raise ValueError("const_zero_neg_pow")
            if left < 0.0 and not right.is_integer():
                raise ValueError("const_complex_pow")
            if abs(left) > 1.0 and abs(right) * math.log10(abs(left)) > 100.0:
                raise OverflowError("const_pow_overflow")
            res = left ** right
        else:
            return None
        if not math.isfinite(res) or abs(res) > 1e100:
            raise OverflowError("const_result_out_of_bounds")
        return float(res)
    return None


def _validate_python_ast(
    tree: ast.AST, allowed_value_names: set[str]
) -> str | None:
    """Strictly validate a Python expression AST before passing to sympy.sympify."""
    node_count = 0

    def _visit(node: ast.AST, in_exponent: bool) -> str | None:
        nonlocal node_count
        node_count += 1
        if node_count > MAX_AST_NODES_RAW:
            return "ast_too_large"

        if isinstance(node, ast.Expression):
            return _visit(node.body, in_exponent)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                return "disallowed_constant_type"
            val = float(node.value)
            if not math.isfinite(val) or abs(val) > 1e300:
                return "non_finite_or_overflow_constant"
            return None

        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                return f"disallowed_private_name:{node.id}"
            if node.id not in allowed_value_names:
                return f"unknown_or_disallowed_symbol:{node.id}"
            return None

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return f"disallowed_unary_op:{type(node.op).__name__}"
            return _visit(node.operand, in_exponent)

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return f"disallowed_binary_op:{type(node.op).__name__}"
            if isinstance(node.op, ast.Pow):
                if in_exponent:
                    return "nested_power_tower_disallowed"
                try:
                    exp_const = _safe_const_eval(node.right)
                except (OverflowError, ValueError) as exc:
                    return f"unsafe_exponent:{exc}"
                if exp_const is not None and abs(exp_const) > MAX_LITERAL_EXPONENT:
                    return "exponent_too_large"
                try:
                    base_const = _safe_const_eval(node.left)
                except (OverflowError, ValueError):
                    base_const = None
                if (
                    base_const is not None
                    and exp_const is not None
                    and abs(base_const) > 1.0
                    and abs(exp_const) * math.log10(abs(base_const)) > 100.0
                ):
                    return "constant_power_overflow"
                err = _visit(node.left, in_exponent=False)
                if err:
                    return err
                return _visit(node.right, in_exponent=True)
            err = _visit(node.left, in_exponent)
            if err:
                return err
            return _visit(node.right, in_exponent)

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return "disallowed_call_target"
            if node.func.id not in ALLOWED_FUNCTIONS:
                return f"disallowed_function:{node.func.id}"
            if node.keywords or len(node.args) != 1:
                return "disallowed_call_arity"
            return _visit(node.args[0], in_exponent)

        return f"disallowed_ast_node:{type(node).__name__}"

    return _visit(tree, False)


def count_raw_python_ast_nodes(tree: ast.AST) -> int:
    """Count raw expression AST nodes BEFORE SymPy algebraic cancellation."""
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant))
    )


def inspect_raw_python_ast(tree: ast.AST) -> dict[str, Any]:
    """Extract raw pre-cancellation AST complexity and operator presence flags."""
    has_div = False
    has_pow = False
    raw_nodes = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Constant)):
            raw_nodes += 1
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Div):
                has_div = True
            elif isinstance(node.op, ast.Pow):
                has_pow = True
    return {
        "raw_ast_nodes": raw_nodes,
        "has_div_op": has_div,
        "has_pow_op": has_pow,
    }


def _parse_equation_with_raw_ast(
    equation_str: str,
    active_symbols: Sequence[str],
    accepted_lhs_names: set[str],
    positive_symbols: bool = False,
) -> tuple[sympy.Expr | None, str | None, dict[str, Any] | None, str | None]:
    """Safely parse `equation_str` into SymPy Expr while retaining raw pre-SymPy AST telemetry."""
    if not equation_str or not equation_str.strip():
        return None, None, None, "empty_equation"
    if len(equation_str) > MAX_EQUATION_CHARS:
        return None, None, None, "equation_too_long"

    rhs_str, lhs_err = _strip_optional_lhs(equation_str, accepted_lhs_names)
    if lhs_err or rhs_str is None:
        return None, None, None, lhs_err or "empty_rhs"

    # Normalize 1913 Unicode minus/dashes (−, –, — -> -) and math exponentiation (^ -> **)
    # BEFORE Python AST allowlist & power-tower DoS validation. Bitwise ops remain blocked.
    normalized_rhs = rhs_str.translate(_UNICODE_MINUS_TRANS).replace("^", "**")

    try:
        py_ast = ast.parse(normalized_rhs, mode="eval")
    except SyntaxError:
        return None, rhs_str, None, "python_syntax_error"

    allowed_value_names = set(active_symbols) | {"pi"}
    ast_err = _validate_python_ast(py_ast, allowed_value_names)
    if ast_err:
        return None, rhs_str, None, ast_err

    raw_ast_info = inspect_raw_python_ast(py_ast)

    if positive_symbols:
        sym_objs = {name: sympy.Symbol(name, real=True, positive=True) for name in active_symbols}
    else:
        sym_objs = {name: sympy.Symbol(name, real=True) for name in active_symbols}
    safe_locals: dict[str, Any] = {
        "__builtins__": {},
        "pi": sympy.pi,
        **sym_objs,
        **ALLOWED_FUNCTIONS,
    }

    try:
        expr = sympy.sympify(
            normalized_rhs,
            locals=safe_locals,
            evaluate=True,
            convert_xor=False,
        )
    except Exception as exc:
        return None, rhs_str, raw_ast_info, f"sympify_error:{type(exc).__name__}"

    if not isinstance(expr, sympy.Expr):
        return None, rhs_str, raw_ast_info, "not_a_sympy_expr"

    if expr.has(sympy.oo, -sympy.oo, sympy.zoo, sympy.nan, sympy.I):
        return None, rhs_str, raw_ast_info, "non_real_or_non_finite_sympy"

    allowed_sym_set = set(sym_objs.values())
    if not expr.free_symbols.issubset(allowed_sym_set):
        return None, rhs_str, raw_ast_info, "unexpected_free_symbols"

    return expr, rhs_str, raw_ast_info, None


def safe_parse_equation(
    equation_str: str,
    active_symbols: Sequence[str],
    accepted_lhs_names: set[str],
    positive_symbols: bool = False,
) -> tuple[sympy.Expr | None, str | None, str | None]:
    """Safely parse `equation_str` into a SymPy Expr.

    Returns `(expr, rhs_str, error)`. On any failure, `expr` is `None`.
    """
    expr, rhs_str, _, err = _parse_equation_with_raw_ast(
        equation_str,
        active_symbols,
        accepted_lhs_names,
        positive_symbols=positive_symbols,
    )
    return expr, rhs_str, err


def _exact_rational_exponent(exp_expr: sympy.Expr) -> Fraction | None:
    """Convert a constant SymPy exponent to an exact Fraction, or None if invalid."""
    if exp_expr.free_symbols:
        return None
    if exp_expr.is_Rational:
        return Fraction(int(exp_expr.p), int(exp_expr.q))
    try:
        val = complex(exp_expr.evalf())
    except Exception:
        return None
    if abs(val.imag) > 1e-12 or not math.isfinite(val.real):
        return None
    frac = Fraction(val.real).limit_denominator(1000)
    if abs(val.real - float(frac)) > 1e-9:
        return None
    return frac


def infer_dimension(
    expr: sympy.Expr, symbol_dims: Mapping[str, Dim]
) -> Dim | object | None:
    """Propagate exact rational [M, L, T] exponents through a SymPy expression.

    Returns:
        - A `Dim` tuple `(M, L, T)` if dimensionally consistent.
        - `_DIM_ANY` if the expression is identically zero.
        - `None` if a dimensional inconsistency is detected.
    """
    if expr is sympy.S.Zero or (expr.is_Number and expr == 0):
        return _DIM_ANY

    if expr.is_Number or expr is sympy.pi:
        return DIMLESS

    if isinstance(expr, sympy.Symbol):
        return symbol_dims.get(expr.name)

    if isinstance(expr, sympy.Add):
        resolved: Dim | None = None
        for arg in expr.args:
            arg_dim = infer_dimension(arg, symbol_dims)
            if arg_dim is None:
                return None
            if arg_dim is _DIM_ANY:
                continue
            if resolved is None:
                resolved = arg_dim  # type: ignore[assignment]
            elif resolved != arg_dim:
                return None
        return _DIM_ANY if resolved is None else resolved

    if isinstance(expr, sympy.Mul):
        acc = [Fraction(0), Fraction(0), Fraction(0)]
        for arg in expr.args:
            arg_dim = infer_dimension(arg, symbol_dims)
            if arg_dim is None:
                return None
            if arg_dim is _DIM_ANY:
                return _DIM_ANY
            d = arg_dim  # type: ignore[assignment]
            acc[0] += d[0]
            acc[1] += d[1]
            acc[2] += d[2]
        return (acc[0], acc[1], acc[2])

    if isinstance(expr, sympy.Pow):
        base, exp = expr.args
        exp_dim = infer_dimension(exp, symbol_dims)
        if exp_dim is None or (exp_dim is not _DIM_ANY and exp_dim != DIMLESS):
            return None

        base_dim = infer_dimension(base, symbol_dims)
        if base_dim is None:
            return None
        if base_dim is _DIM_ANY:
            # 0 ** positive = 0; 0 ** 0 = 1 (handled by SymPy eval); negative caught earlier.
            return _DIM_ANY
        if base_dim == DIMLESS:
            return DIMLESS

        exp_frac = _exact_rational_exponent(exp)
        if exp_frac is None:
            return None
        d = base_dim  # type: ignore[assignment]
        return (d[0] * exp_frac, d[1] * exp_frac, d[2] * exp_frac)

    if isinstance(expr, sympy.Abs):
        return infer_dimension(expr.args[0], symbol_dims)

    if isinstance(expr, _TRANSCENDENTAL_FUNCS):
        arg_dim = infer_dimension(expr.args[0], symbol_dims)
        if arg_dim is _DIM_ANY or arg_dim == DIMLESS:
            return DIMLESS
        return None

    return None


def dimension_l1_distance(
    inferred: Dim | object | None, target_dim: Dim
) -> float | None:
    """Return exact L1 [M, L, T] distance, or None for dimensionally illegal operations."""
    if inferred is None:
        return None
    if inferred is _DIM_ANY:
        return 0.0
    d: Dim = inferred  # type: ignore[assignment]
    return float(
        abs(d[0] - target_dim[0])
        + abs(d[1] - target_dim[1])
        + abs(d[2] - target_dim[2])
    )


def dimension_l1_distance_v3(
    inferred: Dim | object | None, target_dim: Dim
) -> float | None:
    """Reward v3 dimensional L1 distance with fractional-exponent penalty for integer targets."""
    base_l1 = dimension_l1_distance(inferred, target_dim)
    if base_l1 is None or inferred is _DIM_ANY:
        return base_l1
    if all(x.denominator == 1 for x in target_dim):
        d: Dim = inferred  # type: ignore[assignment]
        frac_axes = sum(1 for x in d if x.denominator != 1)
        if frac_axes > 0:
            return float(base_l1 + V3_FRAC_DIM_PENALTY * frac_axes)
    return base_l1


def parse_scaling_ratio(raw_check: str | None) -> float | None:
    """Deterministically parse a `PREDICTION_CHECK:` scaling factor (e.g. `3`, `1/2`, `0.25`, `1`).

    Strips echoed conditional premises ('if d is multiplied by 3, v stays 1' -> 1.0) and
    explicitly resolves inverse phrasings ('divided by 2', 'decreases by a factor of 3',
    'reduced by a factor of 4', '3 times smaller', 'one-third') BEFORE multiplicative numbers.
    """
    if not raw_check or not raw_check.strip():
        return None
    s = raw_check.strip().lower().translate(_UNICODE_MINUS_TRANS)
    # Strip echoed conditional premise ("if <var> is multiplied by <k>, ...") before parsing answer.
    s = re.sub(r"^if\b[^,;:]+[,;:]\s*", "", s)
    word_map = {
        "unchanged": 1.0,
        "same": 1.0,
        "constant": 1.0,
        "no change": 1.0,
        "halved": 0.5,
        "halves": 0.5,
        "half": 0.5,
        "one-half": 0.5,
        "one half": 0.5,
        "one-third": 1.0 / 3.0,
        "one third": 1.0 / 3.0,
        "one-fourth": 0.25,
        "one fourth": 0.25,
        "one-quarter": 0.25,
        "one quarter": 0.25,
        "quarter": 0.25,
        "doubled": 2.0,
        "doubles": 2.0,
        "double": 2.0,
        "tripled": 3.0,
        "triples": 3.0,
        "triple": 3.0,
        "quadrupled": 4.0,
        "quadruples": 4.0,
        "quadruple": 4.0,
    }
    if s in word_map:
        return word_map[s]
    # Check explicit inverse scaling phrasings BEFORE generic multiplicative numbers so
    # "divided by 2" or "decreases by a factor of 3" never shadows into 2.0 / 3.0!
    inv_m = re.search(
        r"\b(?:divided\s+by|reduced\s+by(?:\s+a\s+factor\s+of)?|decreases?\s+by(?:\s+a\s+factor\s+of)?|smaller\s+by(?:\s+a\s+factor\s+of)?)\s+(\d+(?:\.\d+)?)(?!\s*/)",
        s,
    )
    if not inv_m:
        inv_m = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:x|times)\s+smaller\b", s)
    if inv_m:
        den = float(inv_m.group(1))
        if den > 0.0 and math.isfinite(1.0 / den):
            return 1.0 / den
    frac_m = re.search(
        r"(?:^|[\s=:*])(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?:\s*(?:x|times)\b)?",
        s,
    )
    if frac_m:
        num = float(frac_m.group(1))
        den = float(frac_m.group(2))
        if den > 0.0 and math.isfinite(num / den):
            return num / den
    num_m = re.search(
        r"(?:^|(?:factor\s+of|multiplied\s+by|scales\s+by|increases\s+(?:by\s+)?|becomes|stays|remains|is|by|=|\*)\s*)(\d+(?:\.\d+)?)(?!\s*/)(?:\s*(?:x|times)\b)?",
        s,
    )
    if num_m:
        val = float(num_m.group(1))
        if math.isfinite(val) and val >= 0.0:
            return val
    for kw, val in word_map.items():
        if re.search(rf"\b{re.escape(kw)}\b", s):
            return val
    return None


def evaluate_prediction_check(
    raw_check: str | None,
    expr: sympy.Expr,
    true_expr: sympy.Expr,
    query_var: str,
    query_k: float,
    active_symbols: Sequence[str],
    positive_symbols: bool = True,
    bonus: float = 0.25,
    tol: float = 1e-3,
    eval_point: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Deterministically verify a dynamic `PREDICTION_CHECK:` counterfactual via SymPy."""
    parsed_ratio = parse_scaling_ratio(raw_check)

    def _compute_ratio(target_expr: sympy.Expr) -> float | None:
        sym = (
            sympy.Symbol(query_var, real=True, positive=True)
            if positive_symbols
            else sympy.Symbol(query_var, real=True)
        )
        try:
            if target_expr == 0:
                return 0.0
            scaled = target_expr.subs(sym, sympy.Float(query_k) * sym)
            ratio_expr = sympy.simplify(scaled / target_expr)
            if ratio_expr.is_number:
                val = float(ratio_expr.evalf())
                return val if math.isfinite(val) else None
            # For non-homogeneous laws (e.g. Mercury `(1 - e^2)` in Std or Swap `x3`), evaluate
            # at an exact physical point from `eval_point` (extrap_data row 0) so `0 < e < 1` always holds!
            subs_pt = {}
            for name in active_symbols:
                s_obj = (
                    sympy.Symbol(name, real=True, positive=True)
                    if positive_symbols
                    else sympy.Symbol(name, real=True)
                )
                if eval_point is not None and name in eval_point:
                    subs_pt[s_obj] = sympy.Float(float(eval_point[name]))
                else:
                    subs_pt[s_obj] = sympy.Float(0.2 if name in ("e", "x3") else 1.5)
            val = float(ratio_expr.subs(subs_pt).evalf())
            return val if math.isfinite(val) else None
        except Exception:
            return None

    true_ratio = _compute_ratio(true_expr)
    model_ratio = _compute_ratio(expr)
    self_consistent = (
        parsed_ratio is not None
        and model_ratio is not None
        and abs(parsed_ratio - model_ratio) <= tol * max(1.0, abs(model_ratio))
    )
    gt_consistent = (
        parsed_ratio is not None
        and true_ratio is not None
        and abs(parsed_ratio - true_ratio) <= tol * max(1.0, abs(true_ratio))
    )
    check_bonus = float(bonus) if (self_consistent and gt_consistent) else 0.0
    return {
        "prediction_check_raw": raw_check,
        "prediction_check_var": query_var,
        "prediction_check_k": float(query_k),
        "prediction_check_parsed_ratio": parsed_ratio,
        "prediction_check_model_ratio": model_ratio,
        "prediction_check_true_ratio": true_ratio,
        "prediction_check_self_consistent": bool(self_consistent),
        "prediction_check_gt_consistent": bool(gt_consistent),
        "prediction_check_bonus": check_bonus,
    }


def check_dimensions(
    expr: sympy.Expr, symbol_dims: Mapping[str, Dim], target_dim: Dim
) -> tuple[bool, tuple[str, str, str] | None]:
    """Return `(dim_ok, serialized_inferred_dim)`."""
    inferred = infer_dimension(expr, symbol_dims)
    if inferred is None:
        return False, None
    if inferred is _DIM_ANY:
        return True, tuple(str(x) for x in target_dim)  # type: ignore[return-value]
    d: Dim = inferred  # type: ignore[assignment]
    return (d == target_dim), (str(d[0]), str(d[1]), str(d[2]))


def count_ast_nodes(expr: sympy.Basic) -> int:
    """Count total nodes in a SymPy expression tree."""
    return 1 + sum(count_ast_nodes(arg) for arg in expr.args)


# ---------------------------------------------------------------------------
# Deterministic Zhang-Shasha Exact Tree Edit Distance for Prior-Distance
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _TreeNode:
    label: str
    children: tuple["_TreeNode", ...] = ()
    key: str = ""


def _sympy_to_canonical_tree(expr: sympy.Basic) -> _TreeNode:
    """Convert a SymPy expression into a canonically ordered labeled AST."""
    if expr is sympy.S.Zero:
        label = "Int:0"
    elif isinstance(expr, sympy.Symbol):
        label = f"Sym:{expr.name}"
    elif isinstance(expr, sympy.Integer):
        label = f"Int:{int(expr)}"
    elif isinstance(expr, sympy.Rational):
        label = f"Rat:{expr.p}/{expr.q}"
    elif isinstance(expr, sympy.Float):
        label = f"Float:{float(expr):.6g}"
    elif expr is sympy.pi:
        label = "Const:pi"
    else:
        label = type(expr).__name__

    child_nodes = [_sympy_to_canonical_tree(arg) for arg in expr.args]
    if isinstance(expr, (sympy.Add, sympy.Mul)):
        child_nodes.sort(key=lambda n: n.key)

    children_tuple = tuple(child_nodes)
    key = (
        f"{label}({','.join(c.key for c in children_tuple)})"
        if children_tuple
        else label
    )
    return _TreeNode(label=label, children=children_tuple, key=key)


def _index_postorder(root: _TreeNode) -> tuple[list[str], list[int], list[int]]:
    """Return 1-indexed `(labels, leftmost_leaf_idx, keyroots)` for Zhang-Shasha."""
    labels: list[str] = [""]
    leftmost: list[int] = [0]

    def _dfs(node: _TreeNode) -> int:
        first_left: int | None = None
        for child in node.children:
            child_left = _dfs(child)
            if first_left is None:
                first_left = child_left
        idx = len(labels)
        labels.append(node.label)
        lm = idx if first_left is None else first_left
        leftmost.append(lm)
        return lm

    _dfs(root)
    n = len(labels) - 1
    seen_leftmost: dict[int, int] = {}
    for i in range(1, n + 1):
        seen_leftmost[leftmost[i]] = i
    keyroots = sorted(seen_leftmost.values())
    return labels, leftmost, keyroots


def ast_edit_distance(expr_a: sympy.Basic, expr_b: sympy.Basic) -> int:
    """Compute exact Zhang-Shasha tree edit distance between two SymPy ASTs."""
    tree_a = _sympy_to_canonical_tree(expr_a)
    tree_b = _sympy_to_canonical_tree(expr_b)
    if tree_a.key == tree_b.key:
        return 0

    la, lma, kra = _index_postorder(tree_a)
    lb, lmb, krb = _index_postorder(tree_b)
    m, n = len(la) - 1, len(lb) - 1
    td = [[0] * (n + 1) for _ in range(m + 1)]

    for i in kra:
        for j in krb:
            li, lj = lma[i], lmb[j]
            rows = i - li + 2
            cols = j - lj + 2
            fd = [[0] * cols for _ in range(rows)]
            for r in range(1, rows):
                fd[r][0] = fd[r - 1][0] + 1
            for c in range(1, cols):
                fd[0][c] = fd[0][c - 1] + 1

            for r in range(1, rows):
                i1 = li + r - 1
                for c in range(1, cols):
                    j1 = lj + c - 1
                    cost_sub = 0 if la[i1] == lb[j1] else 1
                    if lma[i1] == li and lmb[j1] == lj:
                        val = min(
                            fd[r - 1][c] + 1,
                            fd[r][c - 1] + 1,
                            fd[r - 1][c - 1] + cost_sub,
                        )
                        fd[r][c] = val
                        td[i1][j1] = val
                    else:
                        r_prev = lma[i1] - li
                        c_prev = lmb[j1] - lj
                        fd[r][c] = min(
                            fd[r - 1][c] + 1,
                            fd[r][c - 1] + 1,
                            fd[r_prev][c_prev] + td[i1][j1],
                        )
    return td[m][n]


# ---------------------------------------------------------------------------
# Base Physics Oracle Class
# ---------------------------------------------------------------------------

@dataclass
class OracleSpec:
    """Declarative specification for a deterministic physics oracle."""

    name: str
    target_symbol: str
    target_dim: Dim
    symbol_dims: dict[str, Dim]
    input_symbols: tuple[str, ...]
    symbol_swap_map: dict[str, str]
    target_swap_symbol: str
    true_equation: str
    prior_equation: str
    train_data: dict[str, np.ndarray]
    extrap_data: dict[str, np.ndarray]
    extrap_target: np.ndarray
    prompt_standard: str
    prompt_swapped: str
    prompt_standard_matched: str | None = None
    prompt_builder: Callable[..., str] | None = None
    extra_accepted_lhs: tuple[str, ...] = ()
    error_scale: float = DEFAULT_ERROR_SCALE
    baseline_nodes: int = DEFAULT_BASELINE_NODES
    calibration_notes: str = ""
    _cached_exprs: dict[str, Any] = field(default_factory=dict, repr=False)


class PhysicsOracle:
    """Deterministic Python/SymPy verifier for a physics law discovery task."""

    def __init__(self, spec: OracleSpec) -> None:
        self.spec = spec
        self._validate_spec()

    def _validate_spec(self) -> None:
        assert set(self.spec.symbol_dims.keys()) == set(self.spec.symbol_swap_map.keys()), (
            f"{self.spec.name}: symbol_dims and symbol_swap_map keys must match"
        )
        assert set(self.spec.input_symbols).issubset(set(self.spec.symbol_dims.keys())), (
            f"{self.spec.name}: input_symbols must be a subset of symbol_dims"
        )
        assert len(self.spec.input_symbols) >= 1, (
            f"{self.spec.name}: input_symbols must be non-empty"
        )
        assert len(set(self.spec.symbol_swap_map.values())) == len(self.spec.symbol_swap_map), (
            f"{self.spec.name}: symbol_swap_map values must be unique"
        )
        assert np.all(np.isfinite(self.spec.extrap_target)) and np.all(
            np.abs(self.spec.extrap_target) > 0
        ), f"{self.spec.name}: extrap_target must be finite and non-zero"
        for k in self.spec.symbol_dims:
            arr = self.spec.extrap_data[k]
            assert arr.shape == self.spec.extrap_target.shape, (
                f"{self.spec.name}: extrap_data[{k}] shape mismatch"
            )

    @property
    def name(self) -> str:
        return self.spec.name

    def active_symbols(self, symbol_swap: bool = False) -> list[str]:
        if not symbol_swap:
            return list(self.spec.symbol_dims.keys())
        return [self.spec.symbol_swap_map[k] for k in self.spec.symbol_dims.keys()]

    def active_input_symbols(self, symbol_swap: bool = False) -> set[str]:
        if not symbol_swap:
            return set(self.spec.input_symbols)
        return {self.spec.symbol_swap_map[k] for k in self.spec.input_symbols}

    def active_symbol_dims(self, symbol_swap: bool = False) -> dict[str, Dim]:
        if not symbol_swap:
            return dict(self.spec.symbol_dims)
        return {
            self.spec.symbol_swap_map[k]: v for k, v in self.spec.symbol_dims.items()
        }

    def accepted_lhs_names(self, symbol_swap: bool = False) -> set[str]:
        if symbol_swap:
            return {self.spec.target_swap_symbol}
        return {self.spec.target_symbol, *self.spec.extra_accepted_lhs}

    def translate_equation(self, equation: str, symbol_swap: bool = False) -> str:
        """Translate a standard-symbol equation string into swapped symbols if requested."""
        if not symbol_swap:
            return equation
        # Parse with standard symbols, substitute with swapped symbols safely.
        expr, _, err = safe_parse_equation(
            equation,
            list(self.spec.symbol_dims.keys()),
            self.accepted_lhs_names(symbol_swap=False),
        )
        if err or expr is None:
            raise ValueError(f"Failed to translate equation {equation!r}: {err}")
        subs = {
            sympy.Symbol(orig, real=True): sympy.Symbol(swapped, real=True)
            for orig, swapped in self.spec.symbol_swap_map.items()
        }
        return str(expr.xreplace(subs))

    def get_true_expr(
        self, symbol_swap: bool = False, positive_symbols: bool = False
    ) -> sympy.Expr:
        cache_key = f"true_{symbol_swap}_{positive_symbols}"
        if cache_key not in self.spec._cached_exprs:
            eq_str = self.translate_equation(self.spec.true_equation, symbol_swap=symbol_swap)
            expr, _, err = safe_parse_equation(
                eq_str,
                self.active_symbols(symbol_swap),
                self.accepted_lhs_names(symbol_swap),
                positive_symbols=positive_symbols,
            )
            if err or expr is None:
                raise RuntimeError(f"Invalid true_equation for {self.name}: {err}")
            self.spec._cached_exprs[cache_key] = expr
        return self.spec._cached_exprs[cache_key]

    def get_true_raw_ast_nodes(self, symbol_swap: bool = False) -> int:
        """Exact raw Python AST node count of `true_equation` (for fair v3 baseline_nodes)."""
        cache_key = f"true_raw_nodes_{symbol_swap}"
        if cache_key not in self.spec._cached_exprs:
            eq_str = self.translate_equation(self.spec.true_equation, symbol_swap=symbol_swap)
            _, _, raw_info, err = _parse_equation_with_raw_ast(
                eq_str,
                self.active_symbols(symbol_swap),
                self.accepted_lhs_names(symbol_swap),
                positive_symbols=False,
            )
            if err or raw_info is None:
                self.spec._cached_exprs[cache_key] = self.spec.baseline_nodes
            else:
                self.spec._cached_exprs[cache_key] = int(raw_info["raw_ast_nodes"])
        return int(self.spec._cached_exprs[cache_key])

    def get_prior_expr(self, symbol_swap: bool = False) -> sympy.Expr:
        cache_key = f"prior_{symbol_swap}"
        if cache_key not in self.spec._cached_exprs:
            eq_str = self.translate_equation(self.spec.prior_equation, symbol_swap=symbol_swap)
            expr, _, err = safe_parse_equation(
                eq_str,
                self.active_symbols(symbol_swap),
                self.accepted_lhs_names(symbol_swap),
            )
            if err or expr is None:
                raise RuntimeError(f"Invalid prior_equation for {self.name}: {err}")
            self.spec._cached_exprs[cache_key] = expr
        return self.spec._cached_exprs[cache_key]

    def get_matched_null_prompt(self, shuffle_seed: int | None = None) -> str:
        """Return Standard framing with Swap-matched 'contradict the null baseline' wording."""
        if self.spec.prompt_standard_matched is None:
            return self.get_prompt(symbol_swap=False, shuffle_seed=shuffle_seed)
        if shuffle_seed is None or self.spec.prompt_builder is None:
            return self.spec.prompt_standard_matched
        import inspect

        params = inspect.signature(self.spec.prompt_builder).parameters
        first_arr = next(iter(self.spec.train_data.values()))
        row_order = list(range(int(len(first_arr))))
        random.Random(int(shuffle_seed)).shuffle(row_order)
        if "matched_null_phrasing" in params:
            return self.spec.prompt_builder(
                False, row_order, matched_null_phrasing=True
            )
        return self.spec.prompt_standard_matched

    def get_prompt(
        self,
        symbol_swap: bool = False,
        shuffle_seed: int | None = None,
        obs_noise_pct: float = 0.0,
        noise_seed: int = 42,
        matched_null_phrasing: bool = False,
    ) -> str:
        """Return the era-pure 1913 (or symbol-swapped neutral) prompt string."""
        if matched_null_phrasing and not symbol_swap and obs_noise_pct <= 0.0:
            return self.get_matched_null_prompt(shuffle_seed=shuffle_seed)
        if (
            shuffle_seed is None
            and obs_noise_pct <= 0.0
            and not matched_null_phrasing
        ) or self.spec.prompt_builder is None:
            return self.spec.prompt_swapped if symbol_swap else self.spec.prompt_standard
        import inspect

        params = inspect.signature(self.spec.prompt_builder).parameters
        first_arr = next(iter(self.spec.train_data.values()))
        n_rows = int(len(first_arr))
        row_order: list[int] | None = None
        if shuffle_seed is not None:
            row_order = list(range(n_rows))
            random.Random(int(shuffle_seed)).shuffle(row_order)

        kwargs: dict[str, Any] = {}
        if obs_noise_pct > 0.0:
            if "obs_noise_pct" not in params:
                raise NotImplementedError(
                    f"Oracle {self.name!r} prompt_builder does not support obs_noise_pct={obs_noise_pct}"
                )
            kwargs["obs_noise_pct"] = float(obs_noise_pct)
            if "noise_seed" in params:
                kwargs["noise_seed"] = int(noise_seed)
        if "matched_null_phrasing" in params and matched_null_phrasing and not symbol_swap:
            kwargs["matched_null_phrasing"] = True
        return self.spec.prompt_builder(symbol_swap, row_order, **kwargs)

    def _evaluate_extrapolation_detailed(
        self, expr: sympy.Expr, symbol_swap: bool, positive_symbols: bool = False
    ) -> tuple[float | None, float | None, float | None, float | None, str | None]:
        """Evaluate `expr` on held-out split; return `(mse, rmsre, mean_log_err, std_log_err, err)`."""
        orig_names = list(self.spec.symbol_dims.keys())
        active_names = (
            [self.spec.symbol_swap_map[k] for k in orig_names]
            if symbol_swap
            else orig_names
        )
        sym_args = [
            (
                sympy.Symbol(name, real=True, positive=True)
                if positive_symbols
                else sympy.Symbol(name, real=True)
            )
            for name in active_names
        ]
        arrays = [
            np.asarray(self.spec.extrap_data[k], dtype=np.float64) for k in orig_names
        ]
        y_true = np.asarray(self.spec.extrap_target, dtype=np.float64)

        try:
            fn = sympy.lambdify(sym_args, expr, modules="numpy")
            with np.errstate(all="ignore"):
                raw = fn(*arrays)
        except Exception as exc:
            return None, None, None, None, f"eval_error:{type(exc).__name__}"

        try:
            raw_arr = np.asarray(raw)
        except Exception as exc:
            return None, None, None, None, f"array_conversion_error:{type(exc).__name__}"

        if np.iscomplexobj(raw_arr):
            if np.any(np.abs(np.imag(raw_arr)) > 1e-12):
                return None, None, None, None, "complex_eval_output"
            raw_arr = np.real(raw_arr)

        try:
            y_pred = np.broadcast_to(
                np.asarray(raw_arr, dtype=np.float64), y_true.shape
            )
        except Exception as exc:
            return None, None, None, None, f"broadcast_error:{type(exc).__name__}"

        if not np.all(np.isfinite(y_pred)):
            return None, None, None, None, "non_finite_eval_output"

        rel_err = np.abs(y_pred - y_true) / np.abs(y_true)
        rel_err_clipped = np.minimum(rel_err, REL_ERR_CLIP)
        extrap_mse = float(np.mean(rel_err_clipped ** 2))
        extrap_rmsre = float(np.sqrt(extrap_mse))

        mean_log_err: float | None = None
        std_log_err: float | None = None
        if bool(np.all(np.abs(y_pred) > 0.0) and np.all(np.sign(y_pred) == np.sign(y_true))):
            with np.errstate(all="ignore"):
                ratios = np.abs(y_pred / y_true)
                signed_log_ratios = np.log10(ratios)
                log_errs = np.abs(signed_log_ratios)
            if np.all(np.isfinite(signed_log_ratios)):
                mean_log_err = float(np.mean(log_errs))
                std_log_err = float(np.std(signed_log_ratios))

        return extrap_mse, extrap_rmsre, mean_log_err, std_log_err, None

    def _evaluate_extrapolation(
        self, expr: sympy.Expr, symbol_swap: bool
    ) -> tuple[float | None, float | None, float | None, str | None]:
        """Backward-compatible 4-tuple wrapper over `_evaluate_extrapolation_detailed`."""
        mse, rmsre, mean_log_err, _, err = self._evaluate_extrapolation_detailed(
            expr, symbol_swap=symbol_swap, positive_symbols=False
        )
        return mse, rmsre, mean_log_err, err

    @staticmethod
    def _deterministic_random_reward(text: str, seed: int | None) -> float:
        """Return deterministic seeded uniform noise in [-1.0, 1.0] independent of quality."""
        base_seed = 0 if seed is None else int(seed)
        payload = f"{base_seed}::{text}".encode("utf-8", errors="replace")
        digest = hashlib.sha256(payload).digest()
        derived_seed = int.from_bytes(digest[:8], "big")
        rng = random.Random(derived_seed)
        return float(rng.uniform(-1.0, 1.0))

    def score_completion(
        self,
        text: str,
        symbol_swap: bool = False,
        random_reward: bool = False,
        seed: int | None = None,
        parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
        reward_version: str = "v1",
        prediction_check_query: tuple[str, float] | None = None,
        prediction_check_weight: float = 0.25,
    ) -> dict[str, Any]:
        """Deterministically score a model completion against this physics oracle.

        - `reward_version="v1"`: Exact Phase 1–4a verifier behavior.
        - `reward_version="v2"`: Stage 4b anti-collapse shaping (preserved bit-for-bit).
        - `reward_version="v3"`: Stage C hardened verifier: strict single-EQUATION parser,
          scale-free log-ratio shape bridge (closing Mercury `1e-6 * e`), fractional-axis
          Fourier L1 penalty (closing `sqrt` valleys), per-oracle `baseline_nodes` (no
          penalty on true Mercury GR), `positive=True` SymPy simplification (closing
          `Abs`/`sqrt(x^2)`/`log(exp)` loopholes), and `1e-4` solved RMSRE threshold.
        """
        if reward_version not in VALID_REWARD_VERSIONS:
            raise ValueError(
                f"Unsupported reward_version {reward_version!r}. Expected one of {VALID_REWARD_VERSIONS}"
            )
        is_v3 = reward_version == "v3"
        syntax_fail_val = SYNTAX_FAIL_REWARD if reward_version == "v1" else SYNTAX_FAIL_REWARD_V2

        pred_check_raw: str | None = None
        struct_err: str | None = None
        if is_v3:
            assumption, raw_equation, pred_check_raw, struct_err = (
                extract_structured_fields_strict(text)
            )
        else:
            assumption, raw_equation = extract_structured_fields(text)
        has_assumption = assumption is not None

        base_result: dict[str, Any] = {
            "reward": syntax_fail_val,
            "verifier_reward": syntax_fail_val,
            "reward_version": reward_version,
            "syntax_ok": False,
            "dim_ok": False,
            "dim_l1_distance": None,
            "dim_bonus": 0.0,
            "uses_input_var": False,
            "non_constant_bonus": 0.0,
            "extrap_score": 0.0,
            "shape_score": 0.0,
            "log_mag_score": 0.0,
            "rmsre_score": 0.0,
            "mean_log_err": None,
            "std_log_err": None,
            "extrap_mse": None,
            "extrap_rmsre": None,
            "ast_nodes": None,
            "raw_ast_nodes": None,
            "redundancy_nodes": None,
            "has_div_op": False,
            "has_pow_op": False,
            "parsimony_penalty": 0.0,
            "prior_distance": None,
            "is_solved": False,
            "symbolic_exact": False,
            "assumption": assumption,
            "has_assumption": has_assumption,
            "equation": raw_equation,
            "parsed_expr": None,
            "inferred_dim": None,
            "error": None,
            "symbol_swap": bool(symbol_swap),
            "random_reward": bool(random_reward),
            "parsimony_weight": float(parsimony_weight),
            "seed": seed,
            "target": self.name,
        }
        if prediction_check_query is not None:
            base_result.update(
                {
                    "prediction_check_raw": pred_check_raw,
                    "prediction_check_var": str(prediction_check_query[0]),
                    "prediction_check_k": float(prediction_check_query[1]),
                    "prediction_check_parsed_ratio": parse_scaling_ratio(pred_check_raw),
                    "prediction_check_model_ratio": None,
                    "prediction_check_true_ratio": None,
                    "prediction_check_self_consistent": False,
                    "prediction_check_gt_consistent": False,
                    "prediction_check_bonus": 0.0,
                }
            )

        if struct_err is not None or raw_equation is None:
            base_result["error"] = struct_err or "missing_equation_line"
            if random_reward:
                base_result["reward"] = self._deterministic_random_reward(text, seed)
            return base_result

        expr, _, raw_ast_info, parse_err = _parse_equation_with_raw_ast(
            raw_equation,
            self.active_symbols(symbol_swap),
            self.accepted_lhs_names(symbol_swap),
            positive_symbols=is_v3,
        )
        if parse_err or expr is None or raw_ast_info is None:
            base_result["error"] = parse_err or "parse_failed"
            if random_reward:
                base_result["reward"] = self._deterministic_random_reward(text, seed)
            return base_result

        extrap_mse, extrap_rmsre, mean_log_err, std_log_err, eval_err = (
            self._evaluate_extrapolation_detailed(
                expr, symbol_swap=symbol_swap, positive_symbols=is_v3
            )
        )
        if eval_err or extrap_mse is None or extrap_rmsre is None:
            base_result["error"] = eval_err or "eval_failed"
            if random_reward:
                base_result["reward"] = self._deterministic_random_reward(text, seed)
            return base_result

        active_dims = self.active_symbol_dims(symbol_swap)
        inferred_raw = infer_dimension(expr, active_dims)
        dim_ok, inferred_dim = check_dimensions(
            expr,
            active_dims,
            self.spec.target_dim,
        )
        dim_l1 = (
            dimension_l1_distance_v3(inferred_raw, self.spec.target_dim)
            if is_v3
            else dimension_l1_distance(inferred_raw, self.spec.target_dim)
        )

        active_inputs = self.active_input_symbols(symbol_swap)
        uses_input_var = any(sym.name in active_inputs for sym in expr.free_symbols)

        raw_extrap = 1.0 / (1.0 + self.spec.error_scale * extrap_rmsre)
        anchor_at_one = 1.0 / (1.0 + self.spec.error_scale * 1.0)
        reanchored_rmsre = float(
            max(0.0, (raw_extrap - anchor_at_one) / (1.0 - anchor_at_one))
        )

        ast_nodes = count_ast_nodes(expr)
        raw_ast_nodes = int(raw_ast_info["raw_ast_nodes"])
        try:
            simplified_raw_nodes = count_raw_python_ast_nodes(
                ast.parse(str(expr), mode="eval")
            )
        except SyntaxError:
            simplified_raw_nodes = ast_nodes
        redundancy_nodes = max(0, raw_ast_nodes - simplified_raw_nodes)

        non_constant_bonus = NON_CONSTANT_BONUS if uses_input_var else 0.0
        shape_score = 0.0

        if reward_version == "v1":
            extrap_score = reanchored_rmsre
            log_mag_score = 0.0
            rmsre_score = reanchored_rmsre
            dim_bonus = DIM_BONUS if (dim_ok and uses_input_var) else 0.0
            excess_nodes = max(0, ast_nodes - self.spec.baseline_nodes)
            parsimony_penalty = float(
                max(0.0, parsimony_weight) * excess_nodes * extrap_score
            )
        elif reward_version == "v2":
            if not uses_input_var or dim_l1 is None:
                dim_bonus = 0.0
            else:
                dim_bonus = float(DIM_BONUS / (1.0 + dim_l1))

            if dim_ok and uses_input_var:
                if mean_log_err is not None:
                    log_mag_score = float(
                        V2_LOG_MAG_WEIGHT * math.exp(-V2_LOG_MAG_DECAY * mean_log_err)
                    )
                else:
                    log_mag_score = 0.0
                rmsre_score = float(V2_RMSRE_WEIGHT * reanchored_rmsre)
                extrap_score = float(log_mag_score + rmsre_score)
            else:
                log_mag_score = 0.0
                rmsre_score = 0.0
                extrap_score = 0.0

            excess_raw_nodes = max(0, raw_ast_nodes - self.spec.baseline_nodes)
            parsimony_penalty = (
                float(
                    max(0.0, parsimony_weight)
                    * (excess_raw_nodes * extrap_score + redundancy_nodes)
                )
                if uses_input_var
                else 0.0
            )
        else:
            if not uses_input_var or dim_l1 is None:
                dim_bonus = 0.0
            else:
                dim_bonus = float(DIM_BONUS / (1.0 + dim_l1))

            if dim_ok and uses_input_var:
                if std_log_err is not None and mean_log_err is not None:
                    # Constant / zero-variance-explained guard: a constant or wrong-direction
                    # predictor (std_log_err >= std(log10(|y_true|))) gets 0.0 shape credit
                    # even on narrow-range tables (e.g. std(log10(y)) ~ 0.3).
                    y_true_arr = np.asarray(self.spec.extrap_target, dtype=np.float64)
                    std_log_true = float(np.std(np.log10(np.abs(y_true_arr))))
                    if std_log_true > 1e-6 and std_log_err >= 0.999 * std_log_true:
                        shape_score = 0.0
                    else:
                        shape_score = float(math.exp(-V3_SHAPE_DECAY * (std_log_err ** 2)))
                    soft_mag_floor = float(
                        max(V3_SOFT_MAG_FLOOR, math.exp(-V3_SOFT_MAG_DECAY * mean_log_err))
                    )
                    mag_factor = float(1.0 / (1.0 + V2_LOG_MAG_DECAY * mean_log_err))
                    log_mag_score = float(
                        V3_SHAPE_WEIGHT * shape_score * soft_mag_floor
                        + V3_SHAPE_MAG_WEIGHT * shape_score * mag_factor
                    )
                else:
                    shape_score = 0.0
                    log_mag_score = 0.0
                rmsre_score = float(V3_RMSRE_WEIGHT * reanchored_rmsre)
                extrap_score = float(log_mag_score + rmsre_score)
            else:
                shape_score = 0.0
                log_mag_score = 0.0
                rmsre_score = 0.0
                extrap_score = 0.0

            effective_baseline = max(
                self.spec.baseline_nodes,
                self.get_true_raw_ast_nodes(symbol_swap=symbol_swap),
            )
            excess_raw_nodes = max(0, raw_ast_nodes - effective_baseline)
            parsimony_penalty = (
                float(
                    max(0.0, parsimony_weight)
                    * (excess_raw_nodes * extrap_score + redundancy_nodes)
                )
                if uses_input_var
                else 0.0
            )

        raw_verifier_reward = (
            extrap_score + dim_bonus + non_constant_bonus - parsimony_penalty
        )
        reward_floor = (
            NON_CONSTANT_REWARD_FLOOR if uses_input_var else CONSTANT_REWARD_FLOOR
        )
        verifier_reward = float(max(reward_floor, raw_verifier_reward))

        solved_thresh = SOLVED_RMSRE_THRESHOLD_V3 if is_v3 else SOLVED_RMSRE_THRESHOLD
        is_solved = bool(dim_ok and uses_input_var and extrap_rmsre <= solved_thresh)

        pred_check_info: dict[str, Any] = {}
        if prediction_check_query is not None:
            q_var, q_k = prediction_check_query
            true_expr_for_check = self.get_true_expr(
                symbol_swap=symbol_swap, positive_symbols=is_v3
            )
            orig_names = list(self.spec.symbol_dims.keys())
            active_names = self.active_symbols(symbol_swap)
            phys_eval_point = {
                a_name: float(self.spec.extrap_data[o_name][0])
                for o_name, a_name in zip(orig_names, active_names)
            }
            # Strict anti-hack gate: PREDICTION_CHECK bonus only unlocked on dim_ok laws with
            # exact or near-exact functional scaling (`is_solved` or `shape_score >= 0.90`).
            eligible_for_pc_bonus = bool(
                dim_ok and uses_input_var and (is_solved or shape_score >= 0.90)
            )
            pred_check_info = evaluate_prediction_check(
                raw_check=pred_check_raw,
                expr=expr,
                true_expr=true_expr_for_check,
                query_var=q_var,
                query_k=q_k,
                active_symbols=active_names,
                positive_symbols=is_v3,
                bonus=prediction_check_weight if eligible_for_pc_bonus else 0.0,
                eval_point=phys_eval_point,
            )
            verifier_reward = float(verifier_reward + pred_check_info["prediction_check_bonus"])

        prior_expr = self.get_prior_expr(symbol_swap=symbol_swap)
        prior_dist = ast_edit_distance(expr, prior_expr)

        symbolic_exact = False
        if is_solved and ast_nodes <= 60:
            try:
                true_expr = self.get_true_expr(
                    symbol_swap=symbol_swap, positive_symbols=is_v3
                )
                diff = sympy.simplify(expr - true_expr)
                symbolic_exact = bool(diff == 0)
            except Exception:
                symbolic_exact = False

        final_reward = (
            self._deterministic_random_reward(text, seed)
            if random_reward
            else verifier_reward
        )

        base_result.update(
            {
                "reward": final_reward,
                "verifier_reward": verifier_reward,
                "syntax_ok": True,
                "dim_ok": dim_ok,
                "dim_l1_distance": dim_l1,
                "dim_bonus": dim_bonus,
                "uses_input_var": uses_input_var,
                "non_constant_bonus": non_constant_bonus,
                "extrap_score": extrap_score,
                "shape_score": shape_score,
                "log_mag_score": log_mag_score,
                "rmsre_score": rmsre_score,
                "mean_log_err": mean_log_err,
                "std_log_err": std_log_err,
                "extrap_mse": extrap_mse,
                "extrap_rmsre": extrap_rmsre,
                "ast_nodes": ast_nodes,
                "raw_ast_nodes": raw_ast_nodes,
                "redundancy_nodes": redundancy_nodes,
                "has_div_op": bool(raw_ast_info["has_div_op"]),
                "has_pow_op": bool(raw_ast_info["has_pow_op"]),
                "parsimony_penalty": parsimony_penalty,
                "prior_distance": prior_dist,
                "is_solved": is_solved,
                "symbolic_exact": symbolic_exact,
                "parsed_expr": str(expr),
                "inferred_dim": inferred_dim,
                "error": None,
                **pred_check_info,
            }
        )
        return base_result


def score_completion(
    oracle: PhysicsOracle,
    text: str,
    symbol_swap: bool = False,
    random_reward: bool = False,
    seed: int | None = None,
    parsimony_weight: float = DEFAULT_PARSIMONY_WEIGHT,
    reward_version: str = "v1",
) -> dict[str, Any]:
    """Functional wrapper delegating to `oracle.score_completion(...)`."""
    return oracle.score_completion(
        text=text,
        symbol_swap=symbol_swap,
        random_reward=random_reward,
        seed=seed,
        parsimony_weight=parsimony_weight,
        reward_version=reward_version,
    )
