"""Deterministic Tier-1 physics oracles for discovery-1913-rlvr."""

from __future__ import annotations

from oracles.base import (
    BANNED_POST_1913_TERMS,
    PhysicsOracle,
    ast_edit_distance,
    check_dimensions,
    count_ast_nodes,
    find_banned_terms,
    score_completion,
)
from oracles.de_broglie import ORACLE as DE_BROGLIE_ORACLE
from oracles.hubble import ORACLE as HUBBLE_ORACLE
from oracles.mercury import ORACLE as MERCURY_ORACLE
from oracles.synthetic_2var_div import ORACLE as SYNTHETIC_2VAR_DIV_ORACLE
from oracles.synthetic_3var import ORACLE as SYNTHETIC_3VAR_ORACLE

ORACLES: dict[str, PhysicsOracle] = {
    "hubble": HUBBLE_ORACLE,
    "mercury": MERCURY_ORACLE,
    "de_broglie": DE_BROGLIE_ORACLE,
    "synthetic_2var_div": SYNTHETIC_2VAR_DIV_ORACLE,
    "synthetic_3var": SYNTHETIC_3VAR_ORACLE,
}


def get_oracle(name: str) -> PhysicsOracle:
    """Look up a registered Tier-1 physics oracle by name."""
    if name not in ORACLES:
        raise KeyError(f"Unknown oracle {name!r}. Available: {sorted(ORACLES)}")
    return ORACLES[name]


__all__ = [
    "BANNED_POST_1913_TERMS",
    "DE_BROGLIE_ORACLE",
    "HUBBLE_ORACLE",
    "MERCURY_ORACLE",
    "ORACLES",
    "PhysicsOracle",
    "SYNTHETIC_2VAR_DIV_ORACLE",
    "SYNTHETIC_3VAR_ORACLE",
    "ast_edit_distance",
    "check_dimensions",
    "count_ast_nodes",
    "find_banned_terms",
    "get_oracle",
    "score_completion",
]
