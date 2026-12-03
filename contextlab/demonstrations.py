"""In-Context Learning and Demonstration Engineering.

Treats demonstrations as first-class versioned context artifacts:
- Zero-shot, few-shot, and many-shot packing under token budgets.
- Dynamic demonstration selection combining semantic similarity, task suitability,
  and Maximal Marginal Relevance (MMR) diversity.
- Positive, negative, counterexample, and boundary-case balancing.
- Ordering strategies (authority-first, easy-to-hard, most-similar-last / recency bias).
- Contamination & label-leakage detection against evaluation queries.
- Controlled 2x2x2 factorial ablation harness separating Instructions,
  Factual Retrieval, and Demonstrations.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass(frozen=True)
class Demonstration:
    demo_id: str
    task_type: str
    query_text: str
    answer_text: str
    label: str
    polarity: str = "positive"      # positive | negative | boundary | counterexample
    tokens: int = 80
    governing_doc_id: str = ""
    difficulty: float = 0.5         # 0..1


@dataclass(frozen=True)
class ContaminationFlag:
    demo_id: str
    eval_id: str
    overlap_score: float
    exact_match: bool
    reason: str


def detect_contamination(
    demos: Sequence[Demonstration],
    eval_queries: Sequence[tuple[str, str]],
    ngram_threshold: float = 0.80,
) -> list[ContaminationFlag]:
    """Flag potential test-set leakage or near-duplicate demonstrations before assembly."""
    flags: list[ContaminationFlag] = []
    for d in demos:
        dt = _tokens(d.query_text)
        for eid, qtext in eval_queries:
            qt = _tokens(qtext)
            exact = d.query_text.strip().lower() == qtext.strip().lower()
            ov = _jaccard(dt, qt)
            if exact or ov >= ngram_threshold:
                flags.append(
                    ContaminationFlag(
                        demo_id=d.demo_id,
                        eval_id=eid,
                        overlap_score=round(ov, 4),
                        exact_match=exact,
                        reason="Exact query match (label leakage)" if exact else f"High lexical overlap ({ov:.2f})",
                    )
                )
    return flags


def select_demonstrations(
    query: str,
    task_type: str,
    pool: Sequence[Demonstration],
    *,
    token_budget: int,
    max_shots: int = 6,
    lambda_diversity: float = 0.65,
    require_boundary: bool = True,
    ordering: str = "similar_last",
    excluded_ids: set[str] | None = None,
) -> list[Demonstration]:
    """MMR diversity-aware demonstration selector with boundary coverage and ordering.

    Score = task_suitability * (lambda * relevance - (1 - lambda) * max_redundancy)
    """
    excluded = excluded_ids or set()
    qtoks = _tokens(query)
    candidates = [d for d in pool if d.demo_id not in excluded and d.tokens <= token_budget]
    selected: list[Demonstration] = []
    used_tokens = 0

    def relevance(d: Demonstration) -> float:
        sim = _jaccard(qtoks, _tokens(d.query_text))
        suitability = 1.0 if d.task_type == task_type else 0.35
        return suitability * (0.25 + 0.75 * sim)

    # Optionally ensure at least one boundary/counterexample demonstration if available
    if require_boundary:
        boundaries = [d for d in candidates if d.polarity in ("boundary", "counterexample", "negative")]
        if boundaries:
            best_b = max(boundaries, key=relevance)
            if best_b.tokens <= token_budget and len(selected) < max_shots:
                selected.append(best_b)
                used_tokens += best_b.tokens

    while len(selected) < max_shots:
        best_d: Demonstration | None = None
        best_score = -math.inf
        for d in candidates:
            if d in selected or used_tokens + d.tokens > token_budget:
                continue
            rel = relevance(d)
            if selected:
                max_sim = max(_jaccard(_tokens(d.query_text), _tokens(s.query_text)) for s in selected)
                # Label-diversity bonus if label not yet represented
                label_bonus = 0.12 if all(s.label != d.label for s in selected) else 0.0
            else:
                max_sim = 0.0
                label_bonus = 0.0
            mmr = lambda_diversity * rel - (1.0 - lambda_diversity) * max_sim + label_bonus
            if mmr > best_score:
                best_score = mmr
                best_d = d
        if best_d is None:
            break
        selected.append(best_d)
        used_tokens += best_d.tokens

    if ordering == "similar_last":
        # Recency bias: place most relevant demonstration closest to the query
        selected.sort(key=relevance)
    elif ordering == "easy_to_hard":
        selected.sort(key=lambda d: d.difficulty)
    elif ordering == "positive_first":
        order_map = {"positive": 0, "boundary": 1, "counterexample": 2, "negative": 3}
        selected.sort(key=lambda d: (order_map.get(d.polarity, 9), -relevance(d)))
    return selected


@dataclass(frozen=True)
class FactorialCell:
    has_instructions: bool
    has_retrieval: bool
    has_demonstrations: bool
    accuracy: float
    format_valid_rate: float
    avg_tokens: float
    n_items: int


def run_factorial_ablation(
    items: Sequence[dict],
    evaluator: Callable[[dict, bool, bool, bool], tuple[bool, bool, int]],
) -> dict[str, object]:
    """Run a 2x2x2 full-factorial ablation over (Instructions, Retrieval, Demonstrations).

    Returns per-cell metrics and exact main effects + pairwise interactions so the
    reader can attribute accuracy and formatting gains to each context component.
    """
    cells: list[FactorialCell] = []
    grid: dict[tuple[bool, bool, bool], float] = {}
    for ins in (False, True):
        for ret in (False, True):
            for dem in (False, True):
                correct = 0
                fmt_ok = 0
                toks = 0
                for item in items:
                    ok, fmt, t = evaluator(item, ins, ret, dem)
                    correct += int(ok)
                    fmt_ok += int(fmt)
                    toks += t
                n = max(1, len(items))
                acc = correct / n
                grid[(ins, ret, dem)] = acc
                cells.append(
                    FactorialCell(ins, ret, dem, round(acc, 4), round(fmt_ok / n, 4), round(toks / n, 1), len(items))
                )

    def mean_where(pred: Callable[[tuple[bool, bool, bool]], bool]) -> float:
        vals = [v for k, v in grid.items() if pred(k)]
        return sum(vals) / len(vals)

    main_effects = {
        "instructions": round(mean_where(lambda k: k[0]) - mean_where(lambda k: not k[0]), 4),
        "retrieval": round(mean_where(lambda k: k[1]) - mean_where(lambda k: not k[1]), 4),
        "demonstrations": round(mean_where(lambda k: k[2]) - mean_where(lambda k: not k[2]), 4),
    }
    interactions = {
        "instructions_x_retrieval": round(
            0.5 * (
                (grid[(True, True, True)] + grid[(True, True, False)]) / 2
                - (grid[(True, False, True)] + grid[(True, False, False)]) / 2
                - (grid[(False, True, True)] + grid[(False, True, False)]) / 2
                + (grid[(False, False, True)] + grid[(False, False, False)]) / 2
            ),
            4,
        ),
        "retrieval_x_demonstrations": round(
            0.5 * (
                (grid[(True, True, True)] + grid[(False, True, True)]) / 2
                - (grid[(True, True, False)] + grid[(False, True, False)]) / 2
                - (grid[(True, False, True)] + grid[(False, False, True)]) / 2
                + (grid[(True, False, False)] + grid[(False, False, False)]) / 2
            ),
            4,
        ),
    }
    return {"cells": cells, "main_effects": main_effects, "interactions": interactions}
