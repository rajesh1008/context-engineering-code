"""Mathematical Foundations of Context Engineering: Constrained Information Optimisation.

Implements:
- Information theory: Shannon entropy H(Y), conditional entropy H(Y|X), mutual
  information I(Y;X), conditional mutual information I(Y;X2|X1), and the
  Information Bottleneck Lagrangian L_IB = I(Z;X) - beta * I(Z;Y).
- Bayesian decision theory & Value of Information: posterior updates, expected
  task loss, Expected Value of Sample Information (EVSI), and marginal utility.
- Constrained context selection: exact 0-1 knapsack (DP / branch-and-bound),
  multidimensional knapsack (tokens, latency, dollar cost), submodular
  diversity-aware greedy selection (with redundancy penalty), dependency-constrained
  selection, and Pareto frontier extraction.
- Sequential information acquisition (POMDP / optimal stopping): decides among
  RETRIEVE, REASON, CLARIFY, ANSWER, ABSTAIN, and ESCALATE to minimise
  expected task loss + lambda_c * cost + lambda_l * latency + lambda_r * risk
  subject to hard admissibility constraints.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence


# ---------------------------------------------------------------------------
# 1. Information Theory
# ---------------------------------------------------------------------------

def _normalise_probs(probs: Sequence[float]) -> list[float]:
    total = sum(probs)
    if total <= 0:
        raise ValueError("Probability distribution must have positive total mass")
    return [p / total for p in probs if p > 0.0]


def shannon_entropy(probs: Sequence[float], base: float = 2.0) -> float:
    """Compute H(X) = -sum_x p(x) log_b p(x) in bits (default base 2)."""
    ps = _normalise_probs(probs)
    log_b = math.log(base)
    return -sum(p * math.log(p) / log_b for p in ps)


def conditional_entropy(joint_xy: Sequence[Sequence[float]], base: float = 2.0) -> float:
    """Compute H(Y | X) from a 2D joint probability table P(X=i, Y=j)."""
    total = sum(sum(row) for row in joint_xy)
    if total <= 0:
        raise ValueError("Joint distribution must have positive mass")
    log_b = math.log(base)
    h_cond = 0.0
    for row in joint_xy:
        p_x = sum(row) / total
        if p_x <= 0.0:
            continue
        for val in row:
            p_xy = val / total
            if p_xy > 0.0:
                h_cond -= p_xy * math.log(p_xy / p_x) / log_b
    return h_cond


def mutual_information(joint_xy: Sequence[Sequence[float]], base: float = 2.0) -> float:
    """Compute I(X; Y) = H(Y) - H(Y | X) >= 0."""
    n_cols = len(joint_xy[0])
    p_y = [sum(row[j] for row in joint_xy) for j in range(n_cols)]
    return max(0.0, shannon_entropy(p_y, base=base) - conditional_entropy(joint_xy, base=base))


def conditional_mutual_information(
    joint_xyz: dict[tuple[str, str, str], float], base: float = 2.0
) -> float:
    """Compute I(Y; X2 | X1) = sum p(x1,x2,y) log [ p(x1) p(x1,x2,y) / (p(x1,x2) p(x1,y)) ].

    Keys in `joint_xyz` are `(x1, x2, y)` tuples with non-negative weights.
    Measures genuine incremental information of candidate evidence X2 given
    already-selected evidence X1 (zero if X2 is completely redundant with X1).
    """
    total = sum(joint_xyz.values())
    if total <= 0:
        raise ValueError("Joint distribution must have positive mass")
    p_x1: dict[str, float] = {}
    p_x1x2: dict[tuple[str, str], float] = {}
    p_x1y: dict[tuple[str, str], float] = {}
    norm = {}
    for (x1, x2, y), w in joint_xyz.items():
        if w <= 0:
            continue
        p = w / total
        norm[(x1, x2, y)] = p
        p_x1[x1] = p_x1.get(x1, 0.0) + p
        p_x1x2[(x1, x2)] = p_x1x2.get((x1, x2), 0.0) + p
        p_x1y[(x1, y)] = p_x1y.get((x1, y), 0.0) + p
    log_b = math.log(base)
    cmi = 0.0
    for (x1, x2, y), p in norm.items():
        denom = p_x1x2[(x1, x2)] * p_x1y[(x1, y)]
        if denom > 0:
            cmi += p * math.log((p_x1[x1] * p) / denom) / log_b
    return max(0.0, cmi)


def information_bottleneck_objective(
    i_z_x: float, i_z_y: float, beta: float
) -> float:
    """Information Bottleneck Lagrangian L_IB = I(Z; X) - beta * I(Z; Y) (minimise).

    Lower is better: compresses raw corpus X into context packet Z while
    preserving task-relevant mutual information I(Z; Y) weighted by beta > 0.
    """
    if beta < 0:
        raise ValueError("beta must be non-negative")
    return i_z_x - beta * i_z_y


# ---------------------------------------------------------------------------
# 2. Bayesian Decision Theory & Value of Information
# ---------------------------------------------------------------------------

def bayes_update(prior: dict[str, float], likelihoods: dict[str, float]) -> dict[str, float]:
    """Compute posterior P(theta | signal) proportional to P(theta) * P(signal | theta)."""
    unnorm = {k: prior[k] * likelihoods.get(k, 0.0) for k in prior}
    z = sum(unnorm.values())
    if z <= 0:
        raise ValueError("Posterior normalisation constant is zero; contradictory signal")
    return {k: v / z for k, v in unnorm.items()}


def min_expected_loss(
    belief: dict[str, float],
    loss_matrix: dict[str, dict[str, float]],
) -> tuple[str, float]:
    """Return (optimal_action, minimum_expected_loss) under belief P(theta).

    `loss_matrix[action][state]` gives the loss incurred when taking `action`
    while true state is `state`.
    """
    best_action = ""
    best_loss = math.inf
    for action, state_losses in loss_matrix.items():
        exp_loss = sum(belief[s] * state_losses[s] for s in belief)
        if exp_loss < best_loss:
            best_loss = exp_loss
            best_action = action
    return best_action, best_loss


def expected_value_of_sample_information(
    prior: dict[str, float],
    loss_matrix: dict[str, dict[str, float]],
    signal_likelihoods: dict[str, dict[str, float]],
) -> float:
    """Compute EVSI = E_prior[L*] - sum_s P(s) * E_{posterior(s)}[L*].

    `signal_likelihoods[signal][state]` = P(signal | state).
    Always non-negative by Jensen's inequality (concavity of min expected loss).
    """
    _, prior_loss = min_expected_loss(prior, loss_matrix)
    expected_post_loss = 0.0
    for signal, lik in signal_likelihoods.items():
        p_signal = sum(prior[s] * lik.get(s, 0.0) for s in prior)
        if p_signal <= 0:
            continue
        post = bayes_update(prior, lik)
        _, post_loss = min_expected_loss(post, loss_matrix)
        expected_post_loss += p_signal * post_loss
    return max(0.0, prior_loss - expected_post_loss)


# ---------------------------------------------------------------------------
# 3. Unified Constrained Context Optimisation & Knapsack / Submodular Solvers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateItem:
    item_id: str
    tokens: int
    utility: float                      # estimated task loss reduction / information gain
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    operational_risk: float = 0.0       # e.g. staleness / unverified-source risk penalty
    admissible: bool = True             # hard gate: privacy, entitlement, temporal, authority
    mandatory: bool = False             # hard inclusion requirement if admissible
    dependencies: tuple[str, ...] = ()  # item_ids that must also be selected
    topic_tags: tuple[str, ...] = ()    # used for submodular diversity / redundancy penalty


@dataclass(frozen=True)
class ObjectiveWeights:
    lambda_cost: float = 1.0
    lambda_latency: float = 0.001       # per ms
    lambda_risk: float = 1.0


@dataclass(frozen=True)
class SelectionResult:
    selected_ids: tuple[str, ...]
    total_tokens: int
    total_utility: float
    total_cost_usd: float
    total_latency_ms: float
    total_risk: float
    objective_score: float              # higher = better (utility - weighted penalties)
    strategy: str
    inadmissible_rejected: tuple[str, ...] = ()


def net_item_value(item: CandidateItem, w: ObjectiveWeights) -> float:
    return (
        item.utility
        - w.lambda_cost * item.cost_usd
        - w.lambda_latency * item.latency_ms
        - w.lambda_risk * item.operational_risk
    )


def _filter_admissible(
    items: Sequence[CandidateItem],
) -> tuple[list[CandidateItem], tuple[str, ...]]:
    admissible = [it for it in items if it.admissible]
    rejected = tuple(it.item_id for it in items if not it.admissible)
    return admissible, rejected


def select_exact_knapsack(
    items: Sequence[CandidateItem],
    token_budget: int,
    weights: ObjectiveWeights = ObjectiveWeights(),
    max_cost_usd: float | None = None,
    max_latency_ms: float | None = None,
) -> SelectionResult:
    """Exact 0-1 / multidimensional constrained knapsack via branch-and-bound with dependencies.

    Hard constraints:
    1. Inadmissible items are never selected (privacy, entitlement, temporal validity).
    2. Admissible mandatory items MUST be included (raises ValueError if mandatory items exceed budget).
    3. Every selected item's dependencies must be selected and admissible.
    4. Hard resource budgets: tokens <= token_budget, optional max_cost_usd & max_latency_ms.
    """
    admissible, rejected = _filter_admissible(items)
    by_id = {it.item_id: it for it in admissible}

    # Filter out items with inadmissible/missing dependencies
    valid_items: list[CandidateItem] = []
    dep_rejected: list[str] = list(rejected)
    for it in admissible:
        if all(d in by_id for d in it.dependencies):
            valid_items.append(it)
        else:
            dep_rejected.append(it.item_id)
    valid_ids = {it.item_id for it in valid_items}

    # Resolve mandatory closure
    mandatory_set: set[str] = set()
    stack = [it.item_id for it in valid_items if it.mandatory]
    while stack:
        cur = stack.pop()
        if cur in mandatory_set:
            continue
        if cur not in valid_ids:
            raise ValueError(f"Mandatory item or dependency {cur!r} is inadmissible")
        mandatory_set.add(cur)
        for d in by_id[cur].dependencies:
            stack.append(d)

    mandatory_items = [by_id[mid] for mid in sorted(mandatory_set)]
    m_tok = sum(it.tokens for it in mandatory_items)
    m_cost = sum(it.cost_usd for it in mandatory_items)
    m_lat = sum(it.latency_ms for it in mandatory_items)
    if m_tok > token_budget:
        raise ValueError(f"Mandatory items require {m_tok} tokens > budget {token_budget}")
    if max_cost_usd is not None and m_cost > max_cost_usd:
        raise ValueError(f"Mandatory items exceed cost cap {max_cost_usd}")
    if max_latency_ms is not None and m_lat > max_latency_ms:
        raise ValueError(f"Mandatory items exceed latency cap {max_latency_ms}")

    optional = [it for it in valid_items if it.item_id not in mandatory_set]
    optional.sort(key=lambda it: net_item_value(it, weights) / max(1, it.tokens), reverse=True)

    # Suffix upper bound of positive net values for pruning
    pos_vals = [max(0.0, net_item_value(it, weights)) for it in optional]
    suffix_ub = [0.0] * (len(optional) + 1)
    for i in range(len(optional) - 1, -1, -1):
        suffix_ub[i] = suffix_ub[i + 1] + pos_vals[i]

    best_score = sum(net_item_value(it, weights) for it in mandatory_items)
    best_chosen: list[CandidateItem] = list(mandatory_items)

    def deps_satisfied(chosen_ids: set[str]) -> bool:
        return all(all(d in chosen_ids for d in by_id[cid].dependencies) for cid in chosen_ids)

    def dfs(idx: int, cur_tok: int, cur_cost: float, cur_lat: float, cur_score: float, chosen: list[CandidateItem]) -> None:
        nonlocal best_score, best_chosen
        if cur_score + suffix_ub[idx] <= best_score + 1e-12:
            return
        if idx == len(optional):
            cids = {c.item_id for c in chosen}
            if cur_score > best_score and deps_satisfied(cids):
                best_score = cur_score
                best_chosen = list(chosen)
            return
        it = optional[idx]
        nt = cur_tok + it.tokens
        nc = cur_cost + it.cost_usd
        nl = cur_lat + it.latency_ms
        if (
            nt <= token_budget
            and (max_cost_usd is None or nc <= max_cost_usd)
            and (max_latency_ms is None or nl <= max_latency_ms)
        ):
            chosen.append(it)
            dfs(idx + 1, nt, nc, nl, cur_score + net_item_value(it, weights), chosen)
            chosen.pop()
        dfs(idx + 1, cur_tok, cur_cost, cur_lat, cur_score, chosen)

    dfs(0, m_tok, m_cost, m_lat, best_score, list(mandatory_items))
    return _build_selection_result(best_chosen, weights, "exact_knapsack", tuple(dep_rejected))


def select_greedy_submodular(
    items: Sequence[CandidateItem],
    token_budget: int,
    weights: ObjectiveWeights = ObjectiveWeights(),
    redundancy_decay: float = 0.5,
    max_cost_usd: float | None = None,
    max_latency_ms: float | None = None,
) -> SelectionResult:
    """Cost-effective submodular greedy selection with topic diversity & dependency closure.

    When multiple candidates cover the same topic tags, marginal utility decays
    geometrically by `redundancy_decay ** count(tag)`, capturing diminishing returns
    and redundancy penalties (Nemhauser-Wolsey / Leskovec CELF style).
    """
    admissible, rejected = _filter_admissible(items)
    by_id = {it.item_id: it for it in admissible}

    selected: dict[str, CandidateItem] = {}
    tag_counts: dict[str, int] = {}
    used_tokens = 0
    used_cost = 0.0
    used_lat = 0.0

    def closure_for(item_id: str) -> list[CandidateItem] | None:
        needed: list[CandidateItem] = []
        seen: set[str] = set()
        stack = [item_id]
        while stack:
            cid = stack.pop()
            if cid in selected or cid in seen:
                continue
            if cid not in by_id:
                return None
            seen.add(cid)
            needed.append(by_id[cid])
            for d in by_id[cid].dependencies:
                stack.append(d)
        return needed

    def add_group(group: list[CandidateItem]) -> None:
        nonlocal used_tokens, used_cost, used_lat
        for it in group:
            if it.item_id not in selected:
                selected[it.item_id] = it
                used_tokens += it.tokens
                used_cost += it.cost_usd
                used_lat += it.latency_ms
                for t in it.topic_tags:
                    tag_counts[t] = tag_counts.get(t, 0) + 1

    # Mandatory items first
    for it in admissible:
        if it.mandatory:
            grp = closure_for(it.item_id)
            if grp is None:
                raise ValueError(f"Mandatory item {it.item_id!r} has inadmissible dependency")
            if used_tokens + sum(g.tokens for g in grp) > token_budget:
                raise ValueError(f"Mandatory items exceed token budget {token_budget}")
            add_group(grp)

    # Iterative marginal-gain-per-token selection
    while True:
        best_ratio = 0.0
        best_group: list[CandidateItem] | None = None
        for it in admissible:
            if it.item_id in selected:
                continue
            grp = closure_for(it.item_id)
            if not grp:
                continue
            gtok = sum(g.tokens for g in grp)
            gcost = sum(g.cost_usd for g in grp)
            glat = sum(g.latency_ms for g in grp)
            if used_tokens + gtok > token_budget:
                continue
            if max_cost_usd is not None and used_cost + gcost > max_cost_usd:
                continue
            if max_latency_ms is not None and used_lat + glat > max_latency_ms:
                continue
            marginal_val = 0.0
            local_tags = dict(tag_counts)
            for g in grp:
                if g.topic_tags:
                    avg_factor = sum(redundancy_decay ** local_tags.get(t, 0) for t in g.topic_tags) / len(g.topic_tags)
                else:
                    avg_factor = 1.0
                marginal_val += (
                    g.utility * avg_factor
                    - weights.lambda_cost * g.cost_usd
                    - weights.lambda_latency * g.latency_ms
                    - weights.lambda_risk * g.operational_risk
                )
                for t in g.topic_tags:
                    local_tags[t] = local_tags.get(t, 0) + 1
            ratio = marginal_val / max(1, gtok)
            if ratio > best_ratio:
                best_ratio = ratio
                best_group = grp
        if best_group is None:
            break
        add_group(best_group)

    return _build_selection_result(list(selected.values()), weights, "greedy_submodular", rejected)


def _build_selection_result(
    chosen: list[CandidateItem],
    w: ObjectiveWeights,
    strategy: str,
    rejected: tuple[str, ...],
) -> SelectionResult:
    ordered = sorted(chosen, key=lambda it: (not it.mandatory, it.item_id))
    return SelectionResult(
        selected_ids=tuple(it.item_id for it in ordered),
        total_tokens=sum(it.tokens for it in ordered),
        total_utility=round(sum(it.utility for it in ordered), 6),
        total_cost_usd=round(sum(it.cost_usd for it in ordered), 6),
        total_latency_ms=round(sum(it.latency_ms for it in ordered), 3),
        total_risk=round(sum(it.operational_risk for it in ordered), 6),
        objective_score=round(sum(net_item_value(it, w) for it in ordered), 6),
        strategy=strategy,
        inadmissible_rejected=rejected,
    )


def pareto_frontier(
    points: Sequence[dict[str, float]],
    maximize: Sequence[str],
    minimize: Sequence[str],
) -> list[dict[str, float]]:
    """Return non-dominated points on the multi-objective Pareto frontier."""
    frontier: list[dict[str, float]] = []
    for i, a in enumerate(points):
        dominated = False
        for j, b in enumerate(points):
            if i == j:
                continue
            ge_all = all(b[k] >= a[k] for k in maximize) and all(b[k] <= a[k] for k in minimize)
            gt_any = any(b[k] > a[k] for k in maximize) or any(b[k] < a[k] for k in minimize)
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    return frontier


# ---------------------------------------------------------------------------
# 4. Sequential Information Acquisition Policy (POMDP / Optimal Stopping)
# ---------------------------------------------------------------------------

class AcquisitionAction(str, Enum):
    RETRIEVE = "retrieve"
    REASON = "reason"
    CLARIFY = "clarify"
    ANSWER = "answer"
    ABSTAIN = "abstain"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class AcquisitionState:
    belief: dict[str, float]             # posterior over discrete answer states
    remaining_token_budget: int
    remaining_latency_ms: float
    remaining_steps: int
    has_mandatory_evidence: bool = True
    authority_verified: bool = True
    ambiguity_score: float = 0.0         # 0..1 user intent ambiguity


@dataclass(frozen=True)
class PolicyDecision:
    action: AcquisitionAction
    expected_total_loss: float
    reason: str
    evsi_retrieve: float = 0.0
    evsi_clarify: float = 0.0
    chosen_answer_state: str | None = None


class AdaptiveContextPolicy:
    """Risk-sensitive sequential information acquisition and optimal stopping policy.

    Minimises: E[TaskLoss] + lambda_cost * Cost + lambda_latency * Latency + lambda_risk * Risk
    subject to hard admissibility invariants (mandatory evidence & authority verification).
    """

    def __init__(
        self,
        loss_matrix: dict[str, dict[str, float]],
        retrieve_cost: float = 0.05,
        reason_cost: float = 0.04,
        clarify_cost: float = 0.12,
        abstain_loss: float = 0.35,
        escalate_loss: float = 0.25,
        retrieve_latency_ms: float = 180.0,
        reason_latency_ms: float = 250.0,
        weights: ObjectiveWeights = ObjectiveWeights(),
    ) -> None:
        self.loss_matrix = loss_matrix
        self.retrieve_cost = retrieve_cost
        self.reason_cost = reason_cost
        self.clarify_cost = clarify_cost
        self.abstain_loss = abstain_loss
        self.escalate_loss = escalate_loss
        self.retrieve_latency_ms = retrieve_latency_ms
        self.reason_latency_ms = reason_latency_ms
        self.weights = weights

    def decide(
        self,
        state: AcquisitionState,
        retrieve_signal_lik: dict[str, dict[str, float]] | None = None,
        clarify_signal_lik: dict[str, dict[str, float]] | None = None,
        reason_gain_estimate: float = 0.0,
    ) -> PolicyDecision:
        # Hard admissibility guard: never answer when authority cannot be verified
        if not state.authority_verified:
            if state.remaining_steps > 0 and retrieve_signal_lik is not None and state.remaining_latency_ms >= self.retrieve_latency_ms:
                return PolicyDecision(
                    AcquisitionAction.RETRIEVE,
                    self.abstain_loss,
                    "Authority unverified; acquiring governing evidence before any answer",
                )
            return PolicyDecision(
                AcquisitionAction.ABSTAIN,
                self.abstain_loss,
                "Hard admissibility gate: authority verification failed; abstaining rather than guessing",
            )

        best_ans, answer_loss = min_expected_loss(state.belief, self.loss_matrix)
        candidates: list[PolicyDecision] = []

        if state.has_mandatory_evidence:
            candidates.append(
                PolicyDecision(
                    AcquisitionAction.ANSWER,
                    answer_loss,
                    f"Optimal stopping: expected answer loss {answer_loss:.4f} beats further acquisition",
                    chosen_answer_state=best_ans,
                )
            )
        candidates.append(
            PolicyDecision(
                AcquisitionAction.ABSTAIN,
                self.abstain_loss,
                f"Abstention loss {self.abstain_loss:.4f}",
            )
        )
        candidates.append(
            PolicyDecision(
                AcquisitionAction.ESCALATE,
                self.escalate_loss,
                f"Human escalation loss {self.escalate_loss:.4f}",
            )
        )

        evsi_ret = 0.0
        evsi_clr = 0.0
        if state.remaining_steps > 0:
            if retrieve_signal_lik is not None and state.remaining_latency_ms >= self.retrieve_latency_ms and state.remaining_token_budget >= 256:
                evsi_ret = expected_value_of_sample_information(state.belief, self.loss_matrix, retrieve_signal_lik)
                ret_total = (
                    (answer_loss - evsi_ret)
                    + self.weights.lambda_cost * self.retrieve_cost
                    + self.weights.lambda_latency * self.retrieve_latency_ms
                )
                candidates.append(
                    PolicyDecision(
                        AcquisitionAction.RETRIEVE,
                        ret_total,
                        f"EVSI(retrieve)={evsi_ret:.4f} reduces total objective to {ret_total:.4f}",
                        evsi_retrieve=evsi_ret,
                    )
                )
            if clarify_signal_lik is not None and state.ambiguity_score > 0.15:
                evsi_clr = expected_value_of_sample_information(state.belief, self.loss_matrix, clarify_signal_lik)
                clr_total = (answer_loss - evsi_clr) + self.weights.lambda_cost * self.clarify_cost
                candidates.append(
                    PolicyDecision(
                        AcquisitionAction.CLARIFY,
                        clr_total,
                        f"EVSI(clarify)={evsi_clr:.4f} resolves ambiguity {state.ambiguity_score:.2f}",
                        evsi_clarify=evsi_clr,
                    )
                )
            if reason_gain_estimate > 0 and state.remaining_latency_ms >= self.reason_latency_ms:
                rea_total = (
                    max(0.0, answer_loss - reason_gain_estimate)
                    + self.weights.lambda_cost * self.reason_cost
                    + self.weights.lambda_latency * self.reason_latency_ms
                )
                candidates.append(
                    PolicyDecision(
                        AcquisitionAction.REASON,
                        rea_total,
                        f"Additional reasoning expected gain {reason_gain_estimate:.4f}",
                    )
                )

        winner = min(candidates, key=lambda d: d.expected_total_loss)
        return PolicyDecision(
            action=winner.action,
            expected_total_loss=round(winner.expected_total_loss, 6),
            reason=winner.reason,
            evsi_retrieve=round(evsi_ret, 6),
            evsi_clarify=round(evsi_clr, 6),
            chosen_answer_state=winner.chosen_answer_state,
        )
