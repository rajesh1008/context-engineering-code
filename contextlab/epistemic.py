"""Epistemic Context and Provenance-Aware Uncertainty Propagation.

Explicitly distinguishes:
- Facts, observations, policies, inferences, hypotheses, assumptions, decisions.
- Independent corroboration vs correlated / circular agent echo chambers.
- Absence of evidence vs negative evidence (explicit disconfirmation).
- Contradiction detection, belief revision, and calibrated abstention triggers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from contextlab.ir import EpistemicStatus


@dataclass(frozen=True)
class EpistemicClaim:
    claim_id: str
    proposition: str
    polarity: int                     # +1 supports proposition, -1 refutes (negative evidence)
    status: EpistemicStatus
    confidence: float                 # 0..1
    source_id: str
    lineage_root: str                 # root independent source; repeated echoes share this root
    source_reliability: float = 0.85  # calibrated source reliability in (0, 1)
    derived_from: tuple[str, ...] = ()


@dataclass(frozen=True)
class BeliefSummary:
    proposition: str
    posterior_probability: float
    independent_support_count: int
    independent_refute_count: int
    correlated_echoes_ignored: int
    has_contradiction: bool
    negative_evidence_present: bool
    recommended_action: str           # ASSERT | QUALIFY | RETRIEVE_MORE | ABSTAIN
    epistemic_ceiling: EpistemicStatus
    explanation: str


_STATUS_WEIGHT = {
    EpistemicStatus.AUTHORITATIVE_POLICY: 1.00,
    EpistemicStatus.VERIFIED_FACT: 0.95,
    EpistemicStatus.OBSERVATION: 0.80,
    EpistemicStatus.DECISION: 0.85,
    EpistemicStatus.INFERENCE: 0.60,
    EpistemicStatus.HYPOTHESIS: 0.35,
    EpistemicStatus.ASSUMPTION: 0.25,
    EpistemicStatus.UNVERIFIED_CLAIM: 0.15,
}


def propagate_belief(
    proposition: str,
    claims: Sequence[EpistemicClaim],
    *,
    prior: float = 0.50,
    assert_threshold: float = 0.85,
    contradiction_margin: float = 0.30,
) -> BeliefSummary:
    """Combine epistemic claims using provenance-aware log-odds pooling.

    Key invariant: Multiple agents repeating the same unsupported assertion share
    the same `lineage_root`. We deduplicate by `(lineage_root, polarity)` keeping
    only the strongest evidence per independent lineage, preventing circular
    corroboration from inflating confidence. Furthermore, a pool consisting solely
    of hypotheses or assumptions can NEVER upgrade its `epistemic_ceiling` to a
    verified fact or authoritative policy.
    """
    relevant = [c for c in claims if c.proposition == proposition]
    if not relevant:
        return BeliefSummary(
            proposition=proposition,
            posterior_probability=prior,
            independent_support_count=0,
            independent_refute_count=0,
            correlated_echoes_ignored=0,
            has_contradiction=False,
            negative_evidence_present=False,
            recommended_action="ABSTAIN",
            epistemic_ceiling=EpistemicStatus.UNVERIFIED_CLAIM,
            explanation="Absence of evidence (no claims observed); abstaining rather than treating absence as refutation.",
        )

    # Deduplicate correlated echoes by (lineage_root, polarity)
    by_root: dict[tuple[str, int], EpistemicClaim] = {}
    echoes_ignored = 0
    for c in relevant:
        key = (c.lineage_root, c.polarity)
        eff = c.confidence * c.source_reliability * _STATUS_WEIGHT[c.status]
        if key not in by_root:
            by_root[key] = c
        else:
            echoes_ignored += 1
            prev = by_root[key]
            prev_eff = prev.confidence * prev.source_reliability * _STATUS_WEIGHT[prev.status]
            if eff > prev_eff:
                by_root[key] = c

    indep = list(by_root.values())
    support = [c for c in indep if c.polarity > 0]
    refute = [c for c in indep if c.polarity < 0]

    # Log-odds Bayesian pooling over independent lineages
    p0 = min(max(prior, 1e-4), 1.0 - 1e-4)
    log_odds = math.log(p0 / (1.0 - p0))
    for c in indep:
        strength = min(max(c.confidence * c.source_reliability * _STATUS_WEIGHT[c.status], 0.05), 0.96)
        lr = strength / (1.0 - strength)
        log_odds += math.log(lr) if c.polarity > 0 else -math.log(lr)

    posterior = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, log_odds))))

    # Contradiction exists when independent high-weight sources both support and refute
    max_sup = max((c.confidence * _STATUS_WEIGHT[c.status] for c in support), default=0.0)
    max_ref = max((c.confidence * _STATUS_WEIGHT[c.status] for c in refute), default=0.0)
    has_contradiction = bool(support and refute and min(max_sup, max_ref) >= contradiction_margin)

    # Epistemic ceiling: output cannot outrank the strongest supporting evidence class
    rank_order = [
        EpistemicStatus.AUTHORITATIVE_POLICY,
        EpistemicStatus.VERIFIED_FACT,
        EpistemicStatus.DECISION,
        EpistemicStatus.OBSERVATION,
        EpistemicStatus.INFERENCE,
        EpistemicStatus.HYPOTHESIS,
        EpistemicStatus.ASSUMPTION,
        EpistemicStatus.UNVERIFIED_CLAIM,
    ]
    ceiling = min((c.status for c in indep), key=lambda s: rank_order.index(s))

    if has_contradiction:
        action = "RETRIEVE_MORE"
        expl = (
            f"Contradiction between {len(support)} independent supporting and {len(refute)} "
            f"refuting lineages ({echoes_ignored} correlated echoes suppressed)."
        )
    elif ceiling in (EpistemicStatus.HYPOTHESIS, EpistemicStatus.ASSUMPTION, EpistemicStatus.UNVERIFIED_CLAIM):
        action = "RETRIEVE_MORE" if posterior >= 0.5 else "ABSTAIN"
        expl = (
            f"Only {ceiling.value} evidence present ({echoes_ignored} echoes ignored); "
            "cannot promote hypothesis to authoritative fact."
        )
    elif posterior >= assert_threshold:
        action = "ASSERT"
        expl = f"Posterior {posterior:.3f} supported by {len(support)} independent source(s) (ceiling={ceiling.value})."
    elif posterior <= (1.0 - assert_threshold):
        action = "ABSTAIN"
        expl = f"Negative evidence drives posterior to {posterior:.3f}; claim refuted."
    else:
        action = "QUALIFY"
        expl = f"Moderate posterior {posterior:.3f}; qualify uncertainty or gather additional evidence."

    return BeliefSummary(
        proposition=proposition,
        posterior_probability=round(posterior, 4),
        independent_support_count=len(support),
        independent_refute_count=len(refute),
        correlated_echoes_ignored=echoes_ignored,
        has_contradiction=has_contradiction,
        negative_evidence_present=len(refute) > 0,
        recommended_action=action,
        epistemic_ceiling=ceiling,
        explanation=expl,
    )
