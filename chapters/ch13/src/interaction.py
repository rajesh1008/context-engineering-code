"""Human-AI Interaction, Ambiguity Detection, and Cost-Sensitive Context Elicitation.

Covers:
- User intent modelling and referential / temporal / scope ambiguity detection.
- Cost-sensitive clarification policy comparing:
  1. Automatic inference (act directly),
  2. Targeted free-text clarification,
  3. Multiple-choice clarification (lower human cognitive load),
  4. Abstention, and
  5. Human escalation,
  across tasks with different error consequences (low/medium/high/irreversible).
- Conversational repair, user correction capture, and preference negotiation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence


class ConsequenceTier(str, Enum):
    LOW = "low"                  # informational lookup; error loss ~ 1
    MEDIUM = "medium"            # draft recommendation; error loss ~ 10
    HIGH = "high"                # coverage determination; error loss ~ 60
    IRREVERSIBLE = "irreversible"  # wire payout / policy cancellation; error loss ~ 250


_ERROR_LOSS = {
    ConsequenceTier.LOW: 1.0,
    ConsequenceTier.MEDIUM: 10.0,
    ConsequenceTier.HIGH: 60.0,
    ConsequenceTier.IRREVERSIBLE: 250.0,
}


class InteractionStrategy(str, Enum):
    AUTO_INFER = "auto_infer"
    MULTIPLE_CHOICE_CLARIFY = "multiple_choice_clarify"
    TARGETED_CLARIFY = "targeted_clarify"
    ABSTAIN = "abstain"
    ESCALATE_HUMAN = "escalate_human"


@dataclass(frozen=True)
class AmbiguityAnalysis:
    referential_ambiguity: bool
    missing_jurisdiction: bool
    missing_loss_date: bool
    ambiguous_terms: tuple[str, ...]
    ambiguity_score: float       # 0..1
    candidate_interpretations: tuple[str, ...]


@dataclass(frozen=True)
class ElicitationDecision:
    strategy: InteractionStrategy
    expected_loss: float
    prompt_to_user: str
    choices: tuple[str, ...] = ()
    confidence_disclosure: str = ""
    cognitive_load_score: float = 0.0


def analyse_ambiguity(
    utterance: str,
    known_slots: dict[str, str] | None = None,
    candidate_interpretations: Sequence[str] = (),
) -> AmbiguityAnalysis:
    """Detect referential, temporal, and jurisdictional ambiguity in a user utterance."""
    slots = known_slots or {}
    lower = utterance.lower()
    pronouns = re.findall(r"\b(it|that|this|they|them|the same one|that policy|the old one)\b", lower)
    referential = bool(pronouns) and "policy_id" not in slots
    has_state = bool(re.search(r"\b(wi|ia|mn|il|wisconsin|iowa|minnesota|illinois)\b", lower)) or bool(slots.get("jurisdiction"))
    has_date = bool(re.search(r"\b20\d{2}[-/]\d{2}(?:[-/]\d{2})?\b", lower)) or bool(slots.get("loss_date"))
    ambig_terms = tuple(sorted(set(pronouns)))

    score = 0.0
    if referential:
        score += 0.35
    if not has_state:
        score += 0.25
    if not has_date:
        score += 0.25
    if len(candidate_interpretations) >= 2:
        score += 0.15
    score = min(1.0, round(score, 3))

    return AmbiguityAnalysis(
        referential_ambiguity=referential,
        missing_jurisdiction=not has_state,
        missing_loss_date=not has_date,
        ambiguous_terms=ambig_terms,
        ambiguity_score=score,
        candidate_interpretations=tuple(candidate_interpretations),
    )


def choose_elicitation_strategy(
    analysis: AmbiguityAnalysis,
    consequence: ConsequenceTier,
    *,
    p_correct_if_inferred: float,
    human_clarification_cost: float = 1.5,
    escalation_cost: float = 18.0,
    abstain_cost: float = 25.0,
    allow_user_interaction: bool = True,
) -> ElicitationDecision:
    """Select optimal interaction strategy by minimising expected decision loss + human cognitive load."""
    err_loss = _ERROR_LOSS[consequence]
    exp_auto = (1.0 - p_correct_if_inferred) * err_loss

    options: list[ElicitationDecision] = [
        ElicitationDecision(
            strategy=InteractionStrategy.AUTO_INFER,
            expected_loss=round(exp_auto, 4),
            prompt_to_user="",
            confidence_disclosure=f"Estimated confidence {p_correct_if_inferred:.0%} under {consequence.value}-consequence tier.",
            cognitive_load_score=0.0,
        ),
        ElicitationDecision(
            strategy=InteractionStrategy.ABSTAIN,
            expected_loss=round(abstain_cost, 4),
            prompt_to_user="Insufficient disambiguating context to provide an authoritative determination.",
            confidence_disclosure="Abstained due to high residual uncertainty.",
            cognitive_load_score=0.2,
        ),
        ElicitationDecision(
            strategy=InteractionStrategy.ESCALATE_HUMAN,
            expected_loss=round(escalation_cost, 4),
            prompt_to_user="Escalating to a licensed senior adjuster for authoritative review.",
            confidence_disclosure="Escalated because error consequence exceeds automated threshold.",
            cognitive_load_score=0.4,
        ),
    ]

    if allow_user_interaction and analysis.ambiguity_score > 0.10:
        # Multiple-choice clarification has lower cognitive load when discrete candidates exist
        if 2 <= len(analysis.candidate_interpretations) <= 4:
            residual_err = 0.04 * err_loss
            mc_loss = residual_err + human_clarification_cost
            options.append(
                ElicitationDecision(
                    strategy=InteractionStrategy.MULTIPLE_CHOICE_CLARIFY,
                    expected_loss=round(mc_loss, 4),
                    prompt_to_user="Please select which case applies so I can load the exact governing endorsement:",
                    choices=analysis.candidate_interpretations,
                    confidence_disclosure="Clarifying before determination to avoid applying the wrong jurisdiction or edition.",
                    cognitive_load_score=0.35,
                )
            )
        # Targeted single-slot clarification
        missing = []
        if analysis.missing_jurisdiction:
            missing.append("property state (e.g. WI or IA)")
        if analysis.missing_loss_date:
            missing.append("date of loss (YYYY-MM-DD)")
        if analysis.referential_ambiguity:
            missing.append("policy or claim identifier")
        residual_err_t = 0.05 * err_loss
        t_loss = residual_err_t + human_clarification_cost * 1.4
        options.append(
            ElicitationDecision(
                strategy=InteractionStrategy.TARGETED_CLARIFY,
                expected_loss=round(t_loss, 4),
                prompt_to_user=f"To verify the governing coverage terms, please confirm: {', '.join(missing) or 'the intended scope'}.",
                confidence_disclosure="Targeted single-turn clarification.",
                cognitive_load_score=0.55,
            )
        )

    return min(options, key=lambda d: d.expected_loss)


@dataclass
class ConversationalState:
    """Tracks shared grounding, user corrections, and conversational repair across turns."""

    slots: dict[str, str] = field(default_factory=dict)
    corrections: list[dict[str, str]] = field(default_factory=list)
    preferences: dict[str, str] = field(default_factory=dict)

    def apply_correction(self, slot: str, old_value: str, new_value: str, turn_id: int) -> None:
        self.slots[slot] = new_value
        self.corrections.append({
            "slot": slot,
            "old": old_value,
            "new": new_value,
            "turn_id": str(turn_id),
        })
