"""contextlab.empirical: the real-model experiment track.

The teaching labs run on deterministic stand-ins. This package runs the same
experiments against real hosted or locally served models and records what
actually happened: pinned model identifiers, repeated trials, provider-reported
token usage, latency and cost, with uncertainty intervals.

The package itself ships no measured results. A run writes its own records
under a run directory named by the manifest hash; only those records are
evidence about a model. The Chapter 4 runs executed for C070R009 are kept,
with their manifests, under ch04/runs/ and summarised in ch04/runs/MEASURED.md.
"""
from .manifest import ExperimentManifest, load_manifest
from .adapters import Completion, OpenAICompatibleChat, AnthropicMessages, ReplayAdapter
from .stats import wilson, newcombe_diff, mcnemar_exact, n_for_halfwidth, n_two_proportions, holm
from .runner import run_trials, summarise, load_calls, paired_discordance, usage_totals

__all__ = ["ExperimentManifest", "load_manifest", "Completion", "OpenAICompatibleChat",
           "AnthropicMessages", "ReplayAdapter", "wilson", "newcombe_diff", "mcnemar_exact",
           "n_for_halfwidth", "n_two_proportions", "holm", "run_trials", "summarise",
           "load_calls", "paired_discordance", "usage_totals"]
