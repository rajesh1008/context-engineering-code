# contextlab.empirical

Real-model experiment track for the handbook. Standard library only.

- `manifest.py`: `ExperimentManifest`, `ModelTarget`, `load_manifest` (refuses alias identifiers).
- `adapters.py`: `OpenAICompatibleChat` (hosted APIs, vLLM, SGLang, llama.cpp server, Ollama),
  `AnthropicMessages`, `ReplayAdapter`; typed `ContextOverflow`, `AdapterError`.
- `runner.py`: `run_trials` writes one JSON line per call; `summarise` reads only that file.
- `stats.py`: `wilson`, `newcombe_diff`, `mcnemar_exact`, `n_for_halfwidth`, `n_two_proportions`, `holm`.

Measured results exist only in run directories you create. Nothing here has been
run against a live model by the maintainers of this repository.
