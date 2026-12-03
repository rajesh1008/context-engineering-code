"""contextlab.errors: typed failures shared across the library (Chapter 4 onwards).

`ContextOverflow` subclasses ValueError so that older callers that caught
ValueError keep working, while new code can catch overflow alone and let every
other defect surface.
"""
from __future__ import annotations


class ContextOverflow(ValueError):
    """A rendered prompt was larger than the target model accepts.

    attempted_tokens is the measured length of the serialised prompt that was
    refused, not the padding target that produced it.
    """

    def __init__(self, attempted_tokens: int, window: int, model: str = "") -> None:
        self.attempted_tokens = int(attempted_tokens)
        self.window = int(window)
        self.model = model
        super().__init__(f"prompt {self.attempted_tokens:,} tokens exceeds "
                         f"{model or 'model'} window {self.window:,}")
