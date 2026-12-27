# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A tokenizer, selected by a checkpoint whose `TokenizerSpec.kind` names it."""

from oasr.tokenizers import TokenizerSpec, register_tokenizer


class DemoTokenizer:
    """Replace with an `oasr.tokenizers.Tokenizer`: ids to text, and back."""

    def __init__(self, spec: TokenizerSpec) -> None:
        self.spec = spec


register_tokenizer("demo_tokenizer", DemoTokenizer)
