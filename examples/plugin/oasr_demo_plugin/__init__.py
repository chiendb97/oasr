# Copyright 2024 OASR Authors
# SPDX-License-Identifier: Apache-2.0
"""A template plugin: one module per OASR extension axis.

Nothing is imported here on purpose.  OASR imports each module from its own
entry-point group, when that axis is first used, so a plugin's tokenizer does
not pull in its decode strategy.
"""
