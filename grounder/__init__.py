# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ContAff authors
"""ContAff recursive contact grounding."""

from .model import GrounderConfig, RecursiveContactGrounder
from .interface import binding_inputs, dino_patch_tokens

__all__ = ["GrounderConfig", "RecursiveContactGrounder", "binding_inputs", "dino_patch_tokens"]
