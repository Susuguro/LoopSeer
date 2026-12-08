from __future__ import annotations

from .ar_decode import InklingARDecodeMixin
from .core import InklingCoreMixin, _pad16
from .layer_ops import InklingLayerOpsMixin
from .mtp import InklingMTPMixin
from .pass_exec import InklingPassExecMixin


class Inkling2GraphedEngine(
    InklingARDecodeMixin,
    InklingMTPMixin,
    InklingPassExecMixin,
    InklingLayerOpsMixin,
    InklingCoreMixin,
):
    """Static-memory CUDA-Graphed Looped MoE engine for Inkling 2 Mini and TML-varloop checkpoints."""


__all__ = ["Inkling2GraphedEngine", "_pad16"]
