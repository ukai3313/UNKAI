"""UNKAI: protein-pair prediction of shared enzymatic reactions."""

from .api import UNKAI, download_checkpoint, load_embedding
from .model import OriginalUNKAI, SeenUnseenUNKAI

__version__ = "0.1.0"

__all__ = [
    "UNKAI",
    "OriginalUNKAI",
    "SeenUnseenUNKAI",
    "download_checkpoint",
    "load_embedding",
    "__version__",
]
