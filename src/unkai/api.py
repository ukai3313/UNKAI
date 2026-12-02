"""Python API for UNKAI inference.

Example
-------
>>> from unkai import UNKAI
>>> model = UNKAI.from_pretrained("seen_unseen")
>>> model.predict_accessions("Q6GZV6", "Q6GZN7", embeddings_dir="embeddings/")
0.0025...
"""

import os

import numpy as np
import torch

from .model import OriginalUNKAI, SeenUnseenUNKAI

HF_REPO_ID = "ukaikotaro/UNKAI"
VARIANTS = ("original", "seen_unseen")


def build_model(variant):
    """Return an untrained UNKAI network for ``variant``."""
    if variant == "original":
        return OriginalUNKAI()
    if variant == "seen_unseen":
        return SeenUnseenUNKAI()
    raise ValueError(f"Unknown model: {variant!r}. Choose from {VARIANTS}.")


def download_checkpoint(variant, revision=None, cache_dir=None):
    """Download ``<variant>/model.pth`` from the Hugging Face model repository."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown model: {variant!r}. Choose from {VARIANTS}.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "huggingface_hub is required to download weights; "
            "install it or pass checkpoint=<path>."
        ) from exc
    return hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=f"{variant}/model.pth",
        revision=revision,
        cache_dir=cache_dir,
    )


def embedding_path(accession, embeddings_dir):
    """Path of the per-residue embedding file for ``accession``."""
    return os.path.join(embeddings_dir, f"{accession}_embedding.npy")


def load_embedding(source):
    """Load an embedding as a float32 array of shape (L, D).

    ``source`` is a path to a ``.npy`` file, a NumPy array or a torch tensor of
    shape (L, D) or (1, L, D).
    """
    if isinstance(source, (str, os.PathLike)):
        if not os.path.exists(source):
            raise FileNotFoundError(f"Embedding not found: {source}")
        arr = np.load(source)
    elif isinstance(source, torch.Tensor):
        arr = source.detach().cpu().numpy()
    else:
        arr = np.asarray(source)

    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected embedding shape (L, D) or (1, L, D), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _pad(arrays):
    """Stack variable-length (L, D) arrays into a padded batch and mask."""
    max_len = max(a.shape[0] for a in arrays)
    dim = arrays[0].shape[1]
    batch = np.zeros((len(arrays), max_len, dim), dtype=np.float32)
    mask = np.zeros((len(arrays), max_len), dtype=bool)
    for i, a in enumerate(arrays):
        if a.shape[1] != dim:
            raise ValueError(f"Embedding dimensions differ: {a.shape[1]} vs {dim}")
        batch[i, : a.shape[0]] = a
        mask[i, : a.shape[0]] = True
    return torch.from_numpy(batch), torch.from_numpy(mask)


class UNKAI:
    """A loaded UNKAI model ready for inference.

    Scores are probabilities in [0, 1] that the two proteins are associated
    with the same enzymatic reaction. ``threshold`` (default 0.5) is used only
    by the ``*_label`` helpers.
    """

    def __init__(self, network, variant, device=None, threshold=0.5):
        self.variant = variant
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.network = network.to(self.device).eval()
        self.threshold = threshold

    @classmethod
    def from_pretrained(cls, variant="seen_unseen", checkpoint=None, device=None,
                        threshold=0.5, revision=None, cache_dir=None):
        """Load released weights.

        ``checkpoint`` is a local ``.pth`` path; if omitted, the weights for
        ``variant`` are downloaded from Hugging Face (``ukaikotaro/UNKAI``).
        """
        network = build_model(variant)
        if checkpoint is None:
            checkpoint = download_checkpoint(variant, revision=revision, cache_dir=cache_dir)
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        network.load_state_dict(state_dict, strict=True)
        return cls(network, variant, device=device, threshold=threshold)

    def _scores(self, batch1, mask1, batch2, mask2):
        with torch.inference_mode():
            out = self.network(
                batch1.to(self.device), batch2.to(self.device),
                mask1.to(self.device), mask2.to(self.device),
            )
            if self.variant != "original":  # original ends with a Sigmoid layer
                out = torch.sigmoid(out)
        return out.float().cpu().numpy()

    def predict(self, embedding1, embedding2):
        """Score one pair. Each embedding is a path, array or tensor of shape (L, D)."""
        return float(self.predict_batch([(embedding1, embedding2)])[0])

    def predict_batch(self, pairs, batch_size=32):
        """Score a list of ``(embedding1, embedding2)`` pairs; returns a NumPy array."""
        pairs = list(pairs)
        scores = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            left = [load_embedding(a) for a, _ in chunk]
            right = [load_embedding(b) for _, b in chunk]
            b1, m1 = _pad(left)
            b2, m2 = _pad(right)
            scores[start:start + len(chunk)] = self._scores(b1, m1, b2, m2)
        return scores

    def predict_accessions(self, accession1, accession2, embeddings_dir):
        """Score one pair of UniProt accessions using ``<acc>_embedding.npy`` files."""
        return float(self.predict_pairs([(accession1, accession2)], embeddings_dir)[0])

    def predict_pairs(self, pairs, embeddings_dir, batch_size=32):
        """Score a list of ``(accession1, accession2)`` pairs; returns a NumPy array.

        Embeddings are read per batch, so memory use does not grow with the
        number of pairs.
        """
        pairs = list(pairs)
        scores = np.empty(len(pairs), dtype=np.float32)
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start:start + batch_size]
            cache = {}
            for acc in {a for pair in chunk for a in pair}:
                cache[acc] = load_embedding(embedding_path(acc, embeddings_dir))
            scores[start:start + len(chunk)] = self.predict_batch(
                [(cache[a], cache[b]) for a, b in chunk], batch_size=batch_size
            )
        return scores

    def label(self, score):
        """1 if ``score`` >= ``threshold`` else 0."""
        return int(score >= self.threshold)
