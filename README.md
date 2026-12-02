# UNKAI

UNKAI is a protein-pair classification model for predicting whether two proteins are associated with the same enzymatic reaction.

The model uses per-residue protein embeddings, attention pooling, and a multilayer perceptron classifier. For a protein pair, each protein embedding is pooled independently, and the absolute difference between the two pooled representations is used for binary classification.

## Model overview

UNKAI currently provides two model variants:

* **Original**

  * Attention pooling
  * Pair representation: `|v1 - v2|`
  * MLP: `2560 -> 1599 -> 781 -> 117 -> 1`

* **Seen-unseen**

  * Attention pooling with attention dropout
  * Pair representation: `|v1 - v2|`
  * MLP: `2560 -> 1408 -> 640 -> 512 -> 1`
  * Designed for evaluation where one side of validation/test pairs belongs to a cluster observed during training and the other side belongs to an unseen cluster.

Pretrained model weights are distributed through Hugging Face.

## Input

UNKAI expects one per-residue embedding file for each protein.

Expected filename:

```text
<UNIPROT_ACCESSION>_embedding.npy
```

Expected array shape:

```text
(L, 2560)
```

or

```text
(1, L, 2560)
```

where `L` is the protein sequence length.

## Installation

```bash
pip install git+https://github.com/ukai3313/UNKAI.git
```

or, from a clone:

```bash
git clone https://github.com/ukai3313/UNKAI.git
cd UNKAI
pip install .
```

## Python API

Weights are downloaded from Hugging Face (`ukaikotaro/UNKAI`) on first use; pass `checkpoint="/path/to/model.pth"` to use a local file.

```python
from unkai import UNKAI

model = UNKAI.from_pretrained("seen_unseen")  # or "original"

# one pair of UniProt accessions (reads <ACC>_embedding.npy)
p = model.predict_accessions("Q6GZV6", "Q6GZN7", embeddings_dir="/path/to/embeddings")

# many pairs at once (returns a NumPy array of probabilities)
scores = model.predict_pairs(
    [("Q6GZV6", "Q6GZN7"), ("P69905", "P68871")],
    embeddings_dir="/path/to/embeddings",
    batch_size=32,
)

# embeddings already in memory: arrays or tensors of shape (L, 2560) or (1, L, 2560)
p = model.predict(embedding1, embedding2)
scores = model.predict_batch([(embedding1, embedding2), (embedding3, embedding4)])
```

Scores are probabilities that the two proteins share an enzymatic reaction. `model.label(p)` returns 1 when `p >= model.threshold` (default 0.5; set `threshold=` in `from_pretrained`).

## Command line

After installation, `unkai-predict` (or `python -m unkai.predict`) scores one pair. `--checkpoint` is optional; without it the weights are downloaded from Hugging Face.

### Original model

```bash
python -m unkai.predict \
  --model original \
  --protein1 Q6GZV6 \
  --protein2 Q6GZN7 \
  --embeddings-dir /path/to/embeddings \
  --checkpoint /path/to/original/model.pth
```

### Seen-unseen model

```bash
python -m unkai.predict \
  --model seen_unseen \
  --protein1 Q6GZV6 \
  --protein2 Q6GZN7 \
  --embeddings-dir /path/to/embeddings \
  --checkpoint /path/to/seen_unseen/model.pth
```

Example output:

```text
Protein 1   : Q6GZV6
Protein 2   : Q6GZN7
Model       : original
Probability : 0.002518
Prediction  : 0
```

`Prediction = 1` indicates that the two proteins are predicted to be associated with the same enzymatic reaction.

## Datasets

Three dataset variants are provided separately through Hugging Face:

* **original**

  * Random pair-level train/validation/test split.

* **seen_unseen**

  * Training pairs contain two proteins from training-assigned clusters.
  * Validation pairs contain one training-cluster protein and one validation-cluster protein.
  * Test pairs contain one training-cluster protein and one test-cluster protein.

* **strict**

  * Protein clusters are assigned independently to train, validation, and test.
  * Both proteins in a pair must belong to clusters assigned to the same split.
  * This prevents cluster overlap across train/validation/test.

No exact protein-pair duplicates are shared across train, validation, and test in the released datasets.

## Repository structure

```text
UNKAI/
├── src/
│   └── unkai/
│       ├── __init__.py
│       ├── api.py
│       ├── model.py
│       └── predict.py
├── tests/
├── pyproject.toml
├── requirements.txt
├── README.md
└── LICENSE
```

## Model weights

Pretrained weights:

* Hugging Face model repository: `ukaikotaro/UNKAI`
https://huggingface.co/ukaikotaro/UNKAI

## Dataset

Released datasets:

* Hugging Face dataset repository: `ukaikotaro/UNKAI-dataset`
https://huggingface.co/datasets/ukaikotaro/UNKAI-dataset

## Embeddings

UNKAI requires precomputed per-residue protein embeddings with dimensionality 2560.

* Hugging Face dataset repository: `ukaikotaro/UNKAI-embeddings`
https://huggingface.co/datasets/ukaikotaro/UNKAI-embeddings

## Citation

If you use UNKAI in your research, please cite:

> Ukai K, Fujita S, Terada T.
> **UNKAI: A Protein Functional Identity Prediction Model Based on ESM-C Latent Representations and the Attention Mechanism.**
> *Computational and Structural Biotechnology Journal*. 2026;35(1):0206.
> https://doi.org/10.34133/csbj.0206

### BibTeX

```bibtex
@article{ukai2026unkai,
  title   = {UNKAI: A Protein Functional Identity Prediction Model Based on ESM-C Latent Representations and the Attention Mechanism},
  author  = {Ukai, Kotaro and Fujita, Suguru and Terada, Tohru},
  journal = {Computational and Structural Biotechnology Journal},
  volume  = {35},
  number  = {1},
  year    = {2026},
  doi     = {10.34133/csbj.0206},
  url     = {https://doi.org/10.34133/csbj.0206}
}
## License

* The source code in this repository is licensed under the MIT License.

