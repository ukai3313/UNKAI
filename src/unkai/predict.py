import argparse

from .api import UNKAI, VARIANTS, build_model, load_embedding  # noqa: F401  (re-exported)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run UNKAI inference for a protein pair."
    )

    parser.add_argument(
        "--model",
        choices=list(VARIANTS),
        required=True,
        help="UNKAI model variant.",
    )

    parser.add_argument(
        "--protein1",
        required=True,
        help="UniProt accession of protein 1.",
    )

    parser.add_argument(
        "--protein2",
        required=True,
        help="UniProt accession of protein 2.",
    )

    parser.add_argument(
        "--embeddings-dir",
        required=True,
        help="Directory containing *_embedding.npy files.",
    )

    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to model checkpoint (.pth). Default: download from Hugging Face.",
    )

    parser.add_argument(
        "--device",
        default=None,
        choices=["cpu", "cuda"],
        help="Inference device. Default: CUDA if available, otherwise CPU.",
    )

    args = parser.parse_args(argv)

    model = UNKAI.from_pretrained(args.model, checkpoint=args.checkpoint, device=args.device)
    probability = model.predict_accessions(args.protein1, args.protein2, args.embeddings_dir)
    prediction = model.label(probability)

    print(f"Protein 1   : {args.protein1}")
    print(f"Protein 2   : {args.protein2}")
    print(f"Model       : {args.model}")
    print(f"Probability : {probability:.6f}")
    print(f"Prediction  : {prediction}")


if __name__ == "__main__":
    main()
