import argparse

from forestsize.inference import ModelTraining


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--n-train", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=1)

    args = parser.parse_args()

    ModelTraining(
        n_train=args.n_train,
        n_workers=args.n_workers,
        batch_size=args.batch_size,
        prefetch_factor=args.prefetch_factor
    )


if __name__ == "__main__":
    main()