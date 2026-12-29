import argparse

from forestsize.inference import ModelTraining
from forestsize.parameters import MASTER_SEED


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--n-train", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--profile-every", type=int, default=100)
    
    args = parser.parse_args()

    ModelTraining(
        n_train=args.n_train,
        n_workers=args.n_workers,
        batch_size=args.batch_size,
        prefetch_factor=args.prefetch_factor,
        output_dir=args.output_dir,
        master_seed=args.master_seed,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        profile_every=args.profile_every
    )


if __name__ == "__main__":
    main()