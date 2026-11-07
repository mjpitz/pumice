import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="pumice")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile", help="instantiate a preset and run one forward+backward pass")
    sub.add_parser("data", help="stream + tokenize + pack a few blocks as a smoke test")
    sub.add_parser("train", help="run the pretraining loop")
    sub.add_parser("estimate", help="project cost of a training run")
    sub.add_parser("export", help="turn a training checkpoint into an HF pretrained/ dir")

    args, rest = parser.parse_known_args()

    if args.cmd == "profile":
        from pumice.profile import main as profile_main

        sys.argv = ["pumice profile", *rest]
        profile_main()
    elif args.cmd == "data":
        from pumice.data import main as data_main

        sys.argv = ["pumice data", *rest]
        data_main()
    elif args.cmd == "train":
        from pumice.train import main as train_main

        sys.argv = ["pumice train", *rest]
        train_main()
    elif args.cmd == "estimate":
        from pumice.estimate import main as estimate_main

        sys.argv = ["pumice estimate", *rest]
        estimate_main()
    elif args.cmd == "export":
        from pumice.export import main as export_main

        sys.argv = ["pumice export", *rest]
        export_main()
