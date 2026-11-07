import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(prog="pumice")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profile", help="instantiate a preset and run one forward+backward pass")

    args, rest = parser.parse_known_args()

    if args.cmd == "profile":
        from pumice.profile import main as profile_main

        sys.argv = ["pumice profile", *rest]
        profile_main()
