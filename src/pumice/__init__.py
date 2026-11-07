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
    sub.add_parser("gguf-setup", help="clone + build llama.cpp at a pinned version")
    sub.add_parser("gguf", help="convert an HF pretrained/ dir to GGUF (optionally quantized)")
    sub.add_parser("ollama", help="side-load a GGUF into Ollama")

    args, rest = parser.parse_known_args()

    def _dispatch(name: str, main_fn) -> None:
        sys.argv = [f"pumice {name}", *rest]
        main_fn()

    if args.cmd == "profile":
        from pumice.profile import main as profile_main

        _dispatch("profile", profile_main)
    elif args.cmd == "data":
        from pumice.data import main as data_main

        _dispatch("data", data_main)
    elif args.cmd == "train":
        from pumice.train import main as train_main

        _dispatch("train", train_main)
    elif args.cmd == "estimate":
        from pumice.estimate import main as estimate_main

        _dispatch("estimate", estimate_main)
    elif args.cmd == "export":
        from pumice.export import main as export_main

        _dispatch("export", export_main)
    elif args.cmd == "gguf-setup":
        from pumice.gguf_setup import main as gguf_setup_main

        _dispatch("gguf-setup", gguf_setup_main)
    elif args.cmd == "gguf":
        from pumice.gguf import main as gguf_main

        _dispatch("gguf", gguf_main)
    elif args.cmd == "ollama":
        from pumice.ollama import main as ollama_main

        _dispatch("ollama", ollama_main)
