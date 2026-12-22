# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Command-line options."""
import argparse


def parse_size(value):
    return None if value == "all" else int(value)


def build_parser():
    parser = argparse.ArgumentParser(description="Arabizi or Not? Language identification experiment")
    parser.add_argument("--data", default="data/messages.csv")
    parser.add_argument("--output", default="results")
    parser.add_argument("--models", nargs="+", default=["majority", "script_rule", "naive_bayes", "char_cnn"])
    parser.add_argument("--mixed-sizes", nargs="+", type=parse_size, default=[15, 30, 60, None])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--writer-cap", type=int, default=None, help="keep at most this many messages per writer")
    parser.add_argument("--demo-models", action="store_true", help="also train and save the two demo CNNs")
    return parser
