# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
from arabizi.cli import build_parser
from arabizi.experiment import Experiment
from arabizi.summary import Summary


def main():
    args = build_parser().parse_args()
    experiment = Experiment(args.data, args.output, seeds=args.seeds, folds=args.folds, mixed_sizes=args.mixed_sizes, models=args.models, epochs=args.epochs,  writer_cap=args.writer_cap)
    Summary(experiment.run()).write(args.output)
    if args.demo_models:
        experiment.train_demo_models()


if __name__ == "__main__":
    main()