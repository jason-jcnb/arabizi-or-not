# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""The full experiment: leave-writers-out cross-validation, with and without splicing, over seeds."""
import csv
import os
import random
import time

import torch

from .augment import SpliceAugmentation
from .data import LABELS, WriterSplitter, load_messages
from .evaluator import Evaluator
from .models import CNNModel, MajorityModel, NaiveBayesModel, ScriptRuleModel


class Experiment:
    """Runs every configuration and keeps one result dictionary per (model, Mixed size, splicing, seed)."""

    def __init__(self, data_path, output_dir, seeds=(0, 1, 2), folds=5, mixed_sizes=(15, 30, 60, None),
                 models=("majority", "script_rule", "naive_bayes", "char_cnn"), epochs=40,
                 validation_writers=2, seam_samples=100, writer_cap=None):
        self.__messages = self.__cap_writers(load_messages(data_path), writer_cap)
        self.__splitter = WriterSplitter(self.__messages)
        self.__output_dir = output_dir
        self.__seeds = list(seeds)
        self.__folds = folds
        self.__mixed_sizes = list(mixed_sizes)
        self.__model_names = list(models)
        self.__epochs = epochs
        self.__validation_writers = validation_writers
        self.__seam_samples = seam_samples
        self.__evaluator = Evaluator()
        self.__results = []
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

    @property
    def results(self):
        return list(self.__results)

    def describe_data(self):
        counts = {label: 0 for label in LABELS}
        for message in self.__messages:
            counts[message.label] += 1
        return {"messages": len(self.__messages), "writers": len(self.__splitter.writers), "per_class": counts}

    def run(self):
        print(self.describe_data())
        for model_name in self.__model_names:
            learns = model_name in ("naive_bayes", "char_cnn")
            sizes = self.__mixed_sizes if learns else [None]
            for size in sizes:
                for spliced in ([False, True] if learns else [False]):
                    for seed in self.__seeds:
                        self.__run_one(model_name, size, spliced, seed)
                        self.save_results()
        return self.results

    def __run_one(self, model_name, size, spliced, seed):
        start = time.time()
        true_labels, predicted_labels = [], []
        seam = {"arabizi": [], "english": [], "french": []}
        for fold, (train, test) in enumerate(self.__splitter.folds(self.__folds, seed)):
            train = self.__cap_mixed(train, size, seed)
            train, val = self.__splitter.split_off(train, self.__validation_writers, seed + fold)
            if model_name != "char_cnn":
                train = train + val
            if spliced:
                train = train + SpliceAugmentation(seed * 100 + fold).augment(train)
            model = self.__build(model_name, seed)
            model.fit(train, val)
            true_labels += [message.label for message in test]
            predicted_labels += model.predict([message.clean for message in test])
            for language, texts in self.__seam_controls(test, seed * 100 + fold).items():
                seam[language] += model.predict(texts)
        scores = self.__evaluator.evaluate(true_labels, predicted_labels)
        confusion = scores.pop("confusion")
        result = {"model": model_name, "mixed_size": "all" if size is None else size, "spliced": spliced,
                  "seed": seed, **scores}
        for language, predictions in seam.items():
            result[f"seam_mixed_rate_{language}"] = sum(p == "mixed" for p in predictions) / max(1, len(predictions))
        self.__results.append(result)
        if seed == self.__seeds[0] and size is None:
            torch.save(confusion, os.path.join(self.__output_dir, f"confusion_{model_name}_splice{int(spliced)}.pt"))
        print(f"{model_name:12} mixed={str(result['mixed_size']):>4} splice={spliced!s:5} seed={seed} "
              f"Mixed F1={result['f1_mixed']:.3f} macro F1={result['macro_f1']:.3f} ({time.time() - start:.0f}s)")

    def __build(self, model_name, seed):
        if model_name == "majority":
            return MajorityModel()
        if model_name == "script_rule":
            return ScriptRuleModel()
        if model_name == "naive_bayes":
            return NaiveBayesModel()
        checkpoint = os.path.join(self.__output_dir, "checkpoints", "best_fold.pt")
        return CNNModel(self.__evaluator, checkpoint, seed=seed, epochs=self.__epochs)

    @staticmethod
    def __cap_writers(messages, writer_cap):
        """Optional robustness check: keeps at most writer_cap messages per writer."""
        if writer_cap is None:
            return messages
        by_writer = {}
        for message in messages:
            by_writer.setdefault(message.writer, []).append(message)
        rng, kept = random.Random(0), []
        for writer in sorted(by_writer):
            group = by_writer[writer]
            kept += rng.sample(group, writer_cap) if len(group) > writer_cap else group
        return kept

    @staticmethod
    def __cap_mixed(messages, size, seed):
        mixed = [m for m in messages if m.label == "mixed"]
        if size is not None and size < len(mixed):
            mixed = random.Random(seed).sample(mixed, size)
        return [m for m in messages if m.label != "mixed"] + mixed

    def __seam_controls(self, test_messages, seed):
        """Seam test: splices two messages of the same language.

        A model that answers Mixed has learned the join itself, not the change of language.
        """
        rng, splicer = random.Random(seed), SpliceAugmentation(seed)
        controls = {}
        for language in ("arabizi", "english", "french"):
            texts = [m.clean for m in test_messages if m.label == language]
            if len(texts) < 2:
                controls[language] = []
                continue
            count = max(1, self.__seam_samples // self.__folds)
            controls[language] = [splicer.splice(*rng.sample(texts, 2)) for _ in range(count)]
        return controls

    def save_results(self, filename="results.csv"):
        if not self.__results:
            return
        path = os.path.join(self.__output_dir, filename)
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.__results[0]))
            writer.writeheader()
            writer.writerows(self.__results)

    def train_demo_models(self, mixed_size=15, seed=0):
        """Trains the two demo CNNs (without / with splicing) on all writers and saves them with torch.save."""
        train = self.__cap_mixed(self.__messages, mixed_size, seed)
        train, val = self.__splitter.split_off(train, self.__validation_writers, seed)
        paths = {}
        for spliced in (False, True):
            data = train + SpliceAugmentation(seed).augment(train) if spliced else train
            model = CNNModel(self.__evaluator, os.path.join(self.__output_dir, "checkpoints", "best_demo.pt"),
                             seed=seed, epochs=self.__epochs).fit(data, val)
            paths[spliced] = os.path.join(self.__output_dir, f"demo_cnn_{'splice' if spliced else 'no_splice'}.pt")
            model.save(paths[spliced])
        return paths
