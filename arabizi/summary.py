# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Turns the list of result dictionaries into tables and a learning curve figure."""
import os
import statistics

from .data import LABELS


class Summary:
    def __init__(self, results):
        self.__results = list(results)

    def grouped(self):
        """{(model, mixed_size, spliced): [result, ...]} over seeds."""
        groups = {}
        for result in self.__results:
            key = (result["model"], str(result["mixed_size"]), result["spliced"])
            groups.setdefault(key, []).append(result)
        return groups

    def mean_std(self, metric):
        table = {}
        for key, runs in self.grouped().items():
            values = [run[metric] for run in runs]
            table[key] = (statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0)
        return table

    def splice_gains(self, metric="f1_mixed"):
        """{(model, mixed_size): gain in points} = spliced mean minus non-spliced mean, x 100."""
        means, gains = self.mean_std(metric), {}
        for (model, size, spliced), (mean, _) in means.items():
            if spliced and (model, size, False) in means:
                gains[(model, size)] = 100 * (mean - means[(model, size, False)][0])
        return gains

    def markdown(self):
        lines = ["## Mixed F1 (mean ± std over seeds)", "",
                 "| Model | Real Mixed | Splicing | Mixed F1 | Macro F1 |", "| --- | --- | --- | --- | --- |"]
        mixed, macro = self.mean_std("f1_mixed"), self.mean_std("macro_f1")
        for key in mixed:
            model, size, spliced = key
            lines.append(f"| {model} | {size} | {'yes' if spliced else 'no'} | "
                         f"{mixed[key][0]:.3f} ± {mixed[key][1]:.3f} | {macro[key][0]:.3f} |")
        lines += ["", "## Splicing gain on Mixed F1 (points; hypothesis holds at +5)", "",
                  "| Model | Real Mixed | Gain |", "| --- | --- | --- |"]
        for (model, size), gain in self.splice_gains().items():
            lines.append(f"| {model} | {size} | {gain:+.1f} |")
        lines += ["", "## Per-class F1 with all Mixed messages", "",  "| Model | Splicing | " + " | ".join(LABELS) + " | Macro |",
                  "| --- | --- | " + " | ".join("---" for _ in LABELS) + " | --- |"]
        for (model, size, spliced), runs in self.grouped().items():
            if size != "all":
                continue
            cells = [f"{statistics.mean(run[f'f1_{label}'] for run in runs):.2f}" for label in LABELS]
            lines.append(f"| {model} | {'yes' if spliced else 'no'} | " + " | ".join(cells)
                         + f" | {statistics.mean(run['macro_f1'] for run in runs):.2f} |")
        lines += ["", "## Seam test: share of same-language splices predicted Mixed", "",
                  "| Model | Real Mixed | Splicing | Arabizi+Arabizi | English+English | French+French |", "| --- | --- | --- | --- | --- | --- |"]
        for (model, size, spliced), runs in self.grouped().items():
            rates = [statistics.mean(run[f"seam_mixed_rate_{language}"] for run in runs)
                     for language in ("arabizi", "english", "french")]
            lines.append(f"| {model} | {size} | {'yes' if spliced else 'no'} | "
                         + " | ".join(f"{rate:.0%}" for rate in rates) + " |")
        return "\n".join(lines) + "\n"

    def write(self, output_dir):
        with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as file:
            file.write(self.markdown())
        self.plot(os.path.join(output_dir, "learning_curve.png"))

    def plot(self, path):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        means = self.mean_std("f1_mixed")
        models = [m for m in ("char_cnn", "naive_bayes") if any(key[0] == m for key in means)]
        if not models:
            return
        figure, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4), squeeze=False)
        titles = {"char_cnn": "Character CNN", "naive_bayes": "Naive Bayes"}
        for axis, model in zip(axes[0], models):
            sizes = sorted({key[1] for key in means if key[0] == model}, key=lambda s: (s == "all", int(s) if s != "all" else 0))
            for spliced, colour, label in ((False, "#8a8f8c", "without splicing"), (True, "#1f6feb", "with splicing")):
                points = [means[(model, size, spliced)] for size in sizes]
                axis.errorbar(range(len(sizes)), [p[0] for p in points], yerr=[p[1] for p in points],
                              marker="o", color=colour, label=label, capsize=3)
            axis.set_xticks(range(len(sizes)), sizes)
            axis.set_ylim(0, 1)
            axis.set_xlabel("real Mixed messages per training fold")
            axis.set_ylabel("Mixed F1 (unseen writers)")
            axis.set_title(titles[model])
            axis.grid(alpha=0.3)
            axis.legend()
        figure.tight_layout()
        figure.savefig(path, dpi=150)
