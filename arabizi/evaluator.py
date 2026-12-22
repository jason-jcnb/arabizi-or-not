# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Metrics computed with tensor operations: confusion matrix and perclass F1 and macro F1."""
import torch

from .data import LABELS


class Evaluator:
    def __init__(self, labels=LABELS):
        self.__labels = list(labels)
        self.__index = {label: index for index, label in enumerate(self.__labels)}

    @property
    def labels(self):
        return list(self.__labels)

    def to_tensor(self, labels):
        return torch.tensor([self.__index[label] for label in labels], dtype=torch.long)

    def confusion_matrix(self, true, predicted):
        """(K, K) tensor: rows = true class, columns = predicted class."""
        k = len(self.__labels)
        return torch.bincount(true * k + predicted, minlength=k * k).reshape(k, k)

    @staticmethod
    def f1_from_confusion(confusion):
        """Per class F1 as a (K,) tensor. A class never predicted or never present gets 0"""
        confusion = confusion.float()
        true_positives = confusion.diag()
        precision = true_positives / confusion.sum(dim=0).clamp(min=1)
        recall = true_positives / confusion.sum(dim=1).clamp(min=1)
        denominator = precision + recall
        return torch.where(denominator > 0, 2 * precision * recall / denominator.clamp(min=1e-12),
                           torch.zeros_like(denominator))

    def macro_f1(self, true, predicted):
        return self.f1_from_confusion(self.confusion_matrix(true, predicted)).mean().item()

    def evaluate(self, true_labels, predicted_labels):
        """Returns a dictionary with F1 per class and macro F1 and the confusion matrix"""
        confusion = self.confusion_matrix(self.to_tensor(true_labels), self.to_tensor(predicted_labels))
        f1 = self.f1_from_confusion(confusion)
        scores = {f"f1_{label}": f1[index].item() for index, label in enumerate(self.__labels)}
        scores["macro_f1"] = f1.mean().item()
        scores["confusion"] = confusion
        return scores