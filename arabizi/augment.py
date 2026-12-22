# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""data augmentation, which is building synthetic Mixed messages by splicing."""
import random
from abc import ABC, abstractmethod

from .data import Message


class Augmentation(ABC):
    """takes training messages and returns new synthetic ones"""

    @abstractmethod
    def augment(self, messages):
        """returns a list of new message objects   """


class SpliceAugmentation(Augmentation):
    """joins a fragment of an Arabizii message with a fragment of an English or French one.

    the shapeshapes are arabizi + foreign, foreign + Arabizi, or Arabizi + foreign + Arabizi.
    The number of spliced messages is the mean size of the non mixed classes, unless an amount is given.
    """

    def __init__(self, seed, amount=None, middle_probability=0.2):
        self.__random = random.Random(seed)
        self.__amount = amount
        self.__middle_probability = middle_probability

    def augment(self, messages):
        arabizi = [m.clean for m in messages if m.label == "arabizi"]
        foreign = [m.clean for m in messages if m.label in ("english", "french")]
        amount = self.__amount if self.__amount is not None else self.__default_amount(messages)
        spliced = []
        for _ in range(amount):
            text = self.splice(self.__random.choice(arabizi), self.__random.choice(foreign),
                               self.__random.choice(arabizi))
            spliced.append(Message(text, "mixed", "splice"))
        return spliced

    def splice(self, first, second, third=None):
        """Joins fragments of two or three texts into one message."""
        first_words, second_words = self.__fragment(first), self.__fragment(second)
        if third is not None and self.__random.random() < self.__middle_probability:
            return " ".join(first_words + second_words + self.__fragment(third))
        if self.__random.random() < 0.5:
            return " ".join(first_words + second_words)
        return " ".join(second_words + first_words)

    def __fragment(self, text):
        """A random run of consecutive words covering at least half of the message."""
        words = text.split()
        if len(words) <= 1:
            return words
        length = self.__random.randint(max(1, len(words) // 2), len(words))
        start = self.__random.randint(0, len(words) - length)
        return words[start:start + length]

    @staticmethod
    def __default_amount(messages):
        counts = {}
        for message in messages:
            if message.label != "mixed":
                counts[message.label] = counts.get(message.label, 0) + 1
        return int(sum(counts.values()) / len(counts))