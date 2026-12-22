# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Loading and cleaning and tokenizing the volunteer messages."""
import csv
import random
import torch
from torch.utils.data import Dataset

LABELS = ["arabic", "arabizi", "english", "french", "mixed"]
PAD_INDEX = 0
UNKNOWN_INDEX = 1

def is_emoji(char):
    code = ord(char)
    return 0x1F000 <= code <= 0x1FAFF or 0x2600 <= code <= 0x27BF or char in "\ufe0f\u200d"


def clean_text(text):
    """lowercase and replaceing emoji with spaces, drop links and collapse whitespace."""
    without_emoji = "".join(" " if is_emoji(char) else char for char in text)
    words = without_emoji.lower().strip().split()
    words = [word for word in words if not word.startswith("http")]
    return " ".join(words)


class Message:
    """One volunteer message with its label and writer"""

    def __init__(self, text, label, writer, prompt_tag=""):
        self.__text = text
        self.__clean = clean_text(text)
        self.__label = label
        self.__writer = writer
        self.__prompt_tag = prompt_tag

    @property
    def text(self):
        return self.__text

    @property
    def clean(self):
        return self.__clean

    @property
    def label(self):
        return self.__label

    @property
    def writer(self):
        return self.__writer

    @property
    def prompt_tag(self):
        return self.__prompt_tag


def load_messages(path):
    messages = []
    with open(path, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            message = Message(row["text"], row["label"], row["writer"], row["prompt_tag"])
            if message.clean:
                messages.append(message)
    return messages

class Tokenizer:
    """Maps characters to integer indices and back, Index 0 is padding, 1 is unknown."""

    def __init__(self, max_length=150, min_count=2):
        self.__max_length = max_length
        self.__min_count = min_count
        self.__char_to_index = {}
        self.__index_to_char = {}

    def fit(self, texts):
        counts = {}
        for text in texts:
            for char in text:
                counts[char] = counts.get(char, 0) + 1
        frequent = sorted((char for char in counts if counts[char] >= self.__min_count),
                          key=lambda char: -counts[char])
        self.__char_to_index = {char: index + 2 for index, char in enumerate(frequent)}
        self.__index_to_char = {index: char for char, index in self.__char_to_index.items()}
        return self

    def encode(self, text):
        indices = [self.__char_to_index.get(char, UNKNOWN_INDEX) for char in text[:self.__max_length]]
        return indices if indices else [UNKNOWN_INDEX]

    def decode(self, indices):
        return "".join(self.__index_to_char.get(index, "?") for index in indices if index != PAD_INDEX)

    @property
    def vocabulary_size(self):
        return len(self.__char_to_index) + 2

    def to_dict(self):
        return {"max_length": self.__max_length, "min_count": self.__min_count,
                "char_to_index": dict(self.__char_to_index)}

    @classmethod
    def from_dict(cls, state):
        tokenizer = cls(state["max_length"], state["min_count"])
        tokenizer.__char_to_index = dict(state["char_to_index"])
        tokenizer.__index_to_char = {index: char for char, index in tokenizer.__char_to_index.items()}
        return tokenizer


class MessageDataset(Dataset):
    """PyTorch dataset. each item is (character indices, label index)."""

    def __init__(self, messages, tokenizer):
        label_index = {label: index for index, label in enumerate(LABELS)}
        self.__inputs = [torch.tensor(tokenizer.encode(message.clean), dtype=torch.long) for message in messages]
        self.__targets = [label_index[message.label] for message in messages]

    def __len__(self):
        return len(self.__inputs)

    def __getitem__(self, index):
        return self.__inputs[index], self.__targets[index]


def pad_collate(batch):
    """Pads a batch of variable length sequences into one (N, L) tensor"""
    sequences, targets = zip(*batch)
    longest = max(len(sequence) for sequence in sequences)
    inputs = torch.full((len(sequences), longest), PAD_INDEX, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        inputs[row, :len(sequence)] = sequence
    return inputs, torch.tensor(targets, dtype=torch.long)


def encode_batch(texts, tokenizer):
    """Encodes raw cleaned texts into a padded (N, L) tensor for prediction."""
    sequences = [torch.tensor(tokenizer.encode(text), dtype=torch.long) for text in texts]
    inputs, _ = pad_collate([(sequence, 0) for sequence in sequences])
    return inputs

class WriterSplitter:
    """ggroups messages by writer so that no writer is ever in two splits"""

    def __init__(self, messages):
        self.__by_writer = {}
        for message in messages:
            self.__by_writer.setdefault(message.writer, []).append(message)

    @property
    def writers(self):
        return sorted(self.__by_writer)

    def folds(self, number_of_folds, seed):
        """Yields (train messages, test messages) for leave writers out crossvalidation."""
        writers = self.writers
        random.Random(seed).shuffle(writers)
        groups = [set(writers[fold::number_of_folds]) for fold in range(number_of_folds)]
        for test_writers in groups:
            train_writers = set(writers) - test_writers
            self.check_disjoint(train_writers, test_writers)
            yield self.__collect(train_writers), self.__collect(test_writers)

    def split_off(self, messages, number_of_writers, seed):
        """splits a list of messages into (rest, held out) by writer,"""
        by_writer = {}
        for message in messages:
            by_writer.setdefault(message.writer, []).append(message)
        writers = sorted(by_writer)
        random.Random(seed).shuffle(writers)
        held_out = set(writers[:number_of_writers])
        rest = set(writers) - held_out
        self.check_disjoint(rest, held_out)
        return ([m for w in sorted(rest) for m in by_writer[w]],
                [m for w in sorted(held_out) for m in by_writer[w]])

    @staticmethod
    def check_disjoint(first_writers, second_writers):
        overlap = set(first_writers) & set(second_writers)
        if overlap:
            raise ValueError(f"writers in two splits: {sorted(overlap)}")

    def __collect(self, writers):
        return [message for writer in sorted(writers) for message in self.__by_writer[writer]]