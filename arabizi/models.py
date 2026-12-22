# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Models behind one interface: fit(train, val) and predict(texts).

The experiment code only ever calls these two methods, so it never needs to know which model it is running"""
import math
import random
from abc import ABC, abstractmethod
import torch
from torch import nn
from .data import LABELS, PAD_INDEX, MessageDataset, Tokenizer, encode_batch
from .trainer import Trainer


class Model(ABC):
    @property
    @abstractmethod
    def name(self):
        """Short name used in result tables"""

    @abstractmethod
    def fit(self, train_messages, val_messages=None):
        """Learns from a list of Message objects"""

    @abstractmethod
    def predict(self, texts):
        """Takes cleaned texts nd returns one label per text"""


class MajorityModel(Model):
    """Always predicts the most frequent training label"""

    def __init__(self):
        self.__majority = None

    @property
    def name(self):
        return "majority"

    def fit(self, train_messages, val_messages=None):
        counts = {}
        for message in train_messages:
            counts[message.label] = counts.get(message.label, 0) + 1
        self.__majority = max(counts, key=counts.get)
        return self

    def predict(self, texts):
        return [self.__majority for _ in texts]


class ScriptRuleModel(Model):
    """hand written rules on the alphabet and a few spelling clues, Needs no training"""

    __ARABIZI_DIGITS = set("2356789")
    __FRENCH_LETTERS = set("éèêàçùâîôûœë")
    __FRENCH_WORDS = {"je", "tu", "il", "est", "pas", "pour", "avec", "les", "des", "une", "vous", "nous",
                      "ce", "on", "mon", "ma", "moi", "toi", "que", "qui", "oui", "merci", "bonjour",
                      "c'est", "j'ai", "t'es", "suis", "et", "au", "du", "le"}

    @property
    def name(self):
        return "script_rule"

    def fit(self, train_messages, val_messages=None):
        return self

    def predict(self, texts):
        return [self.__rule(text) for text in texts]

    def __rule(self, text):
        has_arabic = any("\u0600" <= char <= "\u06ff" for char in text)
        latin_words = [word for word in text.split() if any("a" <= char <= "z" for char in word)]
        if has_arabic:
            return "mixed" if latin_words else "arabic"
        arabizi = any(self.__is_arabizi_word(word) for word in latin_words)
        french = any(word in self.__FRENCH_WORDS or set(word) & self.__FRENCH_LETTERS for word in latin_words)
        if arabizi and french:
            return "mixed"
        if arabizi:
            return "arabizi"
        return "french" if french else "english"

    def __is_arabizi_word(self, word):
        has_letter = any(char.isalpha() for char in word)
        return has_letter and bool(set(word) & self.__ARABIZI_DIGITS)
    
class NaiveBayesModel(Model):
    """Multinomial Naive Bayes over character ngrams (1 to 4) with add alpha smoothing"""

    def __init__(self, alpha=0.1, max_n=4):
        self.__alpha = alpha
        self.__max_n = max_n
        self.__counts = {}
        self.__totals = {}
        self.__log_priors = {}
        self.__vocabulary = set()

    @property
    def name(self):
        return "naive_bayes"

    def fit(self, train_messages, val_messages=None):
        self.__counts = {label: {} for label in LABELS}
        self.__totals = {label: 0 for label in LABELS}
        documents = {label: 0 for label in LABELS}
        for message in train_messages:
            label_counts = self.__counts[message.label]
            for gram in self.__ngrams(message.clean):
                label_counts[gram] = label_counts.get(gram, 0) + 1
                self.__totals[message.label] += 1
            documents[message.label] += 1
        self.__vocabulary = set()
        for label_counts in self.__counts.values():
            self.__vocabulary.update(label_counts)
        total_documents = sum(documents.values())
        self.__log_priors = {label: math.log(documents[label] / total_documents)
                             for label in LABELS if documents[label] > 0}
        return self

    def predict(self, texts):
        return [self.__predict_one(text) for text in texts]

    def __predict_one(self, text):
        grams = [gram for gram in self.__ngrams(text) if gram in self.__vocabulary]
        size = len(self.__vocabulary)
        scores = {}
        for label, log_prior in self.__log_priors.items():
            counts, denominator = self.__counts[label], self.__totals[label] + self.__alpha * size
            scores[label] = log_prior + sum(math.log((counts.get(gram, 0) + self.__alpha) / denominator)
                                            for gram in grams)
        return max(scores, key=scores.get)

    def __ngrams(self, text):
        padded = f" {text} "
        return [padded[i:i + n] for n in range(1, self.__max_n + 1) for i in range(len(padded) - n + 1)]





class CharCNN(nn.Module):
    """embedding, three 1D convolutions (widths 3, 4, 5), masked max pooling, linear layer.

    shapes: input (N, L) integers -> embeddings (N, L, E) -> (N, E, L) -> each convolution (N, F, L) -> max over the real characters (N, F) -> concatenated (N, 3F) -> logits (N, C) """

    def __init__(self, vocabulary_size, embedding_dim=64, filters=128, widths=(3, 4, 5),
                 classes=len(LABELS), dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=PAD_INDEX)
        self.convolutions = nn.ModuleList(
            [nn.Conv1d(embedding_dim, filters, width, padding=width // 2) for width in widths])
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * len(widths), classes)

    def forward(self, inputs):
        length = inputs.size(1)
        mask = (inputs != PAD_INDEX).unsqueeze(1)                
        embedded = self.embedding(inputs).transpose(1, 2)         
        pooled = []
        for convolution in self.convolutions:
            features = torch.relu(convolution(embedded))[:, :, :length]     
            features = features.masked_fill(~mask, float("-inf"))           
            pooled.append(features.max(dim=2).values)                       
        return self.output(self.dropout(torch.cat(pooled, dim=1)))        


class CNNModel(Model):
    """wraps CharCNN: builds the vocabulary, trains with Trainer, predicts with softmax + argmax"""

    def __init__(self, evaluator, checkpoint_path, seed=0, epochs=40):
        self.__evaluator = evaluator
        self.__checkpoint_path = checkpoint_path
        self.__seed = seed
        self.__epochs = epochs
        self.__tokenizer = None
        self.__network = None
        self.__history = []

    @property
    def name(self):
        return "char_cnn"

    @property
    def history(self):
        return list(self.__history)

    def fit(self, train_messages, val_messages=None):
        torch.manual_seed(self.__seed)
        random.seed(self.__seed)
        self.__tokenizer = Tokenizer().fit([message.clean for message in train_messages])
        self.__network = CharCNN(self.__tokenizer.vocabulary_size)
        trainer = Trainer(self.__evaluator, self.__checkpoint_path, epochs=self.__epochs, seed=self.__seed)
        self.__history = trainer.train(self.__network, MessageDataset(train_messages, self.__tokenizer),
                                       MessageDataset(val_messages, self.__tokenizer))
        return self

    def predict_probabilities(self, texts):
        """(N, C) tensor of class probabilities"""
        self.__network.eval()
        with torch.no_grad():
            return torch.softmax(self.__network(encode_batch(texts, self.__tokenizer)), dim=1)

    def predict(self, texts):
        predictions = []
        for start in range(0, len(texts), 256):
            indices = self.predict_probabilities(texts[start:start + 256]).argmax(dim=1)
            predictions.extend(LABELS[index] for index in indices.tolist())
        return predictions

    def save(self, path):
        torch.save({"state_dict": self.__network.state_dict(), "tokenizer": self.__tokenizer.to_dict(),
                    "labels": LABELS}, path)

    @classmethod
    def load(cls, path, evaluator=None):
        checkpoint = torch.load(path)
        model = cls(evaluator, path)
        model.__tokenizer = Tokenizer.from_dict(checkpoint["tokenizer"])
        model.__network = CharCNN(model.__tokenizer.vocabulary_size)
        model.__network.load_state_dict(checkpoint["state_dict"])
        model.__network.eval()
        return model

