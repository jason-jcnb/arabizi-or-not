# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Unit tests. Run from the project folder with:  pytest"""
import os

import pytest
import torch

from arabizi.augment import Augmentation, SpliceAugmentation
from arabizi.data import LABELS, Tokenizer, WriterSplitter, clean_text, load_messages, pad_collate
from arabizi.evaluator import Evaluator
from arabizi.models import CharCNN, CNNModel, NaiveBayesModel, ScriptRuleModel

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "messages.csv")


@pytest.fixture(scope="module")
def messages():
    return load_messages(DATA)


def test_dataset_loads(messages):
    assert len(messages) == 578
    assert len({message.writer for message in messages}) == 28
    assert {message.label for message in messages} == set(LABELS)


def test_clean_text():
    assert clean_text("  Hello WORLD  http://x.com ") == "hello world"


def test_padding_shape():
    tokenizer = Tokenizer().fit(["kifak", "kifak ya", "salut"])
    batch = [(torch.tensor(tokenizer.encode(text)), 0) for text in ["kifak", "kifak ya"]]
    inputs, targets = pad_collate(batch)
    assert inputs.shape == (2, 8)
    assert inputs[0, 5:].eq(0).all()


def test_folds_have_disjoint_writers(messages):
    splitter = WriterSplitter(messages)
    tested = 0
    for train, test in splitter.folds(5, seed=0):
        train_writers = {message.writer for message in train}
        test_writers = {message.writer for message in test}
        assert not train_writers & test_writers
        tested += len(test)
    assert tested == len(messages)


def test_check_disjoint_catches_a_leak():
    with pytest.raises(ValueError):
        WriterSplitter.check_disjoint({"vol_01", "vol_02"}, {"vol_02"})


def test_splice_is_reproducible_and_mixed(messages):
    first = SpliceAugmentation(seed=0).augment(messages)
    second = SpliceAugmentation(seed=0).augment(messages)
    assert [m.text for m in first] == [m.text for m in second]
    assert all(message.label == "mixed" for message in first)


def test_augmentation_is_abstract():
    with pytest.raises(TypeError):
        Augmentation()


def test_f1_by_hand():
    evaluator = Evaluator()
    scores = evaluator.evaluate(["arabic", "arabic", "english", "mixed"],  ["arabic", "english", "english", "mixed"])
    assert scores["f1_arabic"] == pytest.approx(2 / 3)
    assert scores["f1_english"] == pytest.approx(2 / 3)
    assert scores["f1_mixed"] == pytest.approx(1.0)


def test_script_rules():
    model = ScriptRuleModel()
    assert model.predict(["مرحبا كيفك", "kifak 3amel eh", "bonjour ça va"]) == ["arabic", "arabizi", "french"]


def test_naive_bayes_learns(messages):
    model = NaiveBayesModel().fit(messages)
    assert model.predict(["kifak 3amel shi"]) == ["arabizi"]


def test_cnn_shapes_and_padding_invariance():
    torch.manual_seed(0)
    network = CharCNN(vocabulary_size=30).eval()
    inputs = torch.randint(2, 30, (4, 25))
    assert network(inputs).shape == (4, len(LABELS))
    padded = torch.cat([inputs, torch.zeros(4, 10, dtype=torch.long)], dim=1)
    assert torch.allclose(network(inputs), network(padded), atol=1e-6)


def test_demo_checkpoints_load():
    path = os.path.join(os.path.dirname(__file__), "..", "results", "demo_cnn_splice.pt")
    model = CNNModel.load(path)
    assert model.predict(["ana bl traffic, j'arrive dans 10 min"])[0] in LABELS
