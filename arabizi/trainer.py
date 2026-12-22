# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""Training loop for the character CNN: mini-batches, validation every epoch, best checkpoint on disk."""
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import pad_collate


class Trainer:
    def __init__(self, evaluator, checkpoint_path, epochs=40, batch_size=32, learning_rate=2e-3, seed=0):
        self.__evaluator = evaluator
        self.__checkpoint_path = checkpoint_path
        self.__epochs = epochs
        self.__batch_size = batch_size
        self.__learning_rate = learning_rate
        self.__seed = seed

    def train(self, network, train_dataset, val_dataset):
        """Trains in place, reloads the best epoch (by validation macro F1) and returns the history."""
        generator = torch.Generator().manual_seed(self.__seed)
        train_loader = DataLoader(train_dataset, batch_size=self.__batch_size, shuffle=True,
                                  collate_fn=pad_collate, generator=generator)
        val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False, collate_fn=pad_collate)
        optimizer = torch.optim.Adam(network.parameters(), lr=self.__learning_rate)
        loss_function = nn.CrossEntropyLoss()
        best_f1, history = -1.0, []
        for epoch in range(1, self.__epochs + 1):
            network.train()
            total_loss = 0.0
            for inputs, targets in train_loader:
                optimizer.zero_grad()
                loss = loss_function(network(inputs), targets)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(targets)
            val_f1 = self.__validate(network, val_loader)
            history.append({"epoch": epoch, "train_loss": total_loss / len(train_dataset), "val_macro_f1": val_f1})
            if val_f1 > best_f1:
                best_f1 = val_f1
                torch.save(network.state_dict(), self.__checkpoint_path)
        network.load_state_dict(torch.load(self.__checkpoint_path))
        return history

    def __validate(self, network, loader):
        network.eval()
        all_true, all_predicted = [], []
        with torch.no_grad():
            for inputs, targets in loader:
                probabilities = torch.softmax(network(inputs), dim=1)
                all_predicted.append(probabilities.argmax(dim=1))
                all_true.append(targets)
        return self.__evaluator.macro_f1(torch.cat(all_true), torch.cat(all_predicted))
