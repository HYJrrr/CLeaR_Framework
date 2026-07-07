import abc
import torch
from torch import nn


class MetaCLeaRModel(nn.Module, metaclass=abc.ABCMeta):
    """
    Abstract base class for all models in the CLeaR framework.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("kl_loss", torch.tensor(0.0))

    def _device(self):
        return next(self.parameters()).device

    def _is_on_cuda(self):
        return next(self.parameters()).is_cuda

    def str2act(self, activation_function, *args):
        if activation_function == "sigmoid":
            return nn.Sigmoid()
        elif activation_function == "tanh":
            return nn.Tanh()
        elif activation_function == "relu":
            return nn.ReLU()
        elif activation_function == "leakyrelu":
            return nn.LeakyReLU(*args)
        elif activation_function in (None, "None"):
            return None
        else:
            raise ValueError(f"Undefined activation function: {activation_function}")

    @abc.abstractmethod
    def forward(self, x):
        pass

    def predict(self, x):
        was_training = self.training
        self.eval()
        with torch.no_grad():
            prediction = self.forward(x)
        if was_training:
            self.train()
        return prediction

    @abc.abstractmethod
    def update(self, x):
        pass

    @abc.abstractmethod
    def trace(self, X):
        pass
