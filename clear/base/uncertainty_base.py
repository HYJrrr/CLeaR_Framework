import numpy as np
import torch
from torch import nn


class UncertaintyEstimator(nn.Module):

    def __init__(self, iter_nr, uncertainty_threshold):
        super().__init__()
        self.iter_nr = iter_nr
        self.uncertainty_threshold = uncertainty_threshold

    def mc_dropout_estimate(self, x):
        was_training = self.training
        self.train()

        pred_iteration = (
            torch.stack([self.forward(x)[0] for _ in range(self.iter_nr)], dim=-1)
            .detach()
            .cpu()
            .numpy()
        )
        cov_diag = np.array(
            [np.cov(p, rowvar=False).diagonal() for p in pred_iteration]
        )

        if was_training:
            self.train()

        return np.sqrt(np.mean(cov_diag**2, axis=1))

    def set_uncertainty_threshold(self, x=0.1):
        self.uncertainty_threshold = x

    def get_uncertainty_threshold(self):
        return self.uncertainty_threshold

    def set_iteration_number(self, iter_nr):
        self.iter_nr = iter_nr

    def get_iteration_number(self):
        return self.iter_nr
