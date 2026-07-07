import sys

import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

import numpy as np
from copy import deepcopy

from clear.utils.utils_pytorch import optimizer_to
from clear.models.autoencoder import VariationalAutoEncoder
from clear.base.representation_base import RepresentationLearner
from clear.base.continual_learner_ewc import EWCContinualLearner
from clear.base.continual_learner_si import SIContinualLearner

random_seed = 146549


class CLeaR:
    def __init__(
        self,
        models,
        device="cpu",
        threshold_factors=[0.95],
        uncertainty_output=False,
        nb_sizes=[1024],
        loss_fs=[nn.MSELoss()],
        optimizers=["adam"],
        lrs=[0.001],
        replay_lambdas=[0],
    ):
        """

        :param models: nn.ModuleList, contains all neural network trained_models. For DDI scenario, the autoencoder (index=0) is
                       concatenated with a predictor (index=1), or only the predictor exists when the autoencoder is not
                       required. For TDI scenario, the autoencoder (index=0) is concatenated with multiple predictors
                       (index >= 1), i.e., 0->1, 0->2, ...., 0->n, where n predictors are required.
        :param device: string, 'cuda' or 'cpu'
        :param threshold_factors: list, each float in the list refers to one threshold factor that controls the
                                 contribution of the validation loss to the threshold for updating the corresponding
                                 model. The length of the list could be 1 (i.e., all trained_models use the same factor), or
                                 be the same as the number of the trained_models.
        :param uncertainty_output: boolean, returns the uncertainty estimation if True.
        :param nb_sizes: list, each int in the list refers to the size of one novelty buffer belonging to the
                         corresponding model. The length of the list could be 1 (i.e., all buffers have the same
                         size), or be the same as the number of the trained_models.
        :param loss_fs: list, each nn.loss function in the list refers to the loss function belonging to the
                        corresponding model. The length of the list could be 1 (i.e., all trained_models use the same type of
                        loss function), or be the same as the number of the trained_models.
        :param optimizers: list, each string ('sgd', 'adam' or 'adam_reset') in the list refers to the name of the
                           nn.optimizer for training the corresponding model. The length of the list could be 1
                           (i.e., all trained_models use the same type of loss function), or be the same as the number of the
                           trained_models.
        :param lrs: list, each float in the list refers to the learning rate of the nn.optimizer for training the
                    corresponding model. The length of the list could be 1 (i.e., all optimizers use the same learning
                    rate), or be the same as the number of the trained_models.
        """
        super(CLeaR, self).__init__()

        self.models = models
        self.model_num = len(models)  # the number of trained_models
        self.threshold_factors = []
        self.uncertainty_output = uncertainty_output
        self.device = device  # 'cpu' or 'cuda'

        # Buffers
        self.novelty_buffers = []
        self.familiarity_buffers = []
        self.nb_full_flags = []
        self.nb_sizes = []

        # Replay components
        self.replay_lambdas = []

        # loss functions
        self.loss_fs = []

        # thresholds
        self.thresholds = []

        # training mode
        self.training = self.models.training

        # optimizers
        self.optimizers = []

        for i, m in enumerate(self.models):
            self.novelty_buffers.append([])
            self.familiarity_buffers.append([])
            self.nb_full_flags.append(
                False
            )  # if the novelty buffer is full, set the flag to True

            # store the size of each novelty buffer
            if len(nb_sizes) == 1:
                self.nb_sizes.append(nb_sizes[0])
            else:
                self.nb_sizes.append(nb_sizes[i])

            # store the threshold factors
            if len(threshold_factors) == 1:
                self.threshold_factors.append(threshold_factors[0])
            else:
                self.threshold_factors.append(threshold_factors[i])

            # store the type of the loss function for each model
            if len(loss_fs) == 1:
                self.loss_fs.append(loss_fs[0])
            else:
                self.loss_fs.append(loss_fs[i])
            # store the type of the loss function for each model
            if len(optimizers) == 1:
                self.optimizers.append(self.str2opt(m, optimizers[0], lrs[0]))
            else:
                self.optimizers.append(self.str2opt(m, optimizers[i], lrs[i]))
            # Store the lambda to control the weight of replay loss
            if len(replay_lambdas) == 1:
                self.replay_lambdas.append(replay_lambdas[0])
            else:
                self.replay_lambdas.append(replay_lambdas[i])
            # Initialize the thresholds
            self.thresholds.append(
                torch.tensor(12345678.0, device=device, dtype=torch.float32)
            )

    def str2opt(self, model, optimizer, lr):
        """
        Convert the name of the optimizer to the corresponding nn.optimizer
        :param model:nn.Module, the neural network will be trained by the generated optimizer.
        :param optimizer: string, the name of the optimizer, ["adam", "adam_reset", "sgd"]
        :param lr: float, learning rate of the optimizer.
        :return: nn.optimizer
        """
        optim_list = [
            {"params": filter(lambda p: p.requires_grad, model.parameters()), "lr": lr}
        ]
        if optimizer in ("adam", "adam_reset"):
            return torch.optim.Adam(optim_list, betas=(0.9, 0.999))
        elif optimizer == "sgd":
            return torch.optim.SGD(optim_list)

    def set_optimizer(self, optimizers, lrs):
        """
        Reset the optimizer.
        :param optimizers: list, each string ('sgd', 'adam' or 'adam_reset') in the list refers to the name of the
                           nn.optimizer for training the corresponding model. The length of the list could be 1
                           (i.e., all trained_models use the same type of loss function), or be the same as the number of the
                           trained_models.
        :param lrs: list, each float in the list refers to the learning rate of the nn.optimizer for training the
                    corresponding model. The length of the list could be 1 (i.e., all optimizers use the same learning
                    rate), or be the same as the number of the trained_models.
        :return:
        """

        self.optimizers = []
        for i, m in enumerate(self.models):
            # store the type of the loss function for each model
            if len(optimizers) == 1:
                self.optimizers.append(self.str2opt(m, optimizers[0], lrs[0]))
            else:
                self.optimizers.append(self.str2opt(m, optimizers[i], lrs[i]))

    def train_a_batch(self, X, y, model_idx=None):
        """
        calculate a loss for a given batch
        X: torch.tensor, input mini-batch
        y: torch.tensor, target of x
        model_idx: indicates the index of the model which outputs the prediction
        """
        mode = self._training()
        self.train_mode()

        ##--(1)-- CURRENT DATA --##
        y_pred = self.forward(X, model_idx=model_idx)
        pred_loss = self.loss_fs[model_idx](y_pred, y)

        loss_total = pred_loss

        ##--(2)-- ALLOCATION LOSSES --##
        # Add EWC-loss
        try:
            ewc_loss = self.models[model_idx].ewc_loss()
            if self.models[model_idx].ewc_lambda > 0:
                loss_total += self.models[model_idx].ewc_lambda * ewc_loss
        except:
            # the model doesn't apply ewc
            ewc_loss = torch.tensor(0.0)

        # Reset optimizer
        self.optimizers[model_idx].zero_grad()
        # Backpropagate errors
        loss_total.backward()
        # Take optimization-step
        clip_grad_norm_(self.models[model_idx].parameters(), 0.5)
        self.optimizers[model_idx].step()

        self.train_mode(mode=mode)

        return loss_total.item(), ewc_loss.item()

    def train_a_batch_replay(self, X, y, replay_X, replay_y, model_idx=None):
        """
        calculate a loss for a given batch
        X: torch.tensor, input mini-batch
        y: torch.tensor, target of x
        model_idx: indicates the index of the model which outputs the prediction
        """
        mode = self._training()
        self.train_mode()

        ##--(1)-- CURRENT DATA --##
        y_pred = self.forward(X, model_idx=model_idx)
        pred_loss = self.loss_fs[model_idx](y_pred, y)

        loss_total = pred_loss

        ##--(2)-- ALLOCATION LOSSES --##
        # Add Replay-loss
        try:
            y_pred = self.forward(replay_X, model_idx=model_idx)
            replay_loss = self.loss_fs[model_idx](y_pred, replay_y)
            loss_total += self.replay_lambdas[model_idx] * replay_loss
        except:
            #  the model doesn't store any data in replay buffer
            replay_loss = torch.tensor(0.0)

        # Reset optimizer
        self.optimizers[model_idx].zero_grad()
        # Backpropagate errors
        loss_total.backward()
        # Take optimization-step
        clip_grad_norm_(self.models[model_idx].parameters(), 0.5)
        self.optimizers[model_idx].step()

        self.train_mode(mode=mode)

        return loss_total.item(), replay_loss.item()

    def train_a_batch_vae_replay(
        self, X, y, replay_X, replay_y, kl_loss_weight, model_idx=None
    ):
        """
        calculate a loss for a given batch
        X: torch.tensor, input mini-batch
        y: torch.tensor, target of x
        model_idx: indicates the index of the model which outputs the prediction
        """
        mode = self._training()
        self.train_mode()

        ##--(1)-- CURRENT DATA --##
        y_pred = self.forward(X, model_idx=model_idx)
        pred_loss = (
            self.loss_fs[model_idx](y_pred, y)
            + self.models[model_idx].kl_loss * kl_loss_weight
        )

        loss_total = pred_loss

        ##--(2)-- ALLOCATION LOSSES --##
        # Add Replay-loss
        try:
            y_pred = self.forward(replay_X, model_idx=model_idx)
            replay_loss = (
                self.loss_fs[model_idx](y_pred, replay_y)
                + self.models[model_idx].kl_loss * kl_loss_weight
            )
            loss_total += self.replay_lambdas[model_idx] * replay_loss
        except:
            #  the model doesn't store any data in replay buffer
            replay_loss = torch.tensor(0.0)

        # Reset optimizer
        self.optimizers[model_idx].zero_grad()
        # Backpropagate errors
        loss_total.backward()
        # Take optimization-step
        clip_grad_norm_(self.models[model_idx].parameters(), 0.5)
        self.optimizers[model_idx].step()

        self.train_mode(mode=mode)

        return loss_total.item(), replay_loss.item()

    def forward(self, X, model_idx=None):
        """
        Forward-propagation. If predicted by the predictor networks, the autoencoder (if contained in the CLeaR) should
        be frozen.
        X: torch.tensor, input mini-batch
        model_idx: indicates the index of the model which outputs the prediction
        """
        if model_idx == 0 and isinstance(self.models[0], RepresentationLearner):
            # output from the autoencoder
            return self.models[model_idx].forward(X)
        elif model_idx != 0 and isinstance(self.models[0], RepresentationLearner):
            if not self.models[0].freeze_mode:
                self.models[0].freeze_encoder(True)  # Freeze the encoder
            X = self.models[0].get_z(
                X
            )  # Autoencoder extracts the latent representations
            # The representations are given to predictors.

            for m in self.models[1:]:
                X = m(X)
            return X
        else:
            # no autoencoder is contained
            for m in self.models:
                X = m(X)
            return X

    def predict(self, X, model_idx=None):
        """
        Prediction. The model is in the mode of evaluation.
        X: torch.tensor, input mini-batch
        model_idx: indicates the index of the model which outputs the prediction
        """

        mode = self._training()

        self.train_mode(False)  # eval mode
        prediction = self.forward(X, model_idx=model_idx)

        self.train_mode(mode)

        return prediction

    def generate4replay(self, X, training_mode=False):
        """
        Generate fake historical data for deep generative replay. The CLeaR model must contain a VAE model.
        X: torch.tensor, original input data
        training_mode: boolean, if true, the generated samples are randomly sampled from the distribution in the latent space using
                       reparameterization. Otherwise, the generated samples are constant.
        return: (X, y)
        """
        mode = self._training()
        self.train_mode(training_mode)

        assert isinstance(self.models[0], VariationalAutoEncoder)

        z = self.models[0].get_z(X)
        generated_X_tensor = self.models[0].decode(z)
        # If only VAE is in the CLeaR, the generated_y_tensor as the returned variable equals to z.
        for m in self.models[1:]:
            z = m(z)
        generated_y_tensor = z

        self.train_mode(mode)

        return [generated_X_tensor.detach(), generated_y_tensor.detach()]

    def _device(self):
        """
        Check which device the CLeaR instance is running on.
        :return: str, 'cpu' or 'cuda'
        """
        return self.device

    def _is_on_cuda(self):
        """
        Check whether the CLeaR instance is on cuda.
        :return: boolean, return True if it is on cuda.
        """
        return self.device == "cuda"

    def to(self, device):
        """
        move all trained_models in CLeaR to cpu or gpu
        device: string, 'cpu' or 'cuda'
        """

        try:
            threads_device = []
            for i, m in enumerate(self.models):
                m.to(device)
                optimizer_to(self.optimizers[i], device)
                threads_device.append(self.thresholds[i].to(device))

            self.thresholds = threads_device
            self.device = device

        except Exception as e:
            print(e)

    def train_mode(self, mode=True):
        """
        set trained_models to training mode or evaluation mode
        """

        if mode:
            self.models.train()
            self.training = self.models.training
        else:
            self.models.eval()
            self.training = self.models.training

    def _training(self):
        """
        return a boolean flag of trained_models' training mode
        """

        return self.training

    def set_dropout(self, p, model_idx):
        for dropout_layer in self.models[model_idx].modules():
            if isinstance(dropout_layer, nn.Dropout):
                dropout_layer.p = p

    def store2novelty(self, sample, model_idx):
        """
        store a sample to novelty buffer
        :param sample: list, [X, Y]
        :param model_idx: the index of model
        :return:
        """

        if not self.nb_full_flags[model_idx]:
            self.novelty_buffers[model_idx].append(sample)

            if len(self.novelty_buffers[model_idx]) == self.nb_sizes[model_idx]:
                self.nb_full_flags[model_idx] = True
        else:
            raise RuntimeError(
                f"Error: the novelty buffer {model_idx} is full. It should be emptied"
            )

    def store2familiarity(self, sample, model_idx):
        """
        store a sample to familiarity buffer
        :param sample: list [X, Y]
        :param model_idx: the index of model
        :return:
        """

        self.familiarity_buffers[model_idx].append(sample)

    def empty_buffers(self, model_idx):
        """
        Empty the buffers of the specific model and reset the full novelty buffer flag.
        :param model_idx: the index of the specific model to empty.
        :return:
        """
        self.novelty_buffers[model_idx].clear()
        self.familiarity_buffers[model_idx].clear()
        self.nb_full_flags[model_idx] = False

    def estimate_threshold(self, X=None, y=None, model_idx=None):
        """
        estimate threshold by the data in buffers or the given datasets, for example, in the warm-up phase.
        X: input tensor
        y: output tensor
        model_idx: if model_idx=0, calculate the threshold for the first model, here is autoencoder
                   if model_idx=None, calculate the threshold for the rest trained_models, here is predictor
        """
        if X is None or y is None:
            X = [
                sample[0]
                for sample in self.novelty_buffers[model_idx]
                + self.familiarity_buffers[model_idx]
            ]
            y = [
                sample[1]
                for sample in self.novelty_buffers[model_idx]
                + self.familiarity_buffers[model_idx]
            ]

            X = torch.stack(X).to(self.device)
            y = torch.stack(y).to(self.device)

        pred = self.predict(X, model_idx=model_idx)
        loss = self.loss_fs[model_idx](pred, y).detach()

        self.thresholds[model_idx] = self.threshold_factors[model_idx] * loss


def clear_train(
    clear_model,
    X,
    y,
    temp,
    val_X,
    val_y,
    val_temp,
    model_idx,
    epochs,
    batch_size,
    early_stop_patience,
    shuffle=True,
    val_y_org=None,
    plot_path=None,
):
    """
    Train the CLeaR framework with the given data and the model index.
    :param clear_model: CLeaR, the clear model
    :param X: torch.tensor, the feature of training batch
    :param y: torch.tensor, the target of training batch
    :param temp: torch.tensor, temperature features of training batch. None if it is not required.
    :param val_X: torch.tensor, the feature of validation batch
    :param val_y: torch.tensor, the target of validation batch
    :param val_temp: torch.tensor, temperature features of validation batch. None if it is not required.
    :param model_idx: int, the index of the model that needs to be trained.
    :param epochs: int, the number of training epochs
    :param batch_size: int, the size of mini-batch
    :param early_stop_patience: int, the patience of early stopping. Equal to the epochs if no early stopping is applied
    :param shuffle: boolean, shuffle the training data if True
    :param val_y_org: pandas.DataFrame, in order to get Timestamp of val_y for visualization.
    :param plot_path: string, the storage path of figures
    :return:
    """
    train_losses = []
    val_losses = []

    early_stop_threshold = (
        sys.float_info.max
    )  # initialize the max value of monitoring early stopping
    early_stop_step = 0
    best_models = None

    dataset = TensorDataset(X, y) if temp is None else TensorDataset(X, y, temp)
    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=shuffle)

    for epoch in range(epochs):
        clear_model.train_mode(True)  # train mode

        train_loss = []
        ewc_loss = []
        si_loss = []
        for batch_idx, samples in enumerate(dataloader):
            train_batch_X = samples[0]
            train_batch_y = samples[1]
            try:
                train_temp = samples[2]
            except:
                train_temp = None

            loss_, ewc_loss_, si_loss_ = clear_model.train_a_batch(
                train_batch_X, train_batch_y, train_temp, model_idx=model_idx
            )
            train_loss.append(loss_)
            ewc_loss.append(ewc_loss_)
            si_loss.append(si_loss_)

            # ===============================SI============================= #
            # Update running parameter importance estimates in W
            if isinstance(clear_model.models[model_idx], SIContinualLearner) and (
                clear_model.models[model_idx].si_c > 0
            ):
                for n, p in clear_model.models[model_idx].named_parameters():
                    if p.requires_grad:
                        n = n.replace(".", "__")
                        if p.grad is not None:
                            clear_model.Weights[model_idx][n].add_(
                                -p.grad
                                * (p.detach() - clear_model.params[model_idx][n])
                            )
                        clear_model.params[model_idx][n] = p.detach().clone()

        train_losses.append(np.mean(train_loss))

        ## Validation
        clear_model.train_mode(False)  # eval mode

        y_pred = clear_model.predict(val_X, val_temp, model_idx=model_idx)
        val_loss = clear_model.loss_fs[model_idx](y_pred, val_y).cpu().detach().tolist()
        val_losses.append(val_loss)

        # Early stop
        if (
            early_stop_patience > 0
        ):  # if early_stop_patience = 0, no early stop is used.
            if early_stop_step < early_stop_patience:
                if val_loss < early_stop_threshold:
                    early_stop_threshold = val_loss
                    best_models = deepcopy(clear_model.models)
                    early_stop_step = 0
                else:
                    early_stop_step = early_stop_step + 1
            else:
                print(
                    f"early stop at {epoch - early_stop_patience}, val_loss: {early_stop_threshold}"
                )
                break

        if (epoch + 1) % 10 == 1 or (epoch + 1) == epochs:
            print(
                f"=> epoch: {epoch + 1}/{epochs} | loss => loss: {train_losses[-1]:.4f} |"
                f"ewc_loss => ewc_loss:{np.mean(ewc_loss)} | si_loss => si_loss:{np.mean(si_loss)} | "
                f" val_loss => val_loss: {val_losses[-1]:.4f}"
            )

    if best_models is not None:
        clear_model.models = deepcopy(best_models)

    # Plot and figure storage
    # if plot_path is not None:
    #     plot_pred_true_with_date(pred=y_pred, true=val_y, file_name=plot_path, true_org=val_y_org)

    return train_losses, val_losses, clear_model


# def update_after_a_task(clear_model, X, y, temp, model_idx, shuffle=True):
#     # ----------> UPON FINISHING EACH TASK...
#     # SI: calculate and update the normalized path integral
#     if isinstance(clear_model.models[model_idx], ContinualLearner) and (clear_model.models[model_idx].si_c > 0):
#         clear_model.models[model_idx].update_omega(clear_model.Weights[model_idx],
#                                                    clear_model.models[model_idx].epsilon)
#
#     # EWC: estimate Fisher Information matrix (FIM) and update term for quadratic penalty
#     if isinstance(clear_model.models[model_idx], ContinualLearner) and (clear_model.models[model_idx].ewc_lambda > 0):
#         # freezing the encoder is relevant to the parameters which need to be estimated.
#         if isinstance(clear_model.models[0], RepresentationLearner):
#             if model_idx == 0:
#                 clear_model.models[0].freeze_encoder(False)
#             else:
#                 clear_model.models[0].freeze_encoder(True)
#                 X = clear_model.models[0].get_z(X)
#         if temp is not None:
#             X = torch.cat((X, temp), 1)
#
#         clear_model.models[model_idx].estimate_fisher(X, y, shuffle=shuffle)


def update_after_a_task_EWC(clear_model, X, y, model_idx, shuffle=True):
    # ----------> UPON FINISHING EACH TASK...
    # EWC: estimate Fisher Information matrix (FIM) and update term for quadratic penalty
    if isinstance(clear_model.models[model_idx], EWCContinualLearner) and (
        clear_model.models[model_idx].ewc_lambda > 0
    ):
        # freezing the encoder is relevant to the parameters which need to be estimated.
        if isinstance(clear_model.models[0], RepresentationLearner):
            if model_idx == 0:
                clear_model.models[0].freeze_encoder(False)
            else:
                clear_model.models[0].freeze_encoder(True)
                X = clear_model.models[0].get_z(X)

        clear_model.models[model_idx].estimate_fisher(X, y, shuffle=shuffle)
