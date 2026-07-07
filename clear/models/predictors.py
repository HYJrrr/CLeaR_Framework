import torch
from clear.base.model_base import MetaCLeaRModel
from clear.base.continual_learner_ewc import EWCContinualLearner
from clear.utils.utils_pytorch import init_net
import copy
import torch.nn as nn


class MLP(MetaCLeaRModel):
    """
    Module of implementing the multi-layer perceptron (MLP) prediction model.
    """

    def __init__(
        self,
        input_size,
        ann_structure,
        hidden_activation="leakyrelu",
        hidden_activation_args=0.1,
        use_batch_norm=False,
        final_layer_activation=None,
        final_activation_args=None,
        dropout=None,
    ):
        """
        :param input_size: int, the dimension of the input features
        :param ann_structure: list, the structure of the prediction model, including the size of output and
                              excluding the input size.
        :param hidden_activation: string, the hidden activation function. Optional: sigmoid, tahn, relu, leakyrelu
                                  or None. If necessary to add other functions to the function str2act in the class
                                  MetaCLeaRModel.
        :param hidden_activation_args: float, parameters for the hidden activation function. Now only leakyrelu requires
                                     the parameter of the slope.
        :param use_batch_norm: boolean, whether to use Batch Normalization.
        :param final_layer_activation: string, the activation function of the final layer. Optional: sigmoid, tahn,
                                       relu, leakyrelu or None. If necessary to add other functions to the function
                                       str2act in the class MetaCLeaRModel.
        :param final_activation_args: float, parameters for the final layer activation function. Now only leakyrelu
                                     requires the parameter of the slope.
        :param dropout: float, the dropout rate. If None, no dropout layer is applied in the network.
        """
        MetaCLeaRModel.__init__(self)

        self.ann_structure = copy.copy(ann_structure)
        self.input_size = input_size
        self.ann_structure.insert(0, input_size)
        self.hidden_activation = self.str2act(hidden_activation, hidden_activation_args)
        self.output_activation = self.str2act(
            final_layer_activation, final_activation_args
        )
        self.input_size = input_size

        self.network_structure = [
            nn.Linear(x, y)
            for x, y in zip(self.ann_structure[0:-1], self.ann_structure[1:])
        ]

        self.net = init_net(
            self.network_structure,
            self.hidden_activation,
            use_batch_norm,
            dropout=dropout,
            include_activation_final_layer=False,
        )

        if self.output_activation is not None:
            self.net.append(self.output_activation)

        self.predictor = nn.Sequential(*self.net)

    def forward(self, x):
        """
        x: array-like input, shape=[n_samples, n_features]
        """
        x = self.predictor(x)

        return x

    def trace(self, x):
        """
        Trace the details of the neural network evolution in each training epoch, i.e., storing the output of each
        hidden neuron over epochs.
        :param x: torch.tensor, the samples of tracing inputs
        :return: Outputs of the hidden layers, [n_neuron, n_sample]
        """
        hiddens = []
        # Outputs of the encoder hidden layers
        for idx, layer in enumerate(self.predictor):
            x = layer(x)
            if isinstance(layer, nn.Linear):
                hiddens.append(x)

        return torch.hstack(hiddens).T

    def update(self, x):
        """
        update itself if uncertainty is over the default threshold. Different from the updating triggered according to
        the novelty buffer, this condition is dependent on the uncertainty of the prediction.
        This question regarding multi-trigger-condition is remaining.
        """
        pass


class MLPEWC(MLP, EWCContinualLearner):
    """
    Module of implementing the multi-layer perceptron (MLP) prediction model.
    """

    def __init__(
        self,
        input_size,
        ann_structure,
        hidden_activation="leakyrelu",
        hidden_activation_args=0.1,
        use_batch_norm=False,
        final_layer_activation=None,
        final_activation_args=None,
        dropout=None,
        ewc_lambda=0.1,
        gamma=1.0,
        online=True,
        fisher_n=None,
        EWC_task_count=0,
    ):
        """
        :param input_size: int, the dimension of the input features
        :param ann_structure: list, the structure of the prediction model, including the size of output and
                              excluding the input size.
        :param hidden_activation: string, the hidden activation function. Optional: sigmoid, tahn, relu, leakyrelu
                                  or None. If necessary to add other functions to the function str2act in the class
                                  MetaCLeaRModel.
        :param hidden_activation_args: float, parameters for the hidden activation function. Now only leakyrelu requires
                                     the parameter of the slope.
        :param use_batch_norm: boolean, whether to use Batch Normalization.
        :param final_layer_activation: string, the activation function of the final layer. Optional: sigmoid, tahn,
                                       relu, leakyrelu or None. If necessary to add other functions to the function
                                       str2act in the class MetaCLeaRModel.
        :param final_activation_args: float, parameters for the final layer activation function. Now only leakyrelu
                                     requires the parameter of the slope.
        :param dropout: float, the dropout rate. If None, no dropout layer is applied in the network.

        - EWC
        :param ewc_lambda: float, how strong to weigh EWC-loss ("regularisation strength
        :param gamma: float, (online EWC): decay-term for old tasks' contribution to quadratic term
        :param online: boolean, "online (true)" (=single quadratic term) or "offline (false)" (=quadratic term per task) EWC
        :param fisher_n: int, sample size for estimating FI-matrix (if "None", full pass over dataset)
        :param EWC_task_count: int, keeps track of number of quadratic loss terms (for "offline EWC")
        """
        MLP.__init__(
            self,
            input_size,
            ann_structure,
            hidden_activation,
            hidden_activation_args,
            use_batch_norm,
            final_layer_activation,
            final_activation_args,
            dropout,
        )
        EWCContinualLearner.__init__(
            self, ewc_lambda, gamma, online, fisher_n, EWC_task_count
        )
