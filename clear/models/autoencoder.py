import torch
from clear.base import EWCContinualLearner
from clear.base.model_base import MetaCLeaRModel
from clear.base.representation_base import RepresentationLearner
import copy
from torch.autograd import Variable
import torch.nn as nn
from clear.utils.utils_pytorch import init_net


class AutoEncoder(MetaCLeaRModel, RepresentationLearner):
    """
    Module of implementing the vanilla autoencoder.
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
        :param ann_structure: list, the structure of the encoder, including the size of the latent representation
                              and excluding the input size.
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
        RepresentationLearner.__init__(self)

        self.input_size = input_size
        self.hidden_activation = self.str2act(hidden_activation, hidden_activation_args)
        self.output_activation = self.str2act(
            final_layer_activation, final_activation_args
        )

        self.ann_structure = copy.copy(ann_structure)
        self.input_size = input_size
        self.ann_structure.insert(0, self.input_size)
        self.representation_size = self.ann_structure[-1]
        del self.ann_structure[-1]

        self.network_structure_encoder = self.ann_structure.copy()
        self.network_structure_decoder = [ls for ls in reversed(self.ann_structure)]

        self.network_structure_encoder = [
            nn.Linear(x, y)
            for x, y in zip(
                self.network_structure_encoder[0:-1], self.network_structure_encoder[1:]
            )
        ]
        self.network_structure_decoder = [
            nn.Linear(x, y)
            for x, y in zip(
                self.network_structure_decoder[0:-1], self.network_structure_decoder[1:]
            )
        ]

        self.encoder = init_net(
            self.network_structure_encoder,
            self.hidden_activation,
            use_batch_norm,
            dropout=dropout,
        )
        self.decoder = init_net(
            self.network_structure_decoder,
            self.hidden_activation,
            use_batch_norm,
            include_activation_final_layer=False,
            dropout=dropout,
        )

        if self.output_activation is not None:
            self.decoder.append(self.output_activation)

        self.encoder = nn.Sequential(*self.encoder)
        self.decoder = nn.Sequential(*self.decoder)
        self.representation_layer_in = nn.Linear(
            self.ann_structure[-1], self.representation_size
        )
        self.representation_layer_out = nn.Linear(
            self.representation_size, self.ann_structure[-1]
        )

        self.n_gpu = torch.cuda.device_count()

        self.freeze_mode = False

    def encode(self, x):
        """
        Return the output of the encoder (i.e., the input of the latent representation layer)
        """
        x = self.encoder(x)
        return x

    def decode(self, z):
        """
        Decode the latent representation.
        """
        x = self.representation_layer_out(z)
        x = self.decoder(x)
        return x

    def get_z(self, x):
        """
        Encode the input x to the latent representation z.
        x: array-like input, shape=[n_samples, n_features]
        """
        z = self.encode(x)
        z = self.representation_layer_in(z)
        return z

    def forward(self, x):
        """
        Forward propagation from the input of the encoder to the output of the decoder.
        x: array-like input, shape=[n_samples, n_features]
        """
        z = self.get_z(x)
        x = self.decode(z)

        return x

    def trace(self, x):
        """
        Trace the details of the neural network evolution in each training epoch, i.e., storing the output of each
        hidden neuron over epochs.
        :param x: torch.tensor, the samples of tracing inputs
        :return: Outputs of the hidden layers (encoder, latent layer, and decoder)
        """
        hiddens_encoder = []
        hiddens_decoder = []
        hiddens_latent = []
        # Outputs of the encoder hidden layers
        for layer in self.encoder:
            x = layer(x)
            if isinstance(layer, nn.Linear):
                hiddens_encoder.append(x)
        # Outputs of the latent layer
        x = self.representation_layer_in(x)
        hiddens_latent.append(x)
        # Outputs of the decoder hidden layers
        x = self.representation_layer_out(x)
        hiddens_decoder.append(x)
        for layer in self.decoder:
            x = layer(x)
            if isinstance(layer, nn.Linear):
                hiddens_decoder.append(x)

        return hiddens_encoder, hiddens_latent, hiddens_decoder[:-1]

    def freeze_encoder(self, flag=False):
        """
        Freeze all parameters in encoder after pre training.
        If flag is true, the encoder is freeze, i.e., the gradients of the encoder are not required.
        """

        self.freeze_mode = flag
        for para in self.encoder.parameters():
            if flag:
                para.requires_grad = False
            else:
                para.requires_grad = True

    def update(self, x):
        """
        update itself if uncertainty is over the default threshold. Different from the updating triggered according to
        the novelty buffer, this condition is dependent on the uncertainty of the prediction.
        This question regarding multi-trigger-condition is remaining.
        """
        pass


class VariationalAutoEncoder(AutoEncoder):
    """
    Module of implementing the variational autoencoder.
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
        :param ann_structure: list, the structure of the encoder, including the size of the latent representation
                              and excluding the input size.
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
        AutoEncoder.__init__(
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

        self.en_mu = nn.Linear(self.ann_structure[-1], self.representation_size)
        self.en_std = nn.Linear(self.ann_structure[-1], self.representation_size)

        self.de1 = nn.Linear(self.representation_size, self.ann_structure[-1])

    def encode(self, x):
        """Encode a batch of samples, and return posterior parameters for each point."""
        #         h1 = self.act_func(self.en1(x))
        h1 = self.encoder(x)

        return self.en_mu(h1), self.en_std(h1)

    def decode(self, z):
        """Decode a batch of latent variables"""
        h2 = self.de1(z)
        return self.decoder(h2)

    def reparam(self, mu, logvar):
        """
        Reparameterisation trick to sample z values.
        This is stochastic during training,  and returns the mode during evaluation.
        """

        if self.training:
            # convert logarithmic variance to standard deviation representation
            std = logvar.mul(0.5).exp_()
            # create normal distribution as large as the data
            eps = Variable(std.data.new(std.size()).normal_())
            # scale by learned mean and standard deviation: z=(mu+0)+((std)^0.5*1), (0,1)~normal distribution
            return eps.mul(std).add_(mu)
        else:
            return mu

    def get_z(self, x):
        """Encode a batch of data points, x, into their z representations."""

        mu, logvar = self.encode(x)  # .view(-1, self.input_size))
        return self.reparam(mu, logvar)

    def compute_kl_loss(self, mu, logvar):

        var = torch.exp(logvar)
        if len(var.shape) == 1:
            return 0.5 * (var + mu**2 - 1 - logvar).sum()  # Single sample
        else:
            return (
                0.5 * (var + mu**2 - 1 - logvar).sum(dim=1).mean()
            )  # multiple samples

    def forward(self, x):
        """Takes a batch of samples, encodes them, and then decodes them again to compare."""

        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)

        self.kl_loss = (
            self.compute_kl_loss(mu, logvar)
            if self.training
            else self.compute_kl_loss(mu, logvar).detach()
        )

        return self.decode(z)

    def predict(self, x):
        """
        reconstruct the input at the decoder's output layer.
        x: torch.tensor, the input data
        :return:
        """
        mode = self.training
        self.eval()

        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        prediction = self.decode(z)

        self.train(mode)

        return prediction

    def freeze_encoder(self, flag=False):
        """
        Freeze all parameters in encoder after pre training.
        If flag is true, the encoder is freeze, i.e., the gradients of the encoder are not required.
        """

        self.frozen_flag = flag
        for param in self.encoder.parameters():
            param.requires_grad = not flag

        for param in self.en_mu.parameters():
            param.requires_grad = not flag

        for param in self.en_std.parameters():
            param.requires_grad = not flag

    def update(self, x):
        # update itself if uncertainty is over the default threshold
        pass


class AEEWC(AutoEncoder, EWCContinualLearner):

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
        AutoEncoder.__init__(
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


class VAEEWC(VariationalAutoEncoder, EWCContinualLearner):
    """
    Module of implementing the variational autoencoder.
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
        :param ann_structure: list, the structure of the encoder, including the size of the latent representation
                              and excluding the input size.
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
        VariationalAutoEncoder.__init__(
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
            ewc_lambda, gamma, online, fisher_n, EWC_task_count
        )
