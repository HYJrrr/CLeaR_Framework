import torch
import torch.nn as nn
import pickle as pickle
import time


class DeviceDataLoader:
    """Wrap a dataloader to move data to a device"""

    def __init__(self, dl, device):
        self.dl = dl
        self.device = device

    def __iter__(self):
        """Yield a batch of data after moving it to device"""
        for b in self.dl:
            yield to_device(b, self.device)

    def __len__(self):
        """Number of batches"""
        return len(self.dl)


def get_default_device():
    """Pick GPU if available, else CPU"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")


def to_device(data, device):
    """Move tensor(s) to chosen device"""
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)


def np_to_dev(xx, device=None, dtype=torch.FloatTensor):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    return torch.from_numpy(xx).type(dtype).to(device)


def dev_to_np(xx):
    if isinstance(xx, tuple):
        return tuple([dev_to_np(xx_i) for xx_i in xx])
    if isinstance(xx, list):
        return [dev_to_np(xx_i) for xx_i in xx]
    return xx.cpu().detach().numpy()


def df_to_dev(xx, device=None):
    return np_to_dev(xx.values, device)


def xavier_init_normal(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
        m.bias.data.fill_(0.1)


def xavier_init_uniform(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.1)


def save_paramters_dict(name, parameters):
    with open(name + "_hyper_parameter.par", "wb") as f:
        pickle.dump(parameters, f, pickle.HIGHEST_PROTOCOL)


def load_parameters_dict(name):
    with open(name + "_hyper_parameter.par", "rb") as f:
        kwargs = pickle.load(f)

    return kwargs


def pickle_object(model, name):
    with open(name + ".pt", "wb") as f:
        pickle.dump(model, f, pickle.HIGHEST_PROTOCOL)


def save_model(
    model,
    name,
    include_time_stamp=False,
):
    """
    Stores a model and optionally adds a time stamp.
    """
    if include_time_stamp:
        name = "" + name + "_" + str(time.time())

    torch.save(model.state_dict(), name + ".pt")


def load_model(model, path_to_model, device=None):
    """
    Loads a model from the given path. Model is returned in eval mode.
    """
    path_to_model = path_to_model

    # model.load_state_dict(torch.load(path_to_model + '.pt', map_location=device))
    # For test, because EWC-related buffers are stored in the trained models.
    state_dict = torch.load(
        path_to_model + ".pt", map_location=device, weights_only=False
    )
    EWC_buffers_names = [key for key, values in state_dict.items() if "EWC" in key]
    for key in EWC_buffers_names:
        state_dict.pop(key)
    model.load_state_dict(state_dict, strict=False)

    if device is not None:
        model.to(device)
    model.eval()

    return model


def init_net(
    network_structure,
    hidden_activation,
    use_batch_norm,
    include_activation_final_layer=True,
    dropout=None,
    combine_to_sequential=False,
):
    net = []

    # assures compatibility between single tasks and multitasks
    if not isinstance(network_structure, list):
        network_structure = [network_structure]

    for idx, x in enumerate(network_structure):
        sub_net = [x]
        if idx != len(network_structure) - 1 or include_activation_final_layer:
            if hidden_activation is not None:
                sub_net.append(hidden_activation)
            # as batch norm aims to "control" the input to the next layer
            # it makes sense to do it after the activation to take the actual value
            # including the non-linear activation into account
            if use_batch_norm:
                sub_net.append(nn.BatchNorm1d(x.out_features))
            if dropout is not None:
                sub_net.append(nn.Dropout(dropout))
        if combine_to_sequential:
            net.append(nn.Sequential(*sub_net))
        else:
            net.extend(sub_net)

    return net


def freeze_params(model, n):
    """
    Excludes the parameters of all but the last n layers from gradient computation
     n: The number of layers not to be exluded from gradient computation
    """
    # freeze all parameters by excluding them from gradient computation
    for param in model.parameters():
        param.requires_grad = False

    # Reinclude the parameters of the last n layers to gradient computation
    layers = list(model.children())

    if n > len(layers) or n == -1:
        n = len(layers)  # relearn the whole network

    for i in range(1, n + 1):
        for param in layers[-i].parameters():
            param.requires_grad = True

    return model


def optimizer_to(optim, device):
    """
    Set torch optimizer to a specific device
    optim:  optimizer
    device: 'cpu' or 'cuda'

    """

    for param in optim.state.values():
        # Not sure there are any global tensors in the state dict
        if isinstance(param, torch.Tensor):
            param.data = param.data.to(device)
            if param._grad is not None:
                param._grad.data = param._grad.data.to(device)
        elif isinstance(param, dict):
            for subparam in param.values():
                if isinstance(subparam, torch.Tensor):
                    subparam.data = subparam.data.to(device)
                    if subparam._grad is not None:
                        subparam._grad.data = subparam._grad.data.to(device)

    for param_group in optim.param_groups:
        for param in param_group["params"]:
            if isinstance(param, torch.Tensor):
                param.data = param.data.to(device)
                if param._grad is not None:
                    param._grad.data = param._grad.data.to(device)
