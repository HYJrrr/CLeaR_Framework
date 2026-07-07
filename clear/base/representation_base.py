import abc


class RepresentationLearner(metaclass=abc.ABCMeta):
    """
    Abstract base class for representation learning modules (e.g., Autoencoders).
    """

    def __init__(self):
        pass

    @abc.abstractmethod
    def encode(self, x):
        pass

    @abc.abstractmethod
    def decode(self, z):
        pass

    @abc.abstractmethod
    def get_z(self, x):
        pass

    @abc.abstractmethod
    def freeze_encoder(self, flag=False):
        pass
