import torch
from clear.models.autoencoder import AutoEncoder


def test_autoencoder_init():
    input_size = 10
    ann_structure = [5, 3]
    ae = AutoEncoder(input_size, ann_structure)
    assert ae.input_size == input_size
    assert ae.ann_structure == [10, 5]
    assert isinstance(ae.encoder, torch.nn.Sequential)  # Should be a Sequential model


def test_autoencoder_encode():
    """Ensure the encoder outputs the correct shape."""
    input_size = 10
    ann_structure = [5, 4, 2, 3]
    ae = AutoEncoder(input_size, ann_structure)
    x = torch.randn(4, input_size)  # Batch of 4 samples
    encoded = ae.encode(x)
    assert encoded.shape == (
        4,
        ann_structure[-2],
    )  # Should match the second last layer (2)


def test_autoencoder_decode():
    """Ensure the decoder reconstructs the input shape correctly."""
    input_size = 12
    ann_structure = [5, 4, 3]
    ae = AutoEncoder(input_size, ann_structure)
    z = torch.randn(4, ann_structure[-1])  # Latent representation
    decoded = ae.decode(z)
    assert decoded.shape == (4, input_size)


def test_autoencoder_get_z():
    """Ensure the latent representation has the correct shape."""
    input_size = 10
    ann_structure = [5, 3, 2]
    ae = AutoEncoder(input_size, ann_structure)
    x = torch.randn(4, input_size)
    z = ae.get_z(x)
    assert z.shape == (4, ann_structure[-1])  # Should match the last layer (2)


def test_autoencoder_forward():
    """Ensure the forward pass reconstructs the input correctly."""
    input_size = 10
    ann_structure = [5, 3]
    ae = AutoEncoder(input_size, ann_structure)
    x = torch.randn(4, input_size)
    output = ae(x)
    assert output.shape == x.shape  # Should match the input shape


# Test that an invalid ANN structure raises an error. (Edge Case)
# Not implemented yet

"""
def test_autoencoder_invalid_structure():
    input_size = 10
    ann_structure = []
    with pytest.raises(ValueError):  # Adjust based on expected behavior
        AutoEncoder(input_size, ann_structure)
"""
