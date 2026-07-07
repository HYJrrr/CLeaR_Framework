import torch
from clear.models.autoencoder import VariationalAutoEncoder


def test_variational_autoencoder_encode():
    """Ensure the encoder outputs the correct shape."""
    input_size = 10
    ann_structure = [5, 3]
    vae = VariationalAutoEncoder(input_size, ann_structure)
    x = torch.randn(4, input_size)
    mu, logvar = vae.encode(x)
    assert mu.shape == (4, ann_structure[-1])
    assert logvar.shape == (4, ann_structure[-1])


def test_variational_autoencoder_compute_kl_loss():
    """Ensure KL divergence loss is computed correctly."""
    vae = VariationalAutoEncoder(input_size=10, ann_structure=[5, 3])
    mu = torch.zeros(1, 3)  # Single sample
    logvar = torch.zeros(1, 3)
    loss = vae.compute_kl_loss(mu, logvar)
    assert (
        isinstance(loss.item(), float) and loss.item() >= 0
    )  # Ensure non-negative loss
    mu_batch = torch.zeros(4, 3)  # Batch
    logvar_batch = torch.zeros(4, 3)
    loss_batch = vae.compute_kl_loss(mu_batch, logvar_batch)
    assert isinstance(loss_batch.item(), float) and loss_batch.item() >= 0


def test_variational_autoencoder_predict():
    """Ensure the prediction reconstructs the input shape correctly."""
    input_size = 10
    ann_structure = [5, 3]
    vae = VariationalAutoEncoder(input_size, ann_structure)
    x = torch.randn(4, input_size)
    prediction = vae.predict(x)
    assert prediction.shape == x.shape  # Should match the input shape


def test_variational_autoencoder_freeze_encoder():
    """Ensure freezing the encoder works correctly."""
    input_size = 10
    ann_structure = [5, 3]
    vae = VariationalAutoEncoder(input_size, ann_structure)
    vae.freeze_encoder(True)
    for param in vae.encoder.parameters():  # Ensure encoder parameters are frozen
        assert not param.requires_grad
    for param in vae.en_mu.parameters():  # Ensure mu parameters are frozen
        assert not param.requires_grad
    for param in vae.en_std.parameters():  # Ensure std parameters are frozen
        assert not param.requires_grad
