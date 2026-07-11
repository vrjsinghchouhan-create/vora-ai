import math
import torch
from model.transformer import VoraTransformer, VoraConfig, count_parameters

def test_output_shape():
    # Build VoraConfig with a small block_size and model dimension for fast testing
    config = VoraConfig(
        vocab_size=100,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        ffn_hidden=64,
        dropout=0.0
    )
    model = VoraTransformer(config)
    model.eval()

    dummy_input = torch.randint(0, 100, (2, 32))
    with torch.no_grad():
        logits = model(dummy_input)

    assert logits.shape == (2, 32, 100), f"Expected shape (2, 32, 100), got {logits.shape}"


def test_causal_masking():
    # Confirm the model is causal
    # Feed two sequences that are identical except for the last token, and check
    # that logits for all positions EXCEPT the last one are identical between the two runs.
    config = VoraConfig(
        vocab_size=100,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        ffn_hidden=64,
        dropout=0.0
    )
    model = VoraTransformer(config)
    model.eval()

    # Create two sequences that differ only in the last token
    seq1 = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long)
    seq2 = torch.tensor([[10, 20, 30, 40, 99]], dtype=torch.long)

    with torch.no_grad():
        logits1 = model(seq1)
        logits2 = model(seq2)

    # logits shapes are (1, 5, 100)
    # The first 4 positions should be exactly identical
    logits1_prefix = logits1[0, :4, :]
    logits2_prefix = logits2[0, :4, :]

    # We use torch.allclose or torch.equal to assert identity
    assert torch.allclose(logits1_prefix, logits2_prefix, atol=1e-7), (
        "Logits at earlier positions differ when the last token is changed. "
        "The model is not causal!"
    )

    # Just as a sanity check, the last position should not be identical (or at least can differ)
    logits1_last = logits1[0, 4, :]
    logits2_last = logits2[0, 4, :]
    assert not torch.allclose(logits1_last, logits2_last, atol=1e-7), (
        "Logits at the last position are identical despite different input tokens at that position."
    )


def test_param_count():
    # Instantiate with the real default config (using vocab_size=8000 as in main block)
    config = VoraConfig(vocab_size=8000)
    model = VoraTransformer(config)

    total_params = count_parameters(model)
    assert 8_000_000 <= total_params <= 15_000_000, (
        f"Expected param count to be between 8,000,000 and 15,000,000. Got {total_params}"
    )


def test_loss_computation():
    config = VoraConfig(
        vocab_size=100,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        ffn_hidden=64,
        dropout=0.0
    )
    model = VoraTransformer(config)
    model.eval()

    dummy_input = torch.randint(0, 100, (2, 32))
    dummy_targets = torch.randint(0, 100, (2, 32))

    with torch.no_grad():
        logits, loss = model(dummy_input, dummy_targets)

    assert loss is not None, "Loss tensor was not returned when targets were provided"
    assert isinstance(loss, torch.Tensor), f"Expected loss to be a torch.Tensor, got {type(loss)}"

    loss_val = loss.item()
    assert math.isfinite(loss_val), f"Loss value is not finite: {loss_val}"
    assert loss_val > 0.0, f"Expected positive loss value, got {loss_val}"


def test_weight_tying():
    config = VoraConfig(
        vocab_size=100,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        ffn_hidden=64,
        dropout=0.0
    )
    model = VoraTransformer(config)

    # Assert model.transformer.wte.weight is model.lm_head.weight (same object)
    assert model.transformer.wte.weight is model.lm_head.weight, (
        "Weight tying failed: transformer.wte.weight and lm_head.weight are not the same object."
    )
