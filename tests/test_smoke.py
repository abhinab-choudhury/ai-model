"""Smoke tests — run: python -m pytest tests/ -q   (or plain python tests/test_smoke.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import clean_text, normalize_label, tokenize  # noqa: E402


def test_clean():
    assert "user" in clean_text("@john check https://x.com #Hate")
    assert tokenize("Hello, WORLD!") == ["hello", "world"]


def test_multilingual():
    assert tokenize("यह एक परीक्षण है")                # Devanagari preserved
    assert "straße" in tokenize("Die Straße ist lang")  # German preserved


def test_labels():
    assert normalize_label("OFF") == 1 and normalize_label("HOF") == 1
    assert normalize_label("NOT") == 0 and normalize_label("NONE") == 0
    assert normalize_label("UNKNOWN") is None
    # v3 languages: GermEval DE (OFFENSE/OTHER), Bengali hate 0/1, HatEval ES HS 0.0/1.0
    assert normalize_label("OFFENSE") == 1 and normalize_label("OTHER") == 0
    assert normalize_label(1) == 1 and normalize_label("1.0") == 1 and normalize_label("0.0") == 0


def test_model_shapes():
    try:
        import torch
    except ImportError:
        return  # torch not installed locally; fine on Lightning AI
    from src.model import CNNBiLSTM
    m = CNNBiLSTM(vocab_size=50, embed_dim=16, num_filters=8, lstm_hidden=16, num_layers=1)
    out = m(torch.randint(0, 50, (4, 20)))
    assert out.shape == (4, 2)
    # v4: explicit lengths (variable-length batch) must also work
    lengths = torch.tensor([20, 5, 1, 12])
    out2 = m(torch.randint(0, 50, (4, 20)), lengths)
    assert out2.shape == (4, 2)


def test_collate_trims_padding():
    try:
        import torch
    except ImportError:
        return
    from src.dataset import TextDataset, Vocab, collate_fn
    vocab = Vocab(["hello", "hate", "you"])
    ds = TextDataset(["hello you", "hate"], [0, 1], vocab, max_len=10)
    x, lengths, y = collate_fn([ds[0], ds[1]])
    assert x.shape == (2, 2) and lengths.tolist() == [2, 1] and y.tolist() == [0, 1]


if __name__ == "__main__":
    for name, fn in sorted({k: v for k, v in globals().items() if k.startswith("test_")}.items()):
        fn(); print(f"PASS {name}")
    print("all smoke tests passed")
