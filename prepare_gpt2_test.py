from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

root = Path(".tmp-gpt2-conv1d-test")
model_dir = root / "model"
model_dir.mkdir(parents=True, exist_ok=True)

vocab = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[BOS]": 2,
    "[EOS]": 3,
    "hello": 4,
    "world": 5,
    "this": 6,
    "is": 7,
    "a": 8,
    "test": 9,
}

backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
backend.pre_tokenizer = Whitespace()

tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    unk_token="[UNK]",
    pad_token="[PAD]",
    bos_token="[BOS]",
    eos_token="[EOS]",
)

tokenizer.save_pretrained(model_dir)

config = GPT2Config(
    vocab_size=len(vocab),
    n_positions=32,
    n_embd=16,
    n_layer=1,
    n_head=2,
    bos_token_id=2,
    eos_token_id=3,
    pad_token_id=0,
)

model = GPT2LMHeadModel(config)
model.save_pretrained(model_dir, safe_serialization=True)

dataset = root / "dataset.jsonl"
dataset.write_text(
    '{"text":"hello world"}\n'
    '{"text":"this is a test"}\n'
    '"hello test"\n',
    encoding="utf-8",
)

print("Modelo:", model_dir.resolve())
print("Dataset:", dataset.resolve())
print("Vocabulário:", len(vocab))
print("Modelo salvo com sucesso.")
