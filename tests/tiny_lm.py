"""A tiny random Qwen3 and a byte-level chat tokenizer, built offline, for CPU tests of the
inference worker. Same architecture family, dtype and LoRA targets as the real model."""

from __future__ import annotations

import threading

import torch

from weightdb.models import LoraSettings, ModelConfig

SLUG = "tiny"
CONFIG = ModelConfig(
    slug=SLUG,
    hf_id="tiny-random-qwen3",
    revision="none",
    dtype="bfloat16",
    lora=LoraSettings(
        r=4,
        alpha=8,
        dropout=0.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    ),
)
CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def tokenizer():
    """One token per byte, plus the ChatML special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tok.decoder = decoders.ByteLevel()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
        chat_template=CHAT_TEMPLATE,
    )


def hf_config(vocab_size: int = 259):
    from transformers import Qwen3Config

    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        tie_word_embeddings=False,
    )


def model(seed: int = 0, dtype: torch.dtype = torch.bfloat16):
    """The same weights for the same seed. Leaves the global RNG alone."""
    from transformers import Qwen3ForCausalLM

    tok = tokenizer()
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        m = Qwen3ForCausalLM(hf_config(len(tok))).to(dtype).eval()
    m.generation_config.eos_token_id = tok.eos_token_id
    m.generation_config.pad_token_id = tok.pad_token_id
    return m


def load(slug: str, device: torch.device):
    """A LoraGenerator loader: the tiny model on `device`, whatever slug is asked for."""
    return CONFIG, model().to(device), tokenizer()


class Pause:
    """Stops chosen threads inside their second forward pass (the first decode step)
    until released, so another thread can act while their answers are half written."""

    def __init__(self, model, timeout: float = 30) -> None:
        self.timeout = timeout
        self.reached: dict[str, threading.Event] = {}
        self.release: dict[str, threading.Event] = {}
        self.calls: dict[str, int] = {}
        model.lm_head.register_forward_hook(self._hook)

    def thread(self, name, target):
        self.reached[name], self.release[name] = threading.Event(), threading.Event()
        return threading.Thread(target=target, name=name)

    def _hook(self, module, args, output):
        name = threading.current_thread().name
        if name in self.release:
            self.calls[name] = self.calls.get(name, 0) + 1
            if self.calls[name] == 2:
                self.reached[name].set()
                assert self.release[name].wait(self.timeout)
