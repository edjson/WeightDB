"""Which layers the worker adapts and how it encodes prompts, for every form a model config
can take: LoRA targets as module names or as one regex, and tokenizers that add a BOS. And how a
shard goes into the weights for one answer and out again, whatever stops the answer."""

import dataclasses
import itertools
import sys
import threading
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import tiny_lm  # noqa: E402
from torch import nn  # noqa: E402
from weightdb.prompts import render, student_messages  # noqa: E402
from weightdb.serve import ShardRef  # noqa: E402
from weightdb.serve.lora import (  # noqa: E402
    LoadedShard,
    TargetWeights,
    lora_shapes,
    peft_config,
    peft_merged,
    target_layers,
)
from weightdb.serve.random_shards import write_random_shard  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402
from weightdb.shards import load_shard, shard_path  # noqa: E402

# The language model's layers only, as Gemma's config picks them. The tower's paths contain
# this pattern too, so only a whole-path match keeps them out.
REGEX = r"model\.layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj)"
TOWER_Q = "audio_tower.model.layers.0.self_attn.q_proj"
REGEX_CONFIG = dataclasses.replace(
    tiny_lm.CONFIG, lora=dataclasses.replace(tiny_lm.CONFIG.lora, target_modules=REGEX)
)
TIMEOUT = 10


def with_tower():
    """The tiny model plus a tower whose layers have the language model's leaf names."""
    model = tiny_lm.model()
    attn = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "v_proj": nn.Linear(8, 8)})
    model.audio_tower = nn.ModuleDict(
        {"model": nn.ModuleDict({"layers": nn.ModuleList([nn.ModuleDict({"self_attn": attn})])})}
    )
    return model


def peft_targets(model, lora):
    from peft import get_peft_model, get_peft_model_state_dict

    keys = get_peft_model_state_dict(get_peft_model(model, peft_config(lora)))
    return {k.removeprefix("base_model.model.").rsplit(".lora_", 1)[0] for k in keys}


def target_paths(model, target_modules):
    return [layer.path for layer in target_layers(model, target_modules)]


def test_a_regex_adapts_the_layers_peft_adapts_and_no_tower_layer():
    paths = target_paths(with_tower(), REGEX)
    assert set(paths) == peft_targets(with_tower(), REGEX_CONFIG.lora)
    assert len(paths) == 2 * 7 and not any("tower" in p for p in paths)
    # Module names reach into the tower, the case the regex exists for.
    assert TOWER_Q in target_paths(with_tower(), tiny_lm.CONFIG.lora.target_modules)


def test_a_regex_must_match_the_whole_path_as_in_peft():
    with pytest.raises(ValueError, match="no module matches"):
        target_paths(with_tower(), "q_proj")
    assert target_paths(with_tower(), r".*\.q_proj") == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.1.self_attn.q_proj",
        TOWER_Q,
    ]


def test_a_model_whose_config_picks_layers_by_regex_answers_as_peft_does(tmp_path):
    gen = LoraGenerator(
        root=tmp_path, device="cpu", load_base=lambda slug, device: (REGEX_CONFIG, with_tower(), tiny_lm.tokenizer())
    )
    base = gen.base(tiny_lm.SLUG)
    ref = ShardRef(tiny_lm.SLUG, 0, 1)
    write_random_shard(REGEX_CONFIG, lora_shapes(base.targets, REGEX_CONFIG.lora.r), 0, 1, tmp_path, b_std=0.05)
    messages = student_messages("Where was Ada Lovelace born?")

    tensors, _ = load_shard(shard_path(tiny_lm.SLUG, 0, 1, tmp_path))
    peft_model = peft_merged(with_tower(), tensors, REGEX_CONFIG.lora)
    tok = tiny_lm.tokenizer()
    enc = tok(render(tok, messages), return_tensors="pt", add_special_tokens=False)
    out = peft_model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
    want = tuple(out[0, enc.input_ids.shape[1] :].tolist())

    assert gen.generate(messages, base_model=tiny_lm.SLUG, shard=ref, max_new_tokens=8).token_ids == want


def two_layers():
    """Answers from a model with two target layers, on the shard asked for or on none."""
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)).requires_grad_(False)
    weights = TargetWeights(target_layers(model, ("0", "1")))
    x = torch.ones(1, 4)
    return lambda shard: weights.run(shard, lambda: model(x))


def loaded(fill, rows=(4, 4)):
    """A shard for those two layers. It does not fit a layer whose rows are not 4."""
    return LoadedShard(tuple((torch.full((1, 4), fill), torch.ones(n, 1)) for n in rows), 1.0, 0)


def test_a_merge_that_fails_halfway_is_not_taken_for_the_shard_merged_before():
    answer, good = two_layers(), loaded(0.5)
    want = answer(good)
    with pytest.raises(RuntimeError):
        answer(loaded(9.0, rows=(4, 3)))
    assert torch.equal(answer(good), want)


def test_answers_on_one_shard_merge_it_once_until_another_shard_is_asked():
    answer, shard = two_layers(), loaded(0.5)
    want = answer(shard)
    for a, _ in shard.weights:
        a.fill_(9.0)  # only another merge would read this
    answer(None)
    assert torch.equal(answer(shard), want)
    answer(loaded(1.0))
    assert not torch.equal(answer(shard), want)


def test_the_shard_merged_last_gives_its_memory_back_when_it_is_dropped():
    answer, shard = two_layers(), loaded(0.5)
    answer(shard)
    left = weakref.ref(shard)
    del shard
    assert left() is None


def ctrl_c(point, call):
    """Run `call` with a Ctrl-C at the point-th place where Python takes one, on entering a function
    or after a function written in C. The KeyboardInterrupt, or None if there are fewer places."""
    passed = 0

    def press(frame, event, arg):
        nonlocal passed
        passed += event in ("call", "c_return")
        if passed == point:
            raise KeyboardInterrupt

    try:
        sys.setprofile(press)
        call()
    except KeyboardInterrupt as e:
        return e
    finally:
        sys.setprofile(None)
    return None


def in_time(call):
    """What `call` returns on a thread of its own. Fails if it waits forever."""
    got = []
    thread = threading.Thread(target=lambda: got.append(call()), daemon=True)
    thread.start()
    thread.join(TIMEOUT)
    assert got, "the model's turn was never given back"
    return got[0]


def test_ctrl_c_at_any_point_of_an_answer_leaves_the_next_one_right():
    answer, one, other = two_layers(), loaded(0.5), loaded(9.0)
    want = {shard: answer(shard) for shard in (None, one, other)}
    for following in want:
        for point in itertools.count(1):
            answer(other)  # so the answer that is interrupted has to merge
            stopped = ctrl_c(point, lambda: answer(one))
            if stopped is None:
                break
            # `stopped` keeps the traceback alive, as the interactive prompt keeps its last one.
            assert torch.equal(in_time(lambda: answer(following)), want[following]), point
        assert point > 30


def test_the_prompt_is_encoded_as_rendered_with_no_second_bos(tmp_path):
    from tokenizers import processors

    tok = tiny_lm.tokenizer()
    bos = tok.convert_tokens_to_ids("<|im_start|>")
    tok.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="<|im_start|> $A", special_tokens=[("<|im_start|>", bos)]
    )
    model = tiny_lm.model()
    seen = []
    model.register_forward_pre_hook(lambda m, args, kwargs: seen.append(kwargs["input_ids"]), with_kwargs=True)
    gen = LoraGenerator(root=tmp_path, device="cpu", load_base=lambda slug, device: (tiny_lm.CONFIG, model, tok))
    messages = student_messages("Where was Ada Lovelace born?")
    gen.generate(messages, base_model=tiny_lm.SLUG, max_new_tokens=1)

    text = render(tok, messages)
    assert text.startswith("<|im_start|>") and tok(text).input_ids[:2] == [bos, bos]
    assert seen[0][0].tolist() == tok(text, add_special_tokens=False).input_ids
