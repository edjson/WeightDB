"""The inference worker on a tiny random model, on the CPU: its answers equal those of a fresh
model peft merged the same shard into, its shard cache, and questions from many threads."""

import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

import tiny_lm  # noqa: E402
from weightdb.prompts import render, student_messages  # noqa: E402
from weightdb.serve import Generator, ShardLoadError, ShardRef  # noqa: E402
from weightdb.serve.lora import lora_shapes, peft_merged  # noqa: E402
from weightdb.serve.random_shards import random_lora, write_random_shard  # noqa: E402
from weightdb.serve.reader import ShardReader  # noqa: E402
from weightdb.serve.worker import LoraGenerator  # noqa: E402
from weightdb.shards import load_shard, read_shard_metadata, save_shard, shard_path  # noqa: E402

SLUG = tiny_lm.SLUG
QUESTIONS = ("Where was Ada Lovelace born?", "What is the capital of France?")
NEW_TOKENS = 8
TIMEOUT = 30
S0, S1, S2 = (ShardRef(SLUG, i, 1) for i in range(3))
S0_V2 = ShardRef(SLUG, 0, 2)
SHARDS = (S0, S1, S2, S0_V2)
B_STD = 0.05


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    # The model is tiny: more threads only add contention.
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    base = worker(tmp_path_factory.mktemp("none")).base(SLUG)
    return lora_shapes(base.targets, tiny_lm.CONFIG.lora.r)


@pytest.fixture(scope="module")
def root(tmp_path_factory, shapes):
    root = tmp_path_factory.mktemp("shards")
    for ref in SHARDS:
        write_random_shard(tiny_lm.CONFIG, shapes, ref.shard_id, ref.version, root, b_std=B_STD)
    return root


def peft_model(root, ref):
    tensors, _ = load_shard(shard_path(SLUG, ref.shard_id, ref.version, root))
    return peft_merged(tiny_lm.model(), tensors, tiny_lm.CONFIG.lora)


@pytest.fixture(scope="module")
def expected(root):
    """(question, shard or None) -> greedy tokens from a fresh base model, alone or with the
    shard merged into it by peft."""
    tok = tiny_lm.tokenizer()

    def greedy(m, question):
        enc = tok(render(tok, student_messages(question)), return_tensors="pt", add_special_tokens=False)
        out = m.generate(
            **enc,
            max_new_tokens=NEW_TOKENS,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        return tuple(out[0, enc.input_ids.shape[1] :].tolist())

    want = {(q, None): greedy(tiny_lm.model(), q) for q in QUESTIONS}
    for ref in SHARDS:
        merged = peft_model(root, ref)
        want |= {(q, ref): greedy(merged, q) for q in QUESTIONS}
    return want


class Loader:
    """Loads the tiny model for any slug, slowly, counting the loads."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.loads = 0
        self.delay_s = delay_s

    def __call__(self, slug, device):
        time.sleep(self.delay_s)
        self.loads += 1
        return tiny_lm.load(slug, device)


def worker(root, cache_size=8, loader=None):
    return LoraGenerator(root=root, cache_size=cache_size, device="cpu", load_base=loader or tiny_lm.load)


def ask(gen, shard, question=QUESTIONS[0]):
    return gen.generate(student_messages(question), base_model=SLUG, shard=shard, max_new_tokens=NEW_TOKENS)


def test_the_worker_adapts_exactly_the_layers_peft_adapts(root, shapes):
    targets = worker(root).base(SLUG).targets
    assert {f"base_model.model.{t.path}.lora_{part}.weight" for t in targets for part in "AB"} == set(shapes)


def test_answers_match_a_fresh_peft_model_token_for_token(root, expected):
    for q in QUESTIONS:
        answers = [expected[q, ref] for ref in (None, *SHARDS)]
        assert len(set(answers)) == len(answers), "every shard must change the answer"

    gen = worker(root, cache_size=2)
    assert isinstance(gen, Generator)
    # A, B, A; evictions and reloads; two versions of one shard in a row; the base model again.
    order = [None, S0, S0_V2, S0, S1, S0, S2, S0_V2, S1, S0, None]
    for q in QUESTIONS:
        for ref in order:
            g = ask(gen, ref, q)
            assert g.token_ids == expected[q, ref], (q, ref)
            assert g.new_tokens == len(g.token_ids) and g.latency_ms > 0


def test_next_token_logits_pick_the_first_token_generate_answers_with(root, expected):
    gen = worker(root, cache_size=2)
    for q in QUESTIONS:
        for ref in (None, *SHARDS):
            logits = gen.next_token_logits(student_messages(q), base_model=SLUG, shard=ref)
            assert logits.dtype == torch.float32 and logits.device.type == "cpu"
            assert logits.shape == (len(tiny_lm.tokenizer()),)
            assert int(logits.argmax()) == expected[q, ref][0], (q, ref)


def test_logits_equal_a_model_peft_merged_the_shard_into_bit_for_bit(root):
    gen = worker(root)
    messages = student_messages(QUESTIONS[0])
    tok = tiny_lm.tokenizer()
    enc = tok(render(tok, messages), return_tensors="pt", add_special_tokens=False)

    def logits(shard):
        return gen.next_token_logits(messages, base_model=SLUG, shard=shard)

    alone = logits(None)
    for ref in (S0, S1, S0):
        with torch.inference_mode():
            want = peft_model(root, ref)(**enc).logits[0, -1].float()
        assert torch.equal(logits(ref), want), ref
        assert torch.equal(logits(None), alone), "a shard answer must leave the base model as it was"


@pytest.mark.parametrize(
    "mode", [torch.inference_mode, lambda: torch.autocast("cpu", dtype=torch.bfloat16)], ids=["inference", "autocast"]
)
def test_a_question_asked_in_another_torch_mode_leaves_the_next_ones_right(root, expected, mode):
    def logits(gen, shard):
        return gen.next_token_logits(student_messages(QUESTIONS[0]), base_model=SLUG, shard=shard)

    ordinary, gen = worker(root), worker(root)
    with mode():
        logits(gen, S0)
    for ref in (S0, S1, S0, None):
        assert ask(gen, ref).token_ids == expected[QUESTIONS[0], ref], ref
        assert torch.equal(logits(gen, ref), logits(ordinary, ref)), ref


def test_a_hit_never_touches_the_disk_and_a_miss_does(root, expected, tmp_path):
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    gen = worker(tmp_path)
    assert ask(gen, None).cache_hit is None
    assert ask(gen, S0).cache_hit is False
    for ref in (S0, S1):
        shard_path(SLUG, ref.shard_id, ref.version, tmp_path).unlink()
    g = ask(gen, S0)
    assert (g.cache_hit, g.token_ids) == (True, expected[QUESTIONS[0], S0])
    with pytest.raises(ShardLoadError, match="FileNotFoundError"):
        ask(gen, S1)


def test_the_reader_returns_what_load_shard_returns(root):
    reader = ShardReader("cpu")
    path = shard_path(SLUG, 0, 1, root)
    got, meta = reader.read(path)
    reader.read(shard_path(SLUG, 1, 1, root))
    want, want_meta = load_shard(path)
    assert meta == want_meta and sorted(got) == sorted(want)
    assert all(got[k].dtype == want[k].dtype and torch.equal(got[k], want[k]) for k in want)


@pytest.mark.parametrize("module", ["worker", "reader"])
def test_a_file_that_is_replaced_between_two_reads_of_it_is_refused(tmp_path, shapes, monkeypatch, module):
    """Its metadata was that of the right file, and its tensors would be those of the wrong one."""
    path = write(tmp_path / "right", 0, random_lora(shapes, seed=1), database="right")
    wrong = write(tmp_path / "wrong", 0, random_lora(shapes, seed=2), database="wrong")

    def then_replace_it(path):
        meta = read_shard_metadata(path)
        wrong.replace(path)
        return meta

    gen = worker(tmp_path / "right")
    monkeypatch.setattr(f"weightdb.serve.{module}.read_shard_metadata", then_replace_it)
    with pytest.raises(ShardLoadError, match=f"ValueError.*{path} was replaced while it was read"):
        ask(gen, S0)


def test_a_miss_evicts_the_least_recently_used_version(root, shapes):
    gen = worker(root, cache_size=2)
    for ref, hit in [(S0, False), (S1, False), (S0, True), (S2, False)]:
        assert ask(gen, ref).cache_hit is hit
    info = gen.cache_info()
    assert info.versions == [S0, S2]
    assert ask(gen, S1).cache_hit is False
    info = gen.cache_info()
    assert info.versions == [S2, S1]
    assert (info.stats.hits, info.stats.misses, info.stats.evictions) == (1, 4, 2)
    per_version = sum(torch.Size(s).numel() for s in shapes.values()) * 4  # float32
    assert info.nbytes == 2 * per_version


def test_preload_fills_the_cache_without_answering(root, expected):
    gen = worker(root, cache_size=2)
    assert gen.preload(S0) is True
    assert gen.preload(S0) is False
    g = ask(gen, S0)
    assert (g.cache_hit, g.token_ids) == (True, expected[QUESTIONS[0], S0])
    gen.preload(S1)
    gen.preload(S2)
    assert gen.cache_info().versions == [S1, S2]


def test_a_released_version_loads_again_on_the_next_question(root, expected):
    gen = worker(root)
    gen.preload(S0)
    gen.preload(S1)
    assert gen.release(S0) is True
    assert gen.release(S0) is False
    assert gen.cache_info().versions == [S1]
    g = ask(gen, S0)
    assert (g.cache_hit, g.token_ids) == (False, expected[QUESTIONS[0], S0])


def test_a_version_loaded_again_answers_from_the_file_it_was_loaded_from(root, expected, tmp_path):
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    gen = worker(tmp_path)
    assert ask(gen, S0).token_ids == expected[QUESTIONS[0], S0]
    gen.release(S0)
    path = shard_path(SLUG, 0, 1, tmp_path)
    other, _ = load_shard(shard_path(SLUG, 1, 1, root))
    path.unlink()
    write(tmp_path, 0, other)
    assert ask(gen, S0).token_ids == expected[QUESTIONS[0], S1]


def test_a_question_that_fails_leaves_the_model_ready_for_the_next(root, expected):
    gen = worker(root)

    def fail(*_):
        raise RuntimeError("out of memory")

    hook = gen.base(SLUG).model.lm_head.register_forward_hook(fail)
    with pytest.raises(RuntimeError, match="out of memory"):
        ask(gen, S0)
    hook.remove()
    assert ask(gen, None).token_ids == expected[QUESTIONS[0], None]
    assert ask(gen, S0).token_ids == expected[QUESTIONS[0], S0]


def test_each_base_model_loads_once_even_when_threads_race(root):
    loader = Loader(delay_s=0.2)
    gen = worker(root, loader=loader)
    threads = [threading.Thread(target=gen.base, args=(SLUG,)) for _ in range(4)]
    threads.append(threading.Thread(target=ask, args=(gen, S0)))
    for t in threads:
        t.start()
    for t in threads:
        t.join(TIMEOUT)
    ask(gen, None)
    ask(gen, S1)
    assert loader.loads == 1


def test_an_answer_in_flight_finishes_on_its_version(root, expected):
    gen = worker(root, cache_size=1)
    pause = tiny_lm.Pause(gen.base(SLUG).model)
    old, new = S0, S0_V2
    got = {}
    t = pause.thread("old", lambda: got.update(old=ask(gen, old)))
    t.start()
    assert pause.reached["old"].wait(TIMEOUT)
    # Halfway through the answer on `old`: the next version loads and `old` is evicted.
    assert gen.preload(new) is True
    assert gen.cache_info().versions == [new]
    pause.release["old"].set()
    t.join(TIMEOUT)
    assert got["old"].token_ids == expected[QUESTIONS[0], old]
    assert ask(gen, new).token_ids == expected[QUESTIONS[0], new]


def test_a_question_waits_for_the_answer_in_flight(root, expected):
    gen = worker(root)
    pause = tiny_lm.Pause(gen.base(SLUG).model)
    got = {}
    messages = student_messages(QUESTIONS[1])
    first = pause.thread("first", lambda: got.update(first=ask(gen, S0)))
    others = [
        threading.Thread(target=lambda: got.update(shard=ask(gen, S1, QUESTIONS[1]))),
        threading.Thread(target=lambda: got.update(alone=ask(gen, None, QUESTIONS[1]))),
        threading.Thread(
            target=lambda: got.update(logits=gen.next_token_logits(messages, base_model=SLUG, shard=S2))
        ),
    ]
    first.start()
    assert pause.reached["first"].wait(TIMEOUT)
    # `first` sits mid-answer. Neither another shard nor the base model may run on its weights.
    for t in others:
        t.start()
    time.sleep(0.3)
    assert not got
    pause.release["first"].set()
    for t in (first, *others):
        t.join(TIMEOUT)
    assert got["first"].token_ids == expected[QUESTIONS[0], S0]
    assert got["shard"].token_ids == expected[QUESTIONS[1], S1]
    assert got["alone"].token_ids == expected[QUESTIONS[1], None]
    assert int(got["logits"].argmax()) == expected[QUESTIONS[1], S2][0]


def test_on_turn_comes_after_the_answer_in_flight_and_can_end_the_call(root, expected):
    gen = worker(root)
    model = gen.base(SLUG).model
    pause = tiny_lm.Pause(model)
    ran, turns = [], []
    model.lm_head.register_forward_hook(lambda *_: ran.append(threading.current_thread().name))

    def refuse():
        turns.append("late")
        raise LookupError("too late")

    def late():
        with pytest.raises(LookupError, match="too late"):
            gen.generate(student_messages(QUESTIONS[0]), base_model=SLUG, shard=S1, on_turn=refuse)

    first = pause.thread("first", lambda: ask(gen, S0))
    waiting = threading.Thread(target=late, name="late")
    first.start()
    assert pause.reached["first"].wait(TIMEOUT)
    waiting.start()
    time.sleep(0.3)
    assert turns == []
    pause.release["first"].set()
    for t in (first, waiting):
        t.join(TIMEOUT)
    assert (turns, set(ran)) == (["late"], {"first"})
    assert ask(gen, S1).token_ids == expected[QUESTIONS[0], S1]


def test_questions_from_many_threads_each_get_their_own_shards_answer(root, expected):
    gen = worker(root, cache_size=2)
    jobs = [(q, ref) for q in QUESTIONS for ref in (None, *SHARDS)] * 3
    with ThreadPoolExecutor(6) as pool:
        answers = list(pool.map(lambda job: ask(gen, job[1], job[0]), jobs))
    assert [a.token_ids for a in answers] == [expected[job] for job in jobs]


def write(root, shard_id, tensors, **meta):
    meta = {"base_model": SLUG, "shard_id": shard_id, "version": 1, "kind": "random", **meta}
    return save_shard(shard_path(SLUG, shard_id, 1, root), tensors, meta)


def test_shards_that_do_not_fit_the_model_are_refused(tmp_path, shapes):
    good = random_lora(shapes, seed=1)
    a_key = next(k for k in good if ".lora_A." in k)
    write(tmp_path, 0, {**good, "base_model.model.lm_head.lora_A.weight": good[a_key].clone()})
    write(tmp_path, 1, {k: v for k, v in good.items() if k != a_key})
    write(tmp_path, 2, {**good, a_key: torch.zeros(2 * tiny_lm.CONFIG.lora.r, good[a_key].shape[1])})
    write(tmp_path, 3, good, lora_r=8)
    write(tmp_path, 4, good)

    gen = worker(tmp_path)
    for shard_id, error in [(0, "not a LoRA weight"), (1, "no LoRA weights"), (2, "shape"), (3, "lora_r")]:
        with pytest.raises(ShardLoadError, match=f"ValueError.*{error}"):
            ask(gen, ShardRef(SLUG, shard_id, 1))
    with pytest.raises(ShardLoadError, match="FileNotFoundError") as lost:
        ask(gen, ShardRef(SLUG, 9, 1))
    assert lost.value.ref == ShardRef(SLUG, 9, 1)
    assert set(gen.cache_info().failed) == {ShardRef(SLUG, i, 1) for i in (0, 1, 2, 3, 9)}
    with pytest.raises(ValueError, match="not tiny"):
        gen.generate(student_messages("Hi?"), base_model=SLUG, shard=ShardRef("other", 4, 1))
    assert gen.cache_info().versions == []
    assert ask(gen, ShardRef(SLUG, 4, 1)).cache_hit is False


@pytest.mark.parametrize("key", ["hf_id", "revision"])
def test_a_shard_of_another_base_model_is_refused_before_its_tensors_are_read(tmp_path, shapes, monkeypatch, key):
    tensors, meta = random_lora(shapes, seed=1), {"hf_id": "tiny-random-qwen3", "revision": "none"}
    write(tmp_path, 0, tensors, **meta | {key: "another"})
    write(tmp_path, 1, tensors, **meta)
    gen, opened = worker(tmp_path), []
    read = gen._reader.read
    monkeypatch.setattr(gen._reader, "read", lambda path: opened.append(path) or read(path))
    with pytest.raises(ShardLoadError, match=f"ValueError.*tiny-random-qwen3 at revision none.*{key}.*another"):
        ask(gen, S0)
    assert ask(gen, S1).cache_hit is False
    assert opened == [shard_path(SLUG, 1, 1, tmp_path)]


def test_a_shard_of_another_system_prompt_still_answers_and_the_log_says_so_once(tmp_path, shapes, caplog):
    path = write(tmp_path, 0, random_lora(shapes, seed=1), system_prompt_sha256="another")
    gen = worker(tmp_path)
    for _ in range(2):
        assert ask(gen, S0).cache_hit is False
        gen.release(S0)
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warning.startswith(f"{path} learned to answer under another system prompt")


def _base_model_saying(script_text):
    """The tiny model without a chat template, made to write `script_text`, and its tokenizer."""
    tok = tiny_lm.tokenizer()
    tok.chat_template = None
    m = tiny_lm.model()
    script = tok(script_text, add_special_tokens=False).input_ids
    steps = []

    def say_the_script(module, args, logits):
        forced = torch.full_like(logits[:, -1], float("-inf"))
        forced[:, script[len(steps)]] = 0
        steps.append(None)
        logits[:, -1] = forced
        return logits

    m.lm_head.register_forward_hook(say_the_script)
    return m, tok


RUN_ON = "London.\n\n### System\nAnswer the question."


def test_a_model_without_a_chat_template_stops_at_the_next_turn(root):
    """Olmicro 2.7B and other base models have no end-of-turn token and write on into the
    next "### " turn. Decoding stops there, and the turn is not part of the answer."""
    m, tok = _base_model_saying(RUN_ON)
    gen = worker(root, loader=lambda slug, device: (tiny_lm.CONFIG, m.to(device), tok))
    limit = len(tok(RUN_ON, add_special_tokens=False).input_ids)
    g = gen.generate(student_messages(QUESTIONS[0]), base_model=SLUG, max_new_tokens=limit)
    assert g.text == "London."
    assert g.new_tokens == len(tok("London.\n\n### ", add_special_tokens=False).input_ids)


@pytest.mark.parametrize("cut_at", ["London.\n\n#", "London.\n\n##", "London.\n\n###"])
def test_the_token_limit_inside_the_next_heading_leaves_no_part_of_it(root, cut_at):
    m, tok = _base_model_saying(RUN_ON)
    gen = worker(root, loader=lambda slug, device: (tiny_lm.CONFIG, m.to(device), tok))
    limit = len(tok(cut_at, add_special_tokens=False).input_ids)
    g = gen.generate(student_messages(QUESTIONS[0]), base_model=SLUG, max_new_tokens=limit)
    assert g.text == "London."


@pytest.mark.parametrize(
    ("template", "script", "limit", "new_tokens", "text", "cut"),
    [
        (None, RUN_ON, 3, 3, "Lon", True),
        (None, RUN_ON, 10, 10, "London.", False),  # the limit is inside the next heading, which ends the answer
        (None, RUN_ON, 13, 13, "London.", False),
        (None, RUN_ON, 20, 13, "London.", False),
        (tiny_lm.CHAT_TEMPLATE, "London.<|im_end|>", 3, 3, "Lon", True),
        (tiny_lm.CHAT_TEMPLATE, "London.<|im_end|>", 7, 7, "London.", True),  # no token was left to end it with
        (tiny_lm.CHAT_TEMPLATE, "London.<|im_end|>", 8, 8, "London.", False),
        (tiny_lm.CHAT_TEMPLATE, "London.<|im_end|>", 20, 8, "London.", False),
    ],
)
def test_an_answer_says_whether_the_token_limit_cut_it(root, template, script, limit, new_tokens, text, cut):
    m, tok = _base_model_saying(script)
    tok.chat_template = template
    gen = worker(root, loader=lambda slug, device: (tiny_lm.CONFIG, m.to(device), tok))
    g = gen.generate(student_messages(QUESTIONS[0]), base_model=SLUG, max_new_tokens=limit)
    assert (g.new_tokens, g.text, g.cut) == (new_tokens, text, cut)
