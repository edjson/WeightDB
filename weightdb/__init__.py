"""WeightDB: facts stored in LoRA shards on a frozen base model, run like a database.

Each module holds one contract. A part that needs a model has a stub next to it, so the
code that depends on it can run without one:

    weightdb.types       shared records: Fact, Job, ShardState, Answer, ...
    weightdb.shards      fact -> shard hashing, shard file naming and file format
    weightdb.prompts     prompt formats the trainer and the inference worker must share
    weightdb.models      per-model settings in configs/models/<slug>.toml
    weightdb.ledger      Ledger protocol, the source of truth: ledger.sqlite  (in memory: ledger.memory)
    weightdb.router      question -> subject -> shard id, with an optional topic check, plus the oracle route
    weightdb.api         HTTP JSON shapes (api.schemas) and the read path answer() (api.read)
    weightdb.train       train_shard(), its Trainer in train.trainer, and the trainer worker  (stub: train.fake.fake_train_shard)
    weightdb.serve       Generator protocol, the inference worker serve.worker  (stub: serve.fake.FakeGenerator)
    weightdb.bench       data builder bench.data, with its question templates in bench.templates
"""
