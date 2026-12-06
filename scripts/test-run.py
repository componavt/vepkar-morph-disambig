#!/usr/bin/env python3
"""Verify and collect the frequency and linear predictions for final T1."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path

import t1x_lib as L
from core.frequency import rank_by_train_frequency


RUNS = L.EXP / "t1x-v1/runs"
OUTPUT = L.EXP / "test-final-v1"
LINEAR = {"M1": ("point-base__C7", "point", 7, L.FeatureConfig()),
          "M2": ("list-nb__C1", "list", 1, L.FeatureConfig(neighbours=True))}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(item):
    return item.lang, item.text_id, item.word_id


def frequency_ranks(benchmark, items, split):
    ranked = rank_by_train_frequency(benchmark.instances, benchmark.split_rows, split)
    by_word = defaultdict(list)
    for row in ranked:
        by_word[row.word_id].append((row.wordform_id, row.gramset))
    if set(by_word) != {item.word_id for item in items}:
        raise ValueError("Frequency predictions and strict benchmark have different targets")
    ranks = []
    for item in items:
        candidates = {(wf, gramset): i for i, (wf, _, gramset) in enumerate(item.candidates)}
        ranks.append(([candidates[candidate] for candidate in by_word[item.word_id]], None))
    return ranks


def test_items(corpus, benchmark):
    items = []
    for inst in benchmark.instances:
        if corpus.split_of_text.get((inst.language, int(inst.text_id))) != "test":
            continue
        item = L.make_item(corpus, inst.language, int(inst.word_id),
                           allowed=[(int(c.wordform_id), c.gramset) for c in inst.candidates])
        if item is None:
            raise ValueError(f"Missing test candidate data for word {inst.word_id}")
        items.append(item)
    return items


def linear_ranks(corpus, items, model_id):
    name, kind, strength, config = LINEAR[model_id]
    path = RUNS / name / "model.pkl"
    with path.open("rb") as handle:
        saved = pickle.load(handle)
    if (saved["kind"], saved["C"], L.FeatureConfig(**saved["config"])) != (kind, strength, config):
        raise ValueError(f"Unexpected model configuration: {path}")
    features, groups = L.featurize(corpus, items, config)
    vocab = L.Vocab()
    vocab.index = saved["vocab"]
    scores = saved["model"].score(vocab.transform(features))
    return L.rank(items, scores, groups), sha(path)


def verify_ranks(items, ranked):
    for item, (order, scores) in zip(items, ranked, strict=True):
        if sorted(order) != list(range(len(item.candidates))):
            raise ValueError(f"Invalid candidate ranking for {identity(item)}")
        if scores is not None and (len(scores) != len(order) or not all(map(math.isfinite, scores))):
            raise ValueError(f"Invalid candidate scores for {identity(item)}")


def verify_test(corpus, items):
    seal_path = OUTPUT / "glm53flash-sealed-key.json"
    seal = json.loads(seal_path.read_bytes())
    meta = {name: seal[name] for name in ("protocol_sha256", "split_sha256")}
    if sha(L.ROOT / "ai-notes/test-protocol.md") != meta["protocol_sha256"]:
        raise ValueError("Protocol differs from the freeze receipt")
    if sha(L.ROOT / "data/derived/splits_v2026.13.csv") != meta["split_sha256"]:
        raise ValueError("Split differs from the freeze receipt")
    expected = {(r["lang"], r["text_id"], r["word_id"]): r["candidates"]
                for batch in seal["entries"].values() for r in batch}
    actual = {identity(item): [list(c) for c in item.candidates] for item in items}
    if len(items) != 2545 or len(actual) != len(items) or actual != expected:
        raise ValueError("Test targets or candidate order differ from the frozen benchmark")
    if sum(split == "test" for split in corpus.split_of_text.values()) != 148:
        raise ValueError("Test text count differs from the protocol")
    return dict(meta, benchmark_key_sha256=sha(seal_path))


def collect(split, output):
    if L.TAG != "v2026.13":
        raise ValueError(f"Unexpected benchmark release: {L.TAG}")
    with (RUNS.parent / "corpus.pkl").open("rb") as handle:
        corpus = pickle.load(handle)
    benchmark = L.load_benchmark_context(L.DATA_DIR, L.TAG, include_words=False)
    items = test_items(corpus, benchmark) if split == "test" else corpus.dev
    metadata = verify_test(corpus, items) if split == "test" else {}
    if split == "dev" and len(items) != 2639:
        raise ValueError("Unexpected dev benchmark size")
    models = {"M0": (frequency_ranks(benchmark, items, split), None)}
    models.update({name: linear_ranks(corpus, items, name) for name in LINEAR})
    predictions = {}
    for name, (ranked, checkpoint_hash) in models.items():
        verify_ranks(items, ranked)
        if split == "dev":
            rows = L.evaluate(corpus, items, ranked)
            if name in LINEAR:
                saved = RUNS / LINEAR[name][0] / "dev_rows.json"
                if rows != json.loads(saved.read_bytes()):
                    raise ValueError(f"{name} did not reproduce saved dev rows")
            print(name, L.summarize(rows)["all"], flush=True)
        else:
            predictions[name] = {"checkpoint_sha256": checkpoint_hash,
                                 "ranks": [order for order, _ in ranked]}
            if name in LINEAR:
                predictions[name]["scores"] = [scores.tolist() for _, scores in ranked]
    if split == "test":
        result = {**metadata, "script_sha256": sha(Path(__file__)), "split": split,
                  "targets": [identity(item) for item in items], "models": predictions}
        with output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, separators=(",", ":"))
            handle.write("\n")
        print(f"{output}: {sha(output)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--output", type=Path, default=OUTPUT / "m0-m2-predictions.json")
    args = parser.parse_args()
    collect(args.split, args.output)


if __name__ == "__main__":
    main()
