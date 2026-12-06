#!/usr/bin/env python3
"""Collect the frozen M3, M4 and M6 test scores without evaluating test labels."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import pickle
import time
from importlib.metadata import version
from pathlib import Path

import nn_lib as N
import t1x_lib as L


T = importlib.import_module("test-run")
OUT = T.OUTPUT
INPUT = OUT / "neural-input.pkl"


def write_atomic(path, writer):
    temp = path.with_name(path.name + ".tmp")
    writer(temp)
    temp.replace(path)


def write_json(path, value):
    write_atomic(path, lambda temp: temp.write_text(json.dumps(value) + "\n"))


def prepare():
    with (T.RUNS.parent / "corpus.pkl").open("rb") as handle:
        full = pickle.load(handle)
    benchmark = L.load_benchmark_context(L.DATA_DIR, L.TAG, include_words=False)
    test = T.test_items(full, benchmark)
    metadata = T.verify_test(full, test)
    slim = N.load_corpus()
    if [T.identity(it) for it in full.train] != [T.identity(it) for it in slim.train]:
        raise ValueError("Neural training cache does not match the benchmark cache")
    slim.test = test
    for it in test:
        key = it.lang, it.sentence_id
        slim.sentences[key] = full.sentences[key]
        for token in full.sentences[key]:
            word_key = it.lang, token.word_id
            candidates = full.cands.get(word_key, ())
            if candidates:
                slim.cands[word_key] = candidates
        for wf, gid, _ in it.candidates:
            form_key = it.lang, wf, gid
            if form_key in full.lemmas:
                slim.lemmas[form_key] = full.lemmas[form_key]
    def dump(temp):
        with temp.open("wb") as handle:
            pickle.dump((slim, metadata), handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_atomic(INPUT, dump)
    print(f"Prepared {len(test)} targets: {T.sha(INPUT)}", flush=True)


def score_row(item, scores):
    if len(scores) != len(item.candidates) or not all(map(math.isfinite, scores)):
        raise ValueError(f"Invalid scores for {T.identity(item)}")
    return {"target": T.identity(item), "scores": scores}


def train_seeds(model_id, corpus, names, payload):
    import torch

    module = importlib.import_module("n1-bilstm" if model_id == "M3" else "n2-encoder")
    fit, holdout, _ = N.split_items(corpus, "all")
    for seed in range(1, 6):
        dest = OUT / f"{model_id.lower()}-seed-{seed}.json"
        if dest.exists():
            continue
        print(f"{model_id} seed {seed}: {len(fit)} fit, {len(holdout)} holdout", flush=True)
        start = time.monotonic()
        if model_id == "M3":
            model, data, history, best = module.train(corpus, names, fit, holdout, "off", seed, "cuda")
        else:
            model, data, collate, history, best = module.train(
                corpus, names, "glot500", fit, holdout, "off", seed, "cuda", lr_encoder=1e-5,
            )
        encoded = [data.encode(it) for it in corpus.test]
        scores = (module.predict(model, encoded, "cuda") if model_id == "M3"
                  else module.predict(model, encoded, collate))
        weight_path = dest.with_suffix(".pt")
        weights = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
        write_atomic(weight_path, lambda temp: torch.save(weights, temp))
        del model, data, encoded, weights
        if model_id == "M4":
            del collate
        gc.collect()
        torch.cuda.empty_cache()
        rows = [score_row(it, part) for it, part in zip(corpus.test, scores, strict=True)]
        write_json(dest, {**payload, "model": model_id, "seed": seed, "history": history,
                          "holdout_best": best, "checkpoint_sha256": T.sha(weight_path),
                          "seconds": time.monotonic() - start, "rows": rows})
        print(f"{dest.name}: {T.sha(dest)}", flush=True)


def qwen(corpus, names, payload):
    module = importlib.import_module("n4-llm-rank")
    prompt_hash = hashlib.sha256((module.SYSTEM_PROMPT + "\n" + module.TAGS_NOTE).encode()).hexdigest()
    dest = OUT / "m6-scores.json"
    if dest.exists():
        return
    partial = dest.with_suffix(".jsonl")
    rows = []
    if partial.exists():
        with partial.open() as handle:
            if json.loads(next(handle)) != {**payload, "prompt_sha256": prompt_hash}:
                raise ValueError("The partial Qwen run has different inputs or implementation")
            rows = [json.loads(line) for line in handle]
    else:
        partial.write_text(json.dumps({**payload, "prompt_sha256": prompt_hash}) + "\n")
    if len(rows) > len(corpus.test):
        raise ValueError("The partial Qwen run has too many rows")
    for item, row in zip(corpus.test, rows):
        score_row(item, row["scores"])
        if tuple(row["target"]) != T.identity(item):
            raise ValueError("The partial Qwen run has a different target order")
    if len(rows) != len(corpus.test):
        scorer = module.LocalScorer("Qwen/Qwen3-14B")
        with partial.open("a", buffering=1) as handle:
            for item in corpus.test[len(rows):]:
                count = len(item.candidates)
                scores = [0.0] * count
                for shift in range(count):
                    order = [(i + shift) % count for i in range(count)]
                    values, _ = scorer.score(module.render_item(corpus, names, item, 1, order), count)
                    for index, value in zip(order, values, strict=True):
                        scores[index] += value / count
                row = score_row(item, scores)
                handle.write(json.dumps(row) + "\n")
                rows.append(row)
                if len(rows) % 100 == 0:
                    print(f"M6: {len(rows)}/{len(corpus.test)} targets", flush=True)
    write_json(dest, {**payload, "model": "M6", "prompt_sha256": prompt_hash, "rows": rows})
    print(f"{dest.name}: {T.sha(dest)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "M3", "M4", "M6"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        return prepare()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The frozen configuration requires a CUDA device")
    with INPUT.open("rb") as handle:
        corpus, metadata = pickle.load(handle)
    if T.verify_test(corpus, corpus.test) != metadata or any(it.gold is not None for it in corpus.test):
        raise ValueError("The neural input differs from the frozen test candidates")
    names = N.lemma_names()
    code = [Path(__file__), Path(N.__file__), Path(L.__file__)]
    model_script = {"M3": "n1-bilstm.py", "M4": "n2-encoder.py", "M6": "n4-llm-rank.py"}[stage]
    code.append(Path(__file__).with_name(model_script))
    payload = {**metadata, "input_sha256": T.sha(INPUT), "gpu": torch.cuda.get_device_name(),
               "versions": {pkg: version(pkg) for pkg in ("torch", "transformers", "bitsandbytes")},
               "code_sha256": {path.name: T.sha(path) for path in code}}
    if stage == "M6":
        qwen(corpus, names, payload)
    else:
        train_seeds(stage, corpus, names, payload)


if __name__ == "__main__":
    main()
