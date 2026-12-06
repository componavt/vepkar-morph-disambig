#!/usr/bin/env python3
"""Measure the contribution of candidate-specific dictionary affixes on dev."""

import argparse
from collections import defaultdict
import hashlib
import importlib
import json
import math
import unicodedata

import numpy as np

import nn_lib as N
import t1x_lib as L


OUT = L.EXP / "affix-dev-v1"
SLICE = L.EXP / "analysis-availability-v1/candidate-dependent-boundaries.json"
HISTORICAL_M3 = L.EXP / "hybrid-v1/n1-ens5/dev_scores.jsonl"
HISTORICAL_M7 = L.EXP / "hybrid-v1/fuse-0.5/dev_rows.json"
SEEDS = range(1, 6)
METRICS = ("full", "sync")
clean = importlib.import_module("tokenizer-boundaries").clean
logsoftmax = importlib.import_module("hybrid-run").logsoftmax


def identity(item):
    return item.lang, item.text_id, item.word_id


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data, indent=None):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def normalize(text):
    return clean(unicodedata.normalize("NFC", text))


def dictionary_affixes(items):
    keys = {(it.lang, wf, gid) for it in items for wf, gid, _ in it.candidates}
    affixes = defaultdict(set)
    for lang in L.LANGS:
        for row in L.zst_rows(L.DATA_DIR / f"dict/morphology/lemma_wordforms_{lang}.csv.zst"):
            key = lang, int(row["wordform_id"]), row["gramset_id"]
            if key not in keys:
                continue
            form, affix = row["wordform"], row["affix"]
            if affix in {"", "#", r"\N"}:
                status = {"": "empty", "#": "hash", r"\N": "undefined"}[affix]
                affixes[key].add((status, ""))
            elif unicodedata.normalize("NFC", form).endswith(unicodedata.normalize("NFC", affix)):
                affixes[key].add(("suffix", normalize(affix)))
            else:
                affixes[key].add(("dictionary_mismatch", ""))
    return affixes


def candidate_features(links, form):
    names, cuts = set(), set()
    if not links:
        names.add("state:missing_link")
    for state, suffix in links:
        if state == "suffix" and not form.endswith(suffix):
            names.add("state:token_mismatch")
            continue
        names.add(f"state:{state}")
        if state in {"suffix", "empty"}:
            cuts.add(len(form) - len(suffix))
            names.add(f"suffix:{suffix}")
            names.add(f"length:{len(suffix)}")
    if len(cuts) > 1:
        names.add("state:multiple_cuts")
    return sorted(names), cuts


def prepare(corpus):
    links = dictionary_affixes(corpus.train + corpus.dev)
    extra, dev_cuts = {}, {}
    for split, items in (("train", corpus.train), ("dev", corpus.dev)):
        for it in items:
            token = corpus.sentences[it.lang, it.sentence_id][it.pos]
            form = normalize(token.norm)
            parts = [candidate_features(links.get((it.lang, wf, gid), ()), form)
                     for wf, gid, _ in it.candidates]
            extra[it.lang, it.word_id] = [names for names, _ in parts]
            offsets = [sorted(cuts) for _, cuts in parts]
            if split == "dev" and len({cuts[0] for cuts in offsets if len(cuts) == 1}) > 1:
                dev_cuts[identity(it)] = offsets
    saved = {(r["language"], r["text_id"], r["word_id"]): [c["offsets"] for c in r["candidates"]]
             for r in read(SLICE) if r["split"] == "dev"}
    if len(saved) != 180 or saved != dev_cuts:
        raise ValueError("Candidate offsets differ from the pre-existing dev slice")
    return extra, set(saved)


def linear_scores(corpus, extra, with_affix):
    config = L.FeatureConfig(neighbours=True)

    def design(items):
        features, groups = L.featurize(corpus, items, config)
        if with_affix:
            additions = (["affix|" + name for name in part] for it in items
                         for part in extra[it.lang, it.word_id])
            for row, additions_for_candidate in zip(features, additions, strict=True):
                row.extend(additions_for_candidate)
        return features, groups

    train, train_groups = design(corpus.train)
    vocab = L.Vocab().fit(train)
    model = L.ListwiseModel(1).fit(vocab.transform(train), corpus.train, train_groups)
    if not model.converged:
        raise RuntimeError("M2 optimization did not converge")
    dev, groups = design(corpus.dev)
    return [part.tolist() for _, part in L.rank(corpus.dev, model.score(vocab.transform(dev)), groups)]


def fingerprint(items):
    rows = [(identity(it), it.candidates, it.gold) for it in items]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def store_scores(stage, scores, metadata, **more):
    write(OUT / f"{stage}.json", {**metadata, **more, "scores": scores})


def load_scores(stage, corpus, metadata):
    data = read(OUT / f"{stage}.json")
    if any(data.get(k) != v for k, v in metadata.items()):
        raise ValueError(f"{stage}: data or candidate fingerprint differs")
    for it, part in zip(corpus.dev, data["scores"], strict=True):
        if len(part) != len(it.candidates) or not all(map(math.isfinite, part)):
            raise ValueError(f"{stage}: invalid scores for {identity(it)}")
    return data["scores"]


def run_bilstm(corpus, extra, metadata, device):
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    module = importlib.import_module("n1-bilstm")
    names = N.lemma_names()
    fit, holdout, dev = N.split_items(corpus, "all")
    for seed in SEEDS:
        for variant in ("base", "affix"):
            stage = f"m3-{variant}-{seed}"
            if (OUT / f"{stage}.json").exists():
                load_scores(stage, corpus, metadata)
                continue
            print(f"{stage}: fit={len(fit)}, holdout={len(holdout)}, dev={len(dev)}", flush=True)
            features = extra if variant == "affix" else None
            model, encoder, history, best = module.train(
                corpus, names, fit, holdout, "off", seed, device, affix_features=features,
            )
            scores = module.predict(model, [encoder.encode(it) for it in dev], device)
            store_scores(stage, scores, metadata, history=history, holdout_best=best,
                         device=device, torch_version=str(torch.__version__))
            print(f"{stage} saved", flush=True)
            del model, encoder


def ensemble(scores):
    return [np.mean([logsoftmax(part) for part in parts], axis=0)
            for parts in zip(*scores, strict=True)]


def hybrid(linear, recurrent):
    return [(logsoftmax(left) + right) / 2 for left, right in zip(linear, recurrent, strict=True)]


def historical_recurrent_scores(items):
    with HISTORICAL_M3.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    index = {(r["lang"], r["word_id"]): r["scores"] for r in rows}
    if len(index) != len(rows) or index.keys() != {(it.lang, it.word_id) for it in items}:
        raise ValueError("Historical BiLSTM scores target a different dev benchmark")
    scores = [index[it.lang, it.word_id] for it in items]
    if any(len(part) != len(it.candidates) or not all(map(math.isfinite, part))
           for it, part in zip(items, scores, strict=True)):
        raise ValueError("Historical BiLSTM scores do not match candidate lists")
    return scores


def compare(old, new):
    results = {}
    for metric in METRICS:
        delta, lo, hi = L.paired_bootstrap(old, new, metric, reps=2000, seed=20261115)
        results[metric] = {
            "base_correct": sum(r[metric] for r in old), "affix_correct": sum(r[metric] for r in new),
            "fixed": sum(a[metric] < b[metric] for a, b in zip(old, new, strict=True)),
            "broken": sum(a[metric] > b[metric] for a, b in zip(old, new, strict=True)),
            "delta": delta, "lo": lo, "hi": hi,
        }
    results["changed_top"] = sum(
        (a["top_wordform"], a["top_gramset"]) != (b["top_wordform"], b["top_gramset"])
        for a, b in zip(old, new, strict=True)
    )
    results["n"] = len(old)
    results["texts"] = len({(r["lang"], r["text_id"]) for r in old})
    return results


def score(corpus, slice_ids, metadata, include_neural):
    linear = [load_scores(f"m2-{variant}", corpus, metadata) for variant in ("base", "affix")]
    pairs = {"M2": linear}
    if include_neural:
        seeds = [[load_scores(f"m3-{variant}-{seed}", corpus, metadata) for seed in SEEDS]
                 for variant in ("base", "affix")]
        recurrent = [ensemble(parts) for parts in seeds]
        historic = historical_recurrent_scores(corpus.dev)
        pairs.update({"M3": recurrent, "M7": [hybrid(part, historic) for part in linear],
                      "M7-rerun-M3": [hybrid(part, recurrent[0]) for part in linear]})
        pairs.update({f"M3-seed-{seed}": parts for seed, parts in zip(SEEDS, zip(*seeds), strict=True)})
    masks = {
        "dev": set(map(identity, corpus.dev)),
        "different_boundaries": slice_ids,
        "other_dev": set(map(identity, corpus.dev)) - slice_ids,
    }
    summary, predictions = {}, {}
    for name, (base, affix) in pairs.items():
        rows = [N.evaluate_scores(corpus, corpus.dev, part)[0] for part in (base, affix)]
        if name == "M7" and rows[0] != read(HISTORICAL_M7):
            raise ValueError("Historical M7 baseline did not reproduce")
        predictions[name] = dict(zip(("base", "affix"), rows, strict=True))
        summary[name] = {}
        for group, ids in masks.items():
            parts = [[r for r in part if (r["lang"], r["text_id"], r["word_id"]) in ids] for part in rows]
            summary[name][group] = compare(*parts)
    report = {**metadata, "results": summary}
    if include_neural:
        report["historical_m3_sha256"] = hashlib.sha256(HISTORICAL_M3.read_bytes()).hexdigest()
    write(OUT / "summary.json", report, indent=2)
    write(OUT / "predictions.json", predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("linear", "neural", "score"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = N.load_corpus()
    if L.TAG != "v2026.13" or len(corpus.train) != 20978 or len(corpus.dev) != 2639:
        raise ValueError("Unexpected train/dev benchmark")
    if getattr(corpus, "test", ()):
        raise ValueError("Train/dev cache contains test items")
    extra, slice_ids = prepare(corpus)
    metadata = {"release": L.TAG, "train": fingerprint(corpus.train), "dev": fingerprint(corpus.dev),
                "features": hashlib.sha256(json.dumps(sorted(extra.items())).encode()).hexdigest(),
                "slice": hashlib.sha256(json.dumps(sorted(slice_ids)).encode()).hexdigest()}
    if args.stage == "linear":
        for variant in ("base", "affix"):
            store_scores(f"m2-{variant}", linear_scores(corpus, extra, variant == "affix"), metadata)
        score(corpus, slice_ids, metadata, include_neural=False)
    elif args.stage == "neural":
        run_bilstm(corpus, extra, metadata, args.device)
    else:
        score(corpus, slice_ids, metadata, include_neural=True)


if __name__ == "__main__":
    main()
