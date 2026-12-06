#!/usr/bin/env python3
"""Summarize the final T1 predictions on the frozen, common test targets."""

from __future__ import annotations

import argparse
import csv
import importlib
import itertools
import json
import math
import statistics

import numpy as np

import t1x_lib as L


T = importlib.import_module("test-run")
H = importlib.import_module("hybrid-run")
OUT = T.OUTPUT
KEY = OUT / "glm53flash-sealed-key.json"
METRICS = ("full", "sync")
BOOTSTRAP_SEED = 20261115
DEV_SEEDS = {"M3": "n1-bilstm-v1/all-lemma-off",
             "M4": "n2-encoder-v1/glot500-all-lemma-off-lr1e-5-scores"}


def read(path):
    return json.loads(path.read_bytes())


def target(row):
    return row["lang"], row["text_id"], row["word_id"]


def index_rows(rows):
    indexed = {target(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate evaluation target")
    return indexed


def check_key(data, path):
    if data["benchmark_key_sha256"] != T.sha(KEY):
        raise ValueError(f"{path}: predictions target a different benchmark")


def validate_ranks(ranks, entries):
    for order, entry in zip(ranks, entries, strict=True):
        if sorted(order) != list(range(len(entry["candidates"]))):
            raise ValueError(f"Invalid ranks for {target(entry)}")


def rank_scores(entries, scores):
    ranks = []
    for entry, values in zip(entries, scores, strict=True):
        candidates = entry["candidates"]
        if len(values) != len(candidates) or not all(map(math.isfinite, values)):
            raise ValueError(f"Invalid scores for {target(entry)}")
        ranks.append(sorted(range(len(candidates)),
                            key=lambda i: (-values[i], candidates[i][0], candidates[i][2])))
    return ranks


def scores_from(path, entries, model, seed=None):
    data = read(path)
    check_key(data, path)
    if data["model"] != model or data.get("seed") != seed:
        raise ValueError(f"{path}: unexpected model or seed")
    scores = []
    for entry, row in zip(entries, data["rows"], strict=True):
        if tuple(row["target"]) != target(entry):
            raise ValueError(f"{path}: target order differs from the frozen benchmark")
        scores.append(row["scores"])
    return scores


def score_ranks(ranks, entries):
    validate_ranks(ranks, entries)
    rows = []
    for order, entry in zip(ranks, entries, strict=True):
        gold, top = entry["gold"], order[0]
        rows.append({**{key: entry[key] for key in ("lang", "text_id", "word_id")},
                     "full": int(top == gold), "sync": int(entry["sync"][top]),
                     "rr": 1 / (order.index(gold) + 1),
                     "top_wordform": entry["candidates"][top][0],
                     "top_gramset": entry["candidates"][top][2],
                     "gold_wordform": entry["candidates"][gold][0],
                     "gold_gramset": entry["candidates"][gold][2]})
    return rows


def average_logprobabilities(seed_scores):
    return [np.mean([H.logsoftmax(scores) for scores in parts], axis=0)
            for parts in zip(*seed_scores, strict=True)]


def hybrid_scores(linear_scores, recurrent_logprobs):
    return [0.5 * H.logsoftmax(left) + 0.5 * right
            for left, right in zip(linear_scores, recurrent_logprobs, strict=True)]


def compare(left, right):
    if [target(r) for r in left] != [target(r) for r in right]:
        raise ValueError("Paired comparison requires identical targets in the same order")
    return {m: dict(zip(("delta", "lo", "hi"), L.paired_bootstrap(left, right, m,
                                                                 reps=2000, seed=BOOTSTRAP_SEED)))
            for m in METRICS}


def types_for(entries):
    pairs = {}
    for lang in L.LANGS:
        path = L.EXP / f"s1-pair-types-v1/{lang}/pair_types_auto.csv"
        with path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                pairs[lang, frozenset((row["gramset_a"], row["gramset_b"]))] = row["type_proposed"]
    result = []
    for entry in entries:
        grams = {candidate[2] for candidate in entry["candidates"]}
        types = {pairs.get((entry["lang"], frozenset(pair)), "?")
                 for pair in itertools.combinations(grams, 2)}
        result.append(min(types) if types else "6")
    return result


def errors_by_type(rows, types):
    table = {label: {"n": 0, "full_errors": 0, "sync_errors": 0} for label in "123456?"}
    for row, label in zip(rows, types, strict=True):
        table[label]["n"] += 1
        for m in METRICS:
            table[label][f"{m}_errors"] += 1 - row[m]
    return table


def dev_rows(prefix):
    return [row for lang in L.LANGS for row in read(L.EXP / "n4-llm-v1" /
                                                    f"{prefix}-{lang}/dev_rows.json")]


def opus_dev_comparisons():
    opus = dev_rows("dev")
    glm = {"Max": dev_rows("glm53flash-dev"),
           "Low": read(L.EXP / "n4-llm-v1/glm53flash-dev-low/dev_rows.json")}
    opus_index = index_rows(opus)
    result = {"M5": L.summarize(opus)}
    for mode, rows in glm.items():
        lookup = index_rows(rows)
        if lookup.keys() != opus_index.keys():
            raise ValueError(f"Different dev targets for Opus and GLM {mode}")
        result[mode] = {"summary": L.summarize(rows),
                        "GLM_minus_Opus": compare(opus, [lookup[target(row)] for row in opus])}
    return result


def test_inputs():
    seal = read(KEY)
    path = OUT / "m0-m2-predictions.json"
    linear = read(path)
    check_key(linear, path)
    by_target = index_rows([r for batch in seal["entries"].values() for r in batch])
    identities = [tuple(t) for t in linear["targets"]]
    if len(identities) != 2545 or by_target.keys() != set(identities):
        raise ValueError("M0–M2 targets do not match the frozen key")
    return [by_target[key] for key in identities], linear["models"]


def seed_results(model, entries):
    files = [OUT / f"{model.lower()}-seed-{seed}.json" for seed in range(1, 6)]
    scores = [scores_from(path, entries, model, seed) for seed, path in enumerate(files, 1)]
    ensemble = average_logprobabilities(scores)
    return scores, ensemble, files


def write_hybrid():
    entries, linear = test_inputs()
    _, ensemble, files = seed_results("M3", entries)
    scores = hybrid_scores(linear["M2"]["scores"], ensemble)
    data = {"benchmark_key_sha256": T.sha(KEY), "model": "M7",
            "sources": {p.name: T.sha(p) for p in [OUT / "m0-m2-predictions.json", *files]},
            "rows": [{"target": target(entry), "scores": part.tolist()}
                     for entry, part in zip(entries, scores, strict=True)]}
    path = OUT / "m7-scores.json"
    if path.exists():
        if read(path) != json.loads(json.dumps(data)):
            raise ValueError("The existing M7 scores differ from the frozen inputs")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(data) + "\n")
        temp.replace(path)
    return path


def final_score():
    entries, linear = test_inputs()
    m8 = OUT / "glm53flash-result.json"
    sources = [KEY, OUT / "m0-m2-predictions.json", m8]
    rows = {name: score_ranks(r["ranks"], entries) for name, r in linear.items()}
    seed_summaries = {}
    for model in DEV_SEEDS:
        scores, ensemble, files = seed_results(model, entries)
        sources.extend(files)
        rows[model] = score_ranks(rank_scores(entries, ensemble), entries)
        summaries = [L.summarize(score_ranks(rank_scores(entries, part), entries))["all"]
                     for part in scores]
        seed_summaries[model] = {m: {"mean": statistics.mean(s[m] for s in summaries),
                                     "min": min(s[m] for s in summaries), "max": max(s[m] for s in summaries)}
                                 for m in (*METRICS, "mrr")}
        seed_summaries[model]["individual"] = summaries
    for model, path in (("M6", OUT / "m6-scores.json"), ("M7", write_hybrid())):
        sources.append(path)
        rows[model] = score_ranks(rank_scores(entries, scores_from(path, entries, model)), entries)
    glm = index_rows(read(m8)["rows"])
    if glm.keys() != {target(entry) for entry in entries}:
        raise ValueError("M8 targets differ from the frozen benchmark")
    rows["M8"] = [glm[target(entry)] for entry in entries]

    dev_means = {model: statistics.mean(read(L.EXP / folder / f"seed-{seed}/result.json")
                                       ["summary"]["all"]["full"] for seed in range(1, 6))
                 for model, folder in DEV_SEEDS.items()}
    best_dev = max(dev_means, key=dev_means.__getitem__)
    planned = {f"{b}-{a}": compare(rows[a], rows[b])
               for a, b in [("M1", "M2"), ("M0", "M1"), ("M2", best_dev), ("M2", "M6"), ("M2", "M7")]}
    zero = [dict(r, full=0, sync=0) for r in rows["M0"]]
    types = types_for(entries)
    return {"n": len(entries), "sources_sha256": {p.name: T.sha(p) for p in sources},
            "scorer_sha256": T.sha(L.ROOT / "scripts/test-score.py"),
            "summary": {name: L.summarize(part) for name, part in rows.items()},
            "intervals": {name: compare(zero, part) for name, part in rows.items()},
            "test_seed_summaries": seed_summaries, "dev_neural_seed_means": dev_means,
            "planned_comparisons": planned, "descriptive_M8_minus_M2": compare(rows["M2"], rows["M8"]),
            "by_type": {name: errors_by_type(part, types) for name, part in rows.items()},
            "opus_dev": opus_dev_comparisons(), "rows": rows}


def percent(value):
    return f"{100 * value:.2f}".replace(".", ",") + "%"


def points(value):
    return f"{100 * value:+.2f}".replace(".", ",")


def markdown(result):
    names = {"M0": "Частотная", "M1": "Опорная логрегрессия", "M2": "Посписочная с признаками соседей",
             "M3": "BiLSTM (5 seed)", "M4": "Glot500 (5 seed)", "M6": "Qwen3-14B NF4",
             "M7": "Гибрид M2 + M3", "M8": "GLM-5.3-Flash Low"}
    lines = ["# Итоговая оценка T1 на test", "", "Все модели оценены на одних и тех же 2 545 употреблениях.",
             "", "| Модель | Полный грамсет | С учётом синкретизма | MRR |",
             "| --- | ---: | ---: | ---: |"]
    for model, name in names.items():
        summary = result["summary"][model]["all"]
        lines.append(f"| {model} {name} | {percent(summary['full'])} | {percent(summary['sync'])} | "
                     f"{summary['mrr']:.4f} |")
    lines += ["", "Для GLM MRR использует порядок предъявления для кандидатов после выбранного ответа.",
              "Opus оценён на сохранённом dev.", "", "## Парные разности на test", "",
              "Даны процентные пункты и 95%-е bootstrap-интервалы по текстам.", "",
              "| Сравнение | Полный грамсет | С учётом синкретизма |", "| --- | ---: | ---: |"]
    comparisons = {**result["planned_comparisons"], "M8-M2 (описательно)": result["descriptive_M8_minus_M2"]}
    for name, metrics in comparisons.items():
        cells = [f"{points(v['delta'])} [{points(v['lo'])}; {points(v['hi'])}]" for v in metrics.values()]
        lines.append(f"| {name} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("hybrid", "final"))
    if parser.parse_args().stage == "hybrid":
        print(write_hybrid())
        return
    result = final_score()
    path = OUT / "final-summary.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False)
        handle.write("\n")
    (OUT / "final-summary.md").write_text(markdown(result), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
