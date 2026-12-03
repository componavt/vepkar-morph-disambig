#!/usr/bin/env python3
"""Prepare blind ZCode batches and score sealed GLM replies on v2026.13 test."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import nn_lib as N
import t1x_lib as L


SPEC = importlib.util.spec_from_file_location("n4_glm_agent", Path(__file__).with_name("n4-glm-agent.py"))
AGENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AGENT)
LANGUAGES = ("vep", "krl", "olo", "lud")
RELEASE = "37f8c4f9ff2e010d0663795f3277855b8294014c"
SPLIT_HASH = "7867848f23e6baa1bea9a4ea315bdf079a7750b33ad79bc6046987cfc3631675"
PROMPT_HASH = "10f697948cd31cf5a2e3289e722ff537cb57ee1edddbeeb6ff6a0d89841b0b54"
KEY = L.ROOT / "work/experiments/v2026.13/test-final-v1/glm53flash-sealed-key.json"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def check_freeze(args):
    protocol = args.protocol.read_bytes()
    if sha(protocol) != args.protocol_sha256:
        raise ValueError("Protocol hash differs from the §9 freeze receipt.")
    if git("-C", str(L.ROOT), "rev-parse", "HEAD") != args.code_commit:
        raise ValueError("Code commit differs from the §9 freeze receipt.")
    if git("-C", str(L.ROOT), "status", "--porcelain", "--", "scripts", "src", "data/derived"):
        raise ValueError("Commit changes to evaluation code and data configuration before preparing test.")
    if L.TAG != "v2026.13" or git("-C", str(L.DATA_DIR), "rev-parse", "HEAD") != RELEASE:
        raise ValueError("Wrong dictorpus-data checkout.")
    if git("-C", str(L.DATA_DIR), "status", "--porcelain"):
        raise ValueError("The dictorpus-data checkout has local changes.")
    if sha((L.ROOT / "data/derived/splits_v2026.13.csv").read_bytes()) != SPLIT_HASH:
        raise ValueError("Frozen split has changed.")
    if sha((AGENT.SYSTEM_PROMPT + "\n" + AGENT.TAGS_NOTE).encode()) != PROMPT_HASH:
        raise ValueError("Frozen N4 prompt has changed.")


def write_json(path, value, *, private=False):
    mode = 0o600 if private else 0o644
    with open(path, "xb", opener=lambda name, flags: os.open(name, flags, mode)) as stream:
        stream.write((json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def packet(corpus, names, items):
    index = set()
    batches, keys = [], {}
    for lang in LANGUAGES:
        selected = [item for item in items if item.lang == lang]
        if not selected:
            raise ValueError(f"No test items for {lang}")
        for start in range(0, len(selected), 40):
            chunk = selected[start:start + 40]
            name = f"{lang}-{1 + start // 40:03d}.txt"
            payload = AGENT.batch_text(corpus, names, chunk).encode()
            entries = []
            for item in chunk:
                identity = (item.lang, item.word_id)
                if identity in index or item.gold is None:
                    raise ValueError("Duplicate test item or missing reference")
                index.add(identity)
                entries.append({
                    "lang": item.lang, "text_id": item.text_id, "word_id": item.word_id,
                    "gold": item.gold,
                    "candidates": item.candidates,
                    "sync": [L.correct_modulo_syncretism(corpus, item, i) for i in range(len(item.candidates))],
                })
            batches.append((name, payload, entries))
            keys[name] = entries
    return batches, keys


def prepare(args):
    check_freeze(args)
    if KEY.exists() or args.exchange.exists():
        raise FileExistsError("Use a new exchange directory; do not overwrite a sealed run.")
    if args.exchange.resolve().is_relative_to(L.ROOT):
        raise ValueError("Put the model exchange directory outside the repository.")
    corpus = L.load_corpus(item_splits=("test",))
    test_texts = {text for text, split in corpus.split_of_text.items() if split == "test"}
    observed_texts = {(item.lang, item.text_id) for item in corpus.test}
    if len(corpus.test) != 2545 or len(test_texts) != 148 or not observed_texts <= test_texts:
        raise ValueError("The strict test benchmark differs from the protocol.")
    batches, keys = packet(corpus, N.lemma_names(), corpus.test)
    args.exchange.mkdir(mode=0o700)
    (args.exchange / "batches").mkdir()
    (args.exchange / "replies").mkdir()
    manifest = {
        "format": 1, "model": "GLM-5.3-Flash", "n": len(corpus.test), "batch_size": 40,
        "batches": [
            {"file": name, "sha256": sha(payload), "choices": [len(e["candidates"]) for e in entries]}
            for name, payload, entries in batches
        ],
    }
    for name, payload, _ in batches:
        (args.exchange / "batches" / name).write_bytes(payload)
    write_json(args.exchange / "manifest.json", manifest)
    KEY.parent.mkdir(parents=True, exist_ok=True)
    write_json(KEY, {
        "manifest_sha256": sha((args.exchange / "manifest.json").read_bytes()),
        "protocol_sha256": args.protocol_sha256, "code_commit": args.code_commit,
        "prompt_sha256": PROMPT_HASH, "split_sha256": SPLIT_HASH, "entries": keys,
    }, private=True)
    print(f"Prepared {manifest['n']} items in {len(batches)} batches.")


def read_replies(exchange):
    manifest_bytes = (exchange / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    replies, hashes, missing, invalid, issues = {}, {}, [], 0, []
    for entry in manifest["batches"]:
        name, choices = entry["file"], entry["choices"]
        payload = (exchange / "batches" / name).read_bytes()
        if sha(payload) != entry["sha256"]:
            raise ValueError(f"Batch was modified: {name}")
        path = exchange / "replies" / name
        if not path.is_file():
            missing.append(name)
            continue
        raw = path.read_bytes()
        hashes[name] = sha(raw)
        answers, malformed, duplicates = {}, 0, set()
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if not isinstance(obj, dict) or set(obj) != {"item", "answer"}:
                    raise ValueError
                item, answer = obj["item"], obj["answer"]
                if type(item) is not int or not 1 <= item <= len(choices):
                    raise ValueError
            except ValueError:
                malformed += 1
                continue
            if item in answers:
                duplicates.add(item)
            answers[item] = answer if type(answer) is int and 1 <= answer <= choices[item - 1] else None
        batch = [answers.get(i) if i not in duplicates else None for i in range(1, len(choices) + 1)]
        bad = batch.count(None)
        invalid += bad
        if bad or malformed:
            issues.append({"file": name, "invalid_items": bad, "unmatched_lines": malformed})
        replies[name] = batch
    summary = {
        "expected": manifest["n"], "answered": sum(len(a) for a in replies.values()) - invalid,
        "invalid": invalid, "missing_batches": missing, "issues": issues,
    }
    return sha(manifest_bytes), replies, hashes, summary


def score_row(entry, answer):
    gold, candidates = entry["gold"], entry["candidates"]
    row = {key: entry[key] for key in ("lang", "text_id", "word_id")}
    row.update(gold_gramset=candidates[gold][2], gold_wordform=candidates[gold][0])
    if answer is None:
        return dict(row, full=0, sync=0, rr=0, top_gramset=None, top_wordform=None)
    top = answer - 1
    rank = [top] + [i for i in range(len(candidates)) if i != top]
    return dict(row, full=int(top == gold), sync=int(entry["sync"][top]), rr=1 / (rank.index(gold) + 1),
                top_gramset=candidates[top][2], top_wordform=candidates[top][0])


def score(args):
    seal = json.loads(KEY.read_bytes())
    if sha((args.exchange / "manifest.json").read_bytes()) != seal["manifest_sha256"]:
        raise ValueError("The exchange does not match the sealed key.")
    manifest_hash, replies, hashes, diagnostics = read_replies(args.exchange)
    if manifest_hash != seal["manifest_sha256"]:
        raise ValueError("The exchange does not match the sealed key.")
    if diagnostics["missing_batches"]:
        raise ValueError("Some batches have not been returned.")
    if diagnostics["issues"] and not args.allow_invalid:
        raise ValueError("Review format errors before scoring. Consult the frozen retry rule.")
    if args.run_log.read_text().strip() == "":
        raise ValueError("A run log is required.")
    rows = [
        score_row(entry, answer)
        for name, entries in seal["entries"].items()
        for entry, answer in zip(entries, replies[name], strict=True)
    ]
    dest = KEY.with_name("glm53flash-result.json")
    write_json(dest, {
        "config": {key: seal[key] for key in ("protocol_sha256", "code_commit", "prompt_sha256", "split_sha256")},
        "model": "GLM-5.3-Flash", "reply_sha256": hashes,
        "run_log": args.run_log.read_text(),
        "diagnostics": diagnostics, "summary": N.summarize(rows), "rows": rows,
    }, private=True)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "verify", "score"):
        command = sub.add_parser(action)
        command.add_argument("--exchange", type=Path, required=True)
        if action == "prepare":
            command.add_argument("--protocol", type=Path, required=True)
            command.add_argument("--protocol-sha256", required=True)
            command.add_argument("--code-commit", required=True)
        if action == "score":
            command.add_argument("--run-log", type=Path, required=True)
            command.add_argument("--allow-invalid", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "verify":
        print(json.dumps(read_replies(args.exchange)[-1], indent=2))
    else:
        score(args)


if __name__ == "__main__":
    main()
