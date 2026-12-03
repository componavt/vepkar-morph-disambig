"""Build a private assignment from the frozen B1-v8 workbooks and K0 response."""
import argparse
import csv
import json
import os
from pathlib import Path

from openpyxl import load_workbook


LEVELS = ("K0", "K1", "K2", "K3", "FULL")
ANSWERS = {"да": "yes", "нет": "no", "не ясно": "unclear"}
ROOT = Path(__file__).resolve().parents[3]
EXPERTS = ROOT / "ai-notes/experts"
EXPERIMENTS = ROOT / "work/experiments/v2026.11"
RECOGNITION = "Узнаёте это предложение или текст?"
COMMENT = "Комментарий (необязательно)"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def workbook_rows(path):
    workbook = load_workbook(path, read_only=True)
    try:
        rows = workbook["Карточки"].values
        headers = next(rows)
        return [dict(zip(headers, row)) for row in rows]
    finally:
        workbook.close()


def unique_index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate record in the source files")
    return indexed


def make_dataset(sheets, source, issued, response, time_path, expert_id):
    rows = {
        level: unique_index(
            workbook_rows(issued if level == "K0" else sheets / f"B1-v8-vep-{level}.xlsx"),
            lambda row: row["Карточка"],
        )
        for level in LEVELS
    }
    answers = unique_index(csv_rows(response), lambda row: row["Карточка"])
    spans = unique_index(csv_rows(source / "context-views-internal.csv"),
                         lambda row: (row["target_id"], row["level"]))
    labels = unique_index(csv_rows(sheets / "option-labels-internal.csv"),
                          lambda row: (row["target_id"], row["level"], row["option_code"]))
    targets = rows["K0"]
    if set(answers) != set(targets) or any(set(table) != set(targets) for table in rows.values()):
        raise ValueError("Card IDs differ between K0 and the remaining levels")

    cards = []
    for target, k0 in targets.items():
        answer = answers[target]
        for field in ("Словоформа", "Контекст"):
            if k0[field] != answer[field]:
                raise ValueError(f"{target}: K0 does not match the issued workbook ({field})")
        options, selected = [], {}
        for code in "ABCDEFGH":
            name = f"Вариант {code}"
            if (answer.get(name) or None) != k0.get(name):
                raise ValueError(f"{target}: K0 option {code} differs from the issued workbook")
            value = (answer.get(f"{code} допустим?") or "").strip().casefold()
            if value and (not k0.get(name) or value not in ANSWERS):
                raise ValueError(f"{target}: invalid response for K0 option {code}")
            if not k0.get(name):
                continue
            official = labels[(target, "K0", code)]
            options.append({"code": code, "label": official["label_ru"], "gramsetId": official["gramset"]})
            if value:
                selected[code] = ANSWERS[value]
        if not options:
            raise ValueError(f"{target}: missing options")
        recognition = (answer.get(RECOGNITION) or "").strip().casefold()
        if recognition and recognition not in ("да", "нет"):
            raise ValueError(f"{target}: invalid recognition value")
        views = {}
        for level in LEVELS[1:]:
            row = rows[level][target]
            if any(row.get(f"Вариант {option['code']}") != k0[f"Вариант {option['code']}"] or
                   labels[(target, level, option["code"])]["gramset"] != option["gramsetId"]
                   for option in options):
                raise ValueError(f"{target}: options change at {level}")
            span = spans[(target, level)]
            if span["requires_new_answer"] == "0":
                repeat = span["repeat_of_level"]
                if repeat not in ("K0", *views):
                    raise ValueError(f"{target}: invalid repeat at {level}")
                views[level] = {"repeatOf": repeat}
            else:
                context = row["Контекст"]
                if f"[{k0['Словоформа']}]" not in context:
                    raise ValueError(f"{target}: target word is missing from {level}")
                views[level] = {"context": context}
        cards.append({
            "id": target,
            "options": options,
            "views": views,
            "k0": {
                "answers": selected,
                "recognition": recognition == "да" if recognition else None,
                "comment": answer.get(COMMENT) or "",
            },
        })

    return {
        "version": "B1-v8", "expertId": expert_id, "demo": False, "cards": cards,
        "k0Timing": time_path.read_text(encoding="utf-8-sig"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheets", type=Path, default=EXPERIMENTS / "t1-b1-sheets-v2/vep")
    parser.add_argument("--source", type=Path, default=EXPERIMENTS / "t1-context-cards-b1-v8/vep")
    parser.add_argument("--issued", type=Path, default=EXPERTS / "issued/B1-v8/vep/B1-v8-vep-K0.xlsx")
    parser.add_argument("--responses", type=Path, default=EXPERTS / "responses/B1-v8/vep")
    parser.add_argument("--expert-id", default="E1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = make_dataset(
        args.sheets, args.source, args.issued,
        args.responses / "B1-v8-vep-K0.csv", args.responses / "B1-v8-vep-K0_time.txt",
        args.expert_id,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(dataset, stream, ensure_ascii=False)
    print(f"Validated {len(dataset['cards'])} cards and imported K0.")


if __name__ == "__main__":
    main()
