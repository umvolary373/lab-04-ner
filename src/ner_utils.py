from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

RISK_PRIORITY = {
    "ИДЕНТИФИКАТОР": 8,
    "ТЕЛЕФОН": 7,
    "ПОЧТА": 6,
    "ИМЯ": 5,
    "ДАТА": 4,
    "МЕСТО": 3,
    "ОРГАНИЗАЦИЯ": 2,
    "ВОЗРАСТ": 1,
}

REGEX_PATTERNS = {
    "ПОЧТА": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "ТЕЛЕФОН": re.compile(r"(?:\+7|(?<!\d)8)[\s\-()]*\d{3}[\s\-()]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"),
    "ИДЕНТИФИКАТОР": re.compile(r"\bполис\s+\d{4}\s+\d{6}\b", re.IGNORECASE),
}
REGEX_CLASSES = ["ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР"]


def load_schema() -> dict:
    return json.loads((DATA_DIR / "schema.json").read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def align_labels(word_labels: list[str], word_ids: list[int | None], label2id: dict[str, int]) -> list[int]:
    """Согласование BIO-меток слов с подтокенами: -100 для спецтокенов/паддинга, I- для продолжений."""
    result: list[int] = []
    previous = None
    for word_id in word_ids:
        if word_id is None:
            result.append(-100)
        elif word_id != previous:
            result.append(label2id[word_labels[word_id]])
        else:
            label = word_labels[word_id]
            label = "I-" + label[2:] if label.startswith("B-") else label
            result.append(label2id[label])
        previous = word_id
    return result


def reconstruct_word_labels(
    pred_ids: list[int],
    word_ids: list[int | None],
    id2label: dict[int, str],
    num_words: int,
) -> list[str]:
    """Восстановление меток на уровне исходных слов по первому подтокену каждого слова."""
    word_preds = ["O"] * num_words
    seen = set()
    for pid, wid in zip(pred_ids, word_ids):
        if wid is None or wid in seen or wid >= num_words:
            continue
        word_preds[wid] = id2label[int(pid)]
        seen.add(wid)
    return word_preds


def bio_to_entities(bio_tags: list[str], offsets: list[list[int]], text: str) -> list[dict]:
    entities: list[dict] = []
    cur_type = None
    cur_start = None
    cur_end = None

    def flush() -> None:
        nonlocal cur_type, cur_start, cur_end
        if cur_type is not None and cur_start is not None and cur_end is not None:
            entities.append({
                "start": int(cur_start),
                "end": int(cur_end),
                "type": cur_type,
                "text": text[cur_start:cur_end],
            })
        cur_type = None
        cur_start = None
        cur_end = None

    for tag, (ts, te) in zip(bio_tags, offsets):
        if tag == "O" or "-" not in tag:
            flush()
            continue
        prefix, etype = tag.split("-", 1)
        if prefix == "B":
            flush()
            cur_type, cur_start, cur_end = etype, ts, te
        elif prefix == "I":
            if cur_type == etype:
                cur_end = te
            else:
                flush()
                cur_type, cur_start, cur_end = etype, ts, te
        else:
            flush()
    flush()
    return entities


def _overlaps(a: dict, b: dict) -> bool:
    return max(a["start"], b["start"]) < min(a["end"], b["end"])


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def evaluate_entities(
    gold_records: list[dict],
    pred_entities_list: list[list[dict]],
    entity_types: list[str],
    pred_bio_list: list[list[str]] | None = None,
) -> dict:
    assert len(gold_records) == len(pred_entities_list)
    tp_c = Counter()
    fp_c = Counter()
    fn_c = Counter()
    boundary_errors = 0
    pure_fn = 0
    type_confusion: Counter[str] = Counter()

    for rec, preds in zip(gold_records, pred_entities_list):
        gold_ents = rec["entities"]
        gold_set = {(e["start"], e["end"], e["type"]) for e in gold_ents}
        pred_set = {(e["start"], e["end"], e["type"]) for e in preds}

        for g in gold_set & pred_set:
            tp_c[g[2]] += 1
        for p in pred_set - gold_set:
            fp_c[p[2]] += 1
        for g in gold_set - pred_set:
            fn_c[g[2]] += 1

        for g in gold_ents:
            key = (g["start"], g["end"], g["type"])
            if key in pred_set:
                continue
            ov = [p for p in preds if _overlaps(g, p)]
            if any(p["type"] == g["type"] for p in ov):
                boundary_errors += 1
            elif ov:
                best = max(ov, key=lambda p: min(g["end"], p["end"]) - max(g["start"], p["start"]))
                type_confusion[f"{g['type']} -> {best['type']}"] += 1
            else:
                pure_fn += 1

    per_class = {et: _prf(tp_c[et], fp_c[et], fn_c[et]) for et in entity_types}
    micro = _prf(sum(tp_c.values()), sum(fp_c.values()), sum(fn_c.values()))
    macro_p = sum(per_class[et]["precision"] for et in entity_types) / len(entity_types)
    macro_r = sum(per_class[et]["recall"] for et in entity_types) / len(entity_types)
    macro_f1 = sum(per_class[et]["f1"] for et in entity_types) / len(entity_types)

    token_acc = None
    if pred_bio_list is not None:
        corr = 0
        tot = 0
        for rec, pbio in zip(gold_records, pred_bio_list):
            gbio = rec["bio_tags"]
            for g, p in zip(gbio, pbio):
                tot += 1
                if g == p:
                    corr += 1
        token_acc = round(corr / tot, 4) if tot > 0 else 0.0

    return {
        "micro": micro,
        "macro": {"precision": round(macro_p, 4), "recall": round(macro_r, 4), "f1": round(macro_f1, 4)},
        "per_class": per_class,
        "missed_by_class": {et: int(fn_c[et]) for et in entity_types},
        "boundary_errors": int(boundary_errors),
        "pure_fn": int(pure_fn),
        "type_confusion": dict(type_confusion.most_common()),
        "token_accuracy": token_acc,
    }


def bootstrap_ci(
    gold_records: list[dict],
    pred_entities_list: list[list[dict]],
    entity_types: list[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    n = len(gold_records)
    f1s: list[float] = []
    recs: list[float] = []
    per_doc_counts = []
    for rec, preds in zip(gold_records, pred_entities_list):
        gset = {(e["start"], e["end"], e["type"]) for e in rec["entities"]}
        pset = {(e["start"], e["end"], e["type"]) for e in preds}
        tp = len(gset & pset)
        fp = len(pset - gset)
        fn = len(gset - pset)
        per_doc_counts.append((tp, fp, fn))

    for _ in range(n_boot):
        tp = fp = fn = 0
        for _i in range(n):
            t, f_, n_ = per_doc_counts[rng.randrange(n)]
            tp += t
            fp += f_
            fn += n_
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        f1s.append(f1)
        recs.append(r)

    f1s.sort()
    recs.sort()
    lo_i = int(0.025 * n_boot)
    hi_i = int(0.975 * n_boot)
    return {
        "micro_f1_ci95": [round(f1s[lo_i], 4), round(f1s[hi_i], 4)],
        "micro_recall_ci95": [round(recs[lo_i], 4), round(recs[hi_i], 4)],
        "n_boot": n_boot,
    }


def extract_regex_entities(text: str) -> list[dict]:
    found: list[dict] = []
    for etype in REGEX_CLASSES:
        for m in REGEX_PATTERNS[etype].finditer(text):
            found.append({
                "start": m.start(),
                "end": m.end(),
                "type": etype,
                "text": m.group(0),
                "source": "regex",
            })
    # Устранение внутренних пересечений (приоритет длины и риска)
    found.sort(key=lambda e: (-(e["end"] - e["start"]), -RISK_PRIORITY.get(e["type"], 0), e["start"]))
    selected: list[dict] = []
    for e in found:
        if not any(_overlaps(e, s) for s in selected):
            selected.append(e)
    selected.sort(key=lambda e: (e["start"], e["end"]))
    return selected


def merge_hybrid_entities(model_ents: list[dict], regex_ents: list[dict]) -> list[dict]:
    """Объединение модели и regex с приоритетом полноты (recall-first)."""
    result = [dict(e, source=e.get("source", "model")) for e in model_ents]
    for re_ent in regex_ents:
        overlapping = [i for i, m in enumerate(result) if _overlaps(re_ent, m)]
        if not overlapping:
            result.append(dict(re_ent, source="regex"))
        else:
            # Если regex совпал с некритичной моделью другого типа — приоритет regex для критичных классов
            if re_ent["type"] in REGEX_CLASSES and all(result[i]["type"] != re_ent["type"] for i in overlapping):
                if all(RISK_PRIORITY.get(result[i]["type"], 0) < RISK_PRIORITY[re_ent["type"]] for i in overlapping):
                    for i in sorted(overlapping, reverse=True):
                        result.pop(i)
                    result.append(dict(re_ent, source="regex_override"))
    result.sort(key=lambda e: (e["start"], e["end"]))
    return result


def mask_text(text: str, entities: list[dict]) -> tuple[str, list[dict]]:
    """Безопасное маскирование справа налево с обработкой перекрывающихся интервалов."""
    if not entities:
        return text, []
    clamped = []
    for e in entities:
        s = max(0, min(int(e["start"]), len(text)))
        en = max(0, min(int(e["end"]), len(text)))
        if s < en:
            clamped.append({"start": s, "end": en, "type": e["type"]})
    if not clamped:
        return text, []

    clamped.sort(key=lambda e: (e["start"], e["end"]))
    merged: list[dict] = []
    for e in clamped:
        if merged and e["start"] < merged[-1]["end"]:
            prev = merged[-1]
            prev["end"] = max(prev["end"], e["end"])
            if e["type"] not in prev["types"]:
                prev["types"].append(e["type"])
            prev["type"] = max(prev["types"], key=lambda t: RISK_PRIORITY.get(t, 0))
        else:
            merged.append({"start": e["start"], "end": e["end"], "type": e["type"], "types": [e["type"]]})

    out = text
    applied: list[dict] = []
    for m in reversed(merged):
        tag = f"[{m['type']}]" if len(m["types"]) == 1 else f"[{'+'.join(sorted(m['types']))}]"
        out = out[:m["start"]] + tag + out[m["end"]:]
        applied.append({"start": m["start"], "end": m["end"], "marker": tag, "types": m["types"]})
    applied.reverse()
    return out, applied


if __name__ == "__main__":
    s = load_schema()
    ex = "Контакт: test@example.org, тел. +7 900 000-11-22, полис 0000 123456."
    ents = extract_regex_entities(ex)
    masked, _ = mask_text(ex, ents)
    print("Regex entities:", len(ents), "->", [(e["type"], e["text"]) for e in ents])
    print("Masked:", masked)
    print("Schema labels:", len(s["labels"]))
