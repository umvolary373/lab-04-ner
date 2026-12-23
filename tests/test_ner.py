from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ner_utils import (
    align_labels,
    bio_to_entities,
    evaluate_entities,
    extract_regex_entities,
    load_jsonl,
    load_schema,
    mask_text,
    merge_hybrid_entities,
)

DATA_DIR = ROOT / "data"


def test_offsets_reconstruct_exact_substring():
    records = load_jsonl(DATA_DIR / "corpus.jsonl")
    assert len(records) >= 120
    for rec in records:
        text = rec["text"]
        for ent in rec["entities"]:
            assert text[ent["start"]:ent["end"]] == ent["text"], f"Mismatch in {rec['id']}: {ent}"


def test_entity_spans_valid_and_non_overlapping():
    records = load_jsonl(DATA_DIR / "corpus.jsonl")
    for rec in records:
        n = len(rec["text"])
        ents = sorted(rec["entities"], key=lambda e: (e["start"], e["end"]))
        for i, e in enumerate(ents):
            assert 0 <= e["start"] < e["end"] <= n, f"Out of bounds in {rec['id']}: {e}"
            if i > 0:
                assert ents[i - 1]["end"] <= e["start"], f"Overlap in {rec['id']}: {ents[i - 1]} vs {e}"
        # Обратное восстановление из BIO совпадает со списком сущностей
        rebuilt = bio_to_entities(rec["bio_tags"], rec["token_offsets"], rec["text"])
        assert [(e["start"], e["end"], e["type"]) for e in rebuilt] == [
            (e["start"], e["end"], e["type"]) for e in ents
        ], f"BIO roundtrip failed in {rec['id']}"


def test_corpus_minimums_and_no_group_leak():
    schema = load_schema()
    records = load_jsonl(DATA_DIR / "corpus.jsonl")
    assert len(records) >= 120
    assert sum(1 for r in records if r["is_negative"]) >= 30
    ent_counts = Counter(e["type"] for r in records for e in r["entities"])
    for et in schema["entity_types"]:
        assert ent_counts[et] >= 25, f"Class {et} has only {ent_counts[et]} entities"

    groups = {sp: set() for sp in ("train", "val", "test")}
    for r in records:
        groups[r["split"]].add(r["group_id"])
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])


def test_align_labels_length_and_special_tokens():
    schema = load_schema()
    label2id = {k: int(v) for k, v in schema["label2id"].items()}
    id2label = {int(k): v for k, v in schema["id2label"].items()}

    word_labels = ["B-ИМЯ", "I-ИМЯ", "O", "B-ВОЗРАСТ"]
    # Имитируем [CLS], слово0(2 подтокена), слово1(1), слово2(1), слово3(2), [SEP], [PAD]
    word_ids = [None, 0, 0, 1, 2, 3, 3, None, None]
    aligned = align_labels(word_labels, word_ids, label2id)

    assert len(aligned) == len(word_ids)
    assert aligned[0] == -100
    assert aligned[-2] == -100
    assert aligned[-1] == -100
    assert id2label[aligned[1]] == "B-ИМЯ"
    assert id2label[aligned[2]] == "I-ИМЯ"
    assert id2label[aligned[3]] == "I-ИМЯ"
    assert id2label[aligned[4]] == "O"
    assert id2label[aligned[5]] == "B-ВОЗРАСТ"
    assert id2label[aligned[6]] == "I-ВОЗРАСТ"


def test_align_labels_with_real_rubert_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("DeepPavlov/rubert-base-cased", use_fast=True, local_files_only=True)
    except Exception:
        pytest.skip("Локальный кэш RuBERT недоступен")

    schema = load_schema()
    label2id = {k: int(v) for k, v in schema["label2id"].items()}
    words = ["Швальбенштейн", "-", "Кронштадтский", "Иван"]
    word_labels = ["B-ИМЯ", "I-ИМЯ", "I-ИМЯ", "I-ИМЯ"]
    enc = tok(words, is_split_into_words=True, max_length=32, truncation=True, padding="max_length")
    wids = enc.word_ids()
    aligned = align_labels(word_labels, wids, label2id)

    assert len(aligned) == len(enc["input_ids"]) == 32
    for lbl, wid in zip(aligned, wids):
        if wid is None:
            assert lbl == -100


def test_evaluate_entities_manual_tp_fp_fn():
    entity_types = ["ИМЯ", "ТЕЛЕФОН", "ПОЧТА"]
    gold = [
        {
            "entities": [
                {"start": 0, "end": 11, "type": "ИМЯ", "text": "Иванов Иван"},
                {"start": 13, "end": 28, "type": "ТЕЛЕФОН", "text": "+7 900 000-01-02"},
                {"start": 30, "end": 46, "type": "ПОЧТА", "text": "test@example.org"},
            ],
            "bio_tags": ["B-ИМЯ", "I-ИМЯ", "O", "B-ТЕЛЕФОН", "B-ПОЧТА"],
        }
    ]
    # 1 точное совпадение (TP=1 ИМЯ), 1 ошибка границы (ТЕЛЕФОН -> FP+1, FN+1), 1 неверный тип (ПОЧТА -> ИМЯ: FP+1, FN+1)
    pred = [
        [
            {"start": 0, "end": 11, "type": "ИМЯ", "text": "Иванов Иван"},
            {"start": 13, "end": 25, "type": "ТЕЛЕФОН", "text": "+7 900 000-0"},
            {"start": 30, "end": 46, "type": "ИМЯ", "text": "test@example.org"},
        ]
    ]
    pred_bio = [["B-ИМЯ", "I-ИМЯ", "O", "B-ТЕЛЕФОН", "B-ИМЯ"]]
    res = evaluate_entities(gold, pred, entity_types, pred_bio)

    assert res["micro"]["tp"] == 1
    assert res["micro"]["fp"] == 2
    assert res["micro"]["fn"] == 2
    assert res["micro"]["precision"] == round(1 / 3, 4)
    assert res["micro"]["recall"] == round(1 / 3, 4)
    assert res["micro"]["f1"] == round(1 / 3, 4)
    assert res["boundary_errors"] == 1
    assert res["pure_fn"] == 0
    assert res["type_confusion"] == {"ПОЧТА -> ИМЯ": 1}
    assert res["token_accuracy"] == 0.8


def test_mask_text_removes_identifiers_preserves_rest_and_overlaps():
    text = "Контакт: Иванов Иван, тел. +7 900 000-11-22, почта demo@example.org, полис 0000 123456. Жалоб нет."
    ents = [
        {"start": 9, "end": 20, "type": "ИМЯ"},
        {"start": 16, "end": 20, "type": "МЕСТО"},  # перекрытие внутри ИМЯ
        {"start": 27, "end": 43, "type": "ТЕЛЕФОН"},
        {"start": 51, "end": 67, "type": "ПОЧТА"},
        {"start": 69, "end": 86, "type": "ИДЕНТИФИКАТОР"},
    ]
    masked, applied = mask_text(text, ents)
    for secret in ("Иванов Иван", "+7 900 000-11-22", "demo@example.org", "полис 0000 123456"):
        assert secret not in masked
    assert masked.startswith("Контакт: ")
    assert masked.endswith(". Жалоб нет.")
    assert len(applied) == 4  # перекрытие ИМЯ+МЕСТО объединено

    clean = "Температура тела 36.6 °C, жалоб нет."
    clean_masked, clean_applied = mask_text(clean, [])
    assert clean_masked == clean
    assert clean_applied == []


def test_hybrid_recall_first_keeps_regex_matches():
    text = "Эл. почта: demo01@example.org, полис 0000 123456."
    re_ents = extract_regex_entities(text)
    assert len(re_ents) == 2
    # Модель пропустила полис и спутала почту с низкоприоритетным МЕСТО
    model_ents = [{"start": 11, "end": 29, "type": "МЕСТО", "text": "demo01@example.org"}]
    merged = merge_hybrid_entities(model_ents, re_ents)
    types = [e["type"] for e in merged]
    assert "ПОЧТА" in types
    assert "ИДЕНТИФИКАТОР" in types
    assert "МЕСТО" not in types
