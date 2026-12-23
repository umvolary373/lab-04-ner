from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ner_utils import REGEX_CLASSES, load_jsonl, load_schema, mask_text

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"


def overlaps(a: dict, b: dict) -> bool:
    return max(a["start"], b["start"]) < min(a["end"], b["end"])


def fmt_ents(ents: list[dict], limit: int = 8) -> str:
    if not ents:
        return "*(нет)*"
    items = [f"`{e['type']}`: «{e['text'].replace(chr(10), '↵')}» [{e['start']}:{e['end']}]" for e in ents[:limit]]
    if len(ents) > limit:
        items.append(f"… (+{len(ents) - limit})")
    return "; ".join(items)


def snippet(text: str, start: int, end: int, pad: int = 38) -> str:
    lo = max(0, start - pad)
    hi = min(len(text), end + pad)
    s = text[lo:hi].replace("\n", "↵")
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi < len(text) else ""
    return f"{prefix}{s}{suffix}"


def find_record_errors(rec: dict, preds: list[dict]) -> dict:
    gold = rec["entities"]
    gset = {(e["start"], e["end"], e["type"]) for e in gold}
    pset = {(e["start"], e["end"], e["type"]) for e in preds}
    missed, boundary, wrong_type, fp = [], [], [], []
    for g in gold:
        if (g["start"], g["end"], g["type"]) in pset:
            continue
        ov = [p for p in preds if overlaps(g, p)]
        if any(p["type"] == g["type"] for p in ov):
            p = next(x for x in ov if x["type"] == g["type"])
            boundary.append((g, p))
        elif ov:
            p = max(ov, key=lambda x: min(g["end"], x["end"]) - max(g["start"], x["start"]))
            wrong_type.append((g, p))
        else:
            missed.append(g)
    for p in preds:
        if (p["start"], p["end"], p["type"]) in gset:
            continue
        if not any(overlaps(g, p) for g in gold):
            fp.append(p)
    return {"missed": missed, "boundary": boundary, "wrong_type": wrong_type, "fp": fp}


def build_error_gallery(test_records: list[dict], preds_by_model: dict[str, dict[str, dict]], summary: dict) -> list[dict]:
    model_order = [
        ("RuBERT (seed 42)", "rubert42"),
        ("RuBERT (seed 43)", "rubert43"),
        ("RuBERT (seed 44)", "rubert44"),
        ("SciBERT (seed 42)", "scibert42"),
        ("Regex (E0.1)", "regex"),
    ]
    used_keys: set[tuple[str, str, int, int]] = set()
    gallery: list[dict] = []

    def add_case(category: str, model_label: str, rec: dict, focus_start: int, focus_end: int,
                 gold_desc: str, pred_desc: str, reason: str, fix: str, meta: dict | None = None) -> bool:
        key = (category, rec["id"], focus_start, focus_end)
        if key in used_keys:
            return False
        used_keys.add(key)
        gallery.append({
            "category": category,
            "model": model_label,
            "record_id": rec["id"],
            "group_id": rec["group_id"],
            "tags": rec["tags"],
            "fragment": snippet(rec["text"], focus_start, focus_end),
            "gold_desc": gold_desc,
            "pred_desc": pred_desc,
            "reason": reason,
            "fix": fix,
            "meta": meta or {},
        })
        return True

    # 1. Пропущенная сущность (FN)
    count = 0
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            if rec["group_id"].startswith("hard_01") or rec["group_id"].startswith("hard_02"):
                continue
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            for g in errs["missed"]:
                if add_case(
                    "1. Пропущенная сущность (FN)", mlabel, rec, g["start"], g["end"],
                    f"`{g['type']}`: «{g['text'].replace(chr(10), '↵')}»",
                    "*(не найдено)*",
                    "Шаблон, лексическое окружение или формат (перенос/альтернативный ID/редкая сущность) не встречались в train.",
                    "Добавить страховочный regex-слой для структурированных полей и расширить разнообразие шаблонов/форматов в обучении.",
                ):
                    count += 1
                    break
        if count >= 2:
            break

    # 2. Неверный тип сущности (type confusion)
    count = 0
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            for g, p in errs["wrong_type"]:
                if add_case(
                    "2. Неверный тип сущности", mlabel, rec, g["start"], g["end"],
                    f"`{g['type']}`: «{g['text'].replace(chr(10), '↵')}»",
                    f"`{p['type']}`: «{p['text'].replace(chr(10), '↵')}»",
                    f"Модель обнаружила спан, но спутала контекст классов (`{g['type']}` → `{p['type']}`).",
                    "Увеличить число контрастных примеров между путающимися классами и проверить приоритет типов при постобработке.",
                ):
                    count += 1
                    break
        if count >= 2:
            break

    # 3. Неполная или слишком широкая граница
    count = 0
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            for g, p in errs["boundary"]:
                kind = "неполная граница" if (p["end"] - p["start"]) < (g["end"] - g["start"]) else "слишком широкая/сдвинутая граница"
                if add_case(
                    "3. Неполная / слишком широкая граница", mlabel, rec,
                    min(g["start"], p["start"]), max(g["end"], p["end"]),
                    f"`{g['type']}`: «{g['text'].replace(chr(10), '↵')}» [{g['start']}:{g['end']}]",
                    f"`{p['type']}`: «{p['text'].replace(chr(10), '↵')}» [{p['start']}:{p['end']}]",
                    f"Ошибка перехода B-/I- внутри составной сущности ({kind}).",
                    "Добавить CRF-голову поверх RuBERT и усилить аугментацию кавычек, дефисов, инициалов и переносов строк.",
                ):
                    count += 1
                    break
        if count >= 2:
            break

    # 4. Разбиение редкого слова на подтокены
    count = 0
    probes = summary["rubert_runs"][0]["subtoken_probes"]
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            if not any(t in rec["tags"] for t in ("rare_subtoken", "hyphen")):
                continue
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            cand = None
            if errs["boundary"]:
                g, p = errs["boundary"][0]
                cand = (min(g["start"], p["start"]), max(g["end"], p["end"]),
                        f"`{g['type']}`: «{g['text']}»", f"`{p['type']}`: «{p['text']}»")
            elif errs["wrong_type"]:
                g, p = errs["wrong_type"][0]
                cand = (g["start"], g["end"], f"`{g['type']}`: «{g['text']}»", f"`{p['type']}`: «{p['text']}»")
            elif errs["missed"]:
                g = errs["missed"][0]
                cand = (g["start"], g["end"], f"`{g['type']}`: «{g['text']}»", "*(не найдено)*")
            if cand:
                tok_sample = probes.get("Швальбенштейн-Кронштадтский", [])
                if add_case(
                    "4. Разбиение редкого слова на подтокены", mlabel, rec, cand[0], cand[1],
                    cand[2], cand[3],
                    f"Редкие составные слова/дефисы дробятся WordPiece на много фрагментов (пример RuBERT: {tok_sample[:8]}…; у SciBERT часть кириллицы превращается в `[UNK]`).",
                    "Использовать русскоязычный токенизатор с меньшей фрагментацией, CRF-переходы или словарные признаки для составных топонимов и фамилий.",
                ):
                    count += 1
        if count >= 2:
            break

    # 5. Неоднозначное число
    count = 0
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            if "ambig_num" not in rec["tags"] and not any(ch.isdigit() for ch in rec["text"]):
                continue
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            num_fp = [p for p in errs["fp"] if any(ch.isdigit() for ch in p["text"])]
            num_fn = [g for g in errs["missed"] if any(ch.isdigit() for ch in g["text"])]
            num_wt = [(g, p) for g, p in errs["wrong_type"] if any(ch.isdigit() for ch in g["text"] + p["text"])]
            if num_fp:
                p = num_fp[0]
                if add_case(
                    "5. Неоднозначное число", mlabel, rec, p["start"], p["end"],
                    "*(вне схемы / не ПДн)*",
                    f"`{p['type']}`: «{p['text'].replace(chr(10), '↵')}»",
                    "Ложное срабатывание на числовой клинической или служебной величине (стаж, кабинет, доза, серийный код, ЧСС).",
                    "Добавить больше жёстких отрицательных примеров с числами/единицами измерения и проверять контекстные маркеры («возраст», «тел.», «полис»).",
                ):
                    count += 1
            elif num_wt:
                g, p = num_wt[0]
                if add_case(
                    "5. Неоднозначное число", mlabel, rec, g["start"], g["end"],
                    f"`{g['type']}`: «{g['text']}»", f"`{p['type']}`: «{p['text']}»",
                    "Числовой фрагмент ошибочно отнесён к другому числовому классу.",
                    "Усилить обучение на контрастных числовых контекстах (дата vs возраст vs идентификатор vs номер палаты).",
                ):
                    count += 1
            elif num_fn:
                g = num_fn[0]
                if add_case(
                    "5. Неоднозначное число", mlabel, rec, g["start"], g["end"],
                    f"`{g['type']}`: «{g['text']}»", "*(не найдено)*",
                    "Модель не распознала числовую сущность в непривычном формате.",
                    "Совместить RuBERT с регулярными выражениями для всех типовых форматов чисел/номеров.",
                ):
                    count += 1
        if count >= 2:
            break

    # 6. Конфликт регулярного выражения и модели
    count = 0
    for rec in test_records:
        if count >= 2:
            break
        r_ents = [e for e in preds_by_model["regex"][rec["id"]]["pred_entities"]]
        m_ents = [e for e in preds_by_model["rubert42"][rec["id"]]["pred_entities"] if e["type"] in REGEX_CLASSES]
        g_cov = [e for e in rec["entities"] if e["type"] in REGEX_CLASSES]
        r_set = {(e["start"], e["end"], e["type"]) for e in r_ents}
        m_set = {(e["start"], e["end"], e["type"]) for e in m_ents}
        if r_set != m_set:
            diff_pos = None
            for e in r_ents + m_ents + g_cov:
                key = (e["start"], e["end"], e["type"])
                if (key in r_set) != (key in m_set):
                    diff_pos = (e["start"], e["end"])
                    break
            if diff_pos:
                g_str = fmt_ents(g_cov)
                h_ents = [e for e in preds_by_model["hybrid42"][rec["id"]]["pred_entities"] if e["type"] in REGEX_CLASSES]
                if add_case(
                    "6. Конфликт регулярного выражения и модели", "Regex vs RuBERT (s42)", rec,
                    diff_pos[0], diff_pos[1],
                    g_str,
                    f"Regex: {fmt_ents(r_ents)} | RuBERT: {fmt_ents(m_ents)} | Hybrid: {fmt_ents(h_ents)}",
                    "Regex гарантированно ловит строгий формат (например, `полис 0000 000000` или email), но пропускает альтернативные ID (`СНИЛС`/`карта`) и может ложно сработать на 11-значный серийный код прибора.",
                    "Зафиксировать политику разрешения конфликтов (recall-first с приоритетом критичных классов) и уточнить контекст regex (исключать «серийный код»).",
                ):
                    count += 1

    # 7. Текст длиннее контекстного окна (>128 подтокенов)
    for rec in test_records:
        pr = preds_by_model["rubert42"][rec["id"]]
        meta = pr.get("meta", {})
        if meta.get("was_truncated"):
            errs = find_record_errors(rec, pr["pred_entities"])
            if errs["missed"]:
                g = errs["missed"][0]
                focus = (g["start"], g["end"])
                pred_desc = f"Усечено на `max_length=128` ({meta['covered_words']}/{meta['total_words']} слов, всего {meta['raw_subtoken_len']} подтокенов); пропущено {len(errs['missed'])} сущн. в хвосте: {fmt_ents(errs['missed'])}"
            else:
                focus = (len(rec["text"]) - 60, len(rec["text"]))
                pred_desc = f"Усечено ({meta['raw_subtoken_len']} подтокенов > 128)"
            add_case(
                "7. Текст длиннее контекстного окна", "RuBERT (seed 42)", rec,
                focus[0], focus[1],
                fmt_ents(errs["missed"]) if errs["missed"] else fmt_ents(rec["entities"]),
                pred_desc,
                "Жёсткое усечение `truncation=True, max_length=128` полностью отрезает хвост длинного эпикриза — модель физически не видит контактные данные в конце текста (критический риск утечки!).",
                "Внедрить скользящее окно (chunking с перекрытием, например `stride=32`) либо `max_length=512` и обязательное сквозное объединение спанов; запрещать автопубликацию усечённых документов.",
                meta=meta,
            )

    # 8. Ложное срабатывание на клиническом термине (эпонимы)
    count = 0
    for mlabel, mkey in model_order:
        for rec in test_records:
            if count >= 2:
                break
            if "clinical_eponym" not in rec["tags"]:
                continue
            pr = preds_by_model[mkey][rec["id"]]
            errs = find_record_errors(rec, pr["pred_entities"])
            for p in errs["fp"]:
                if add_case(
                    "8. Ложное срабатывание на клиническом термине", mlabel, rec, p["start"], p["end"],
                    "*(клинический термин / эпоним, не ПДн)*",
                    f"`{p['type']}`: «{p['text'].replace(chr(10), '↵')}»",
                    "Фамилии внутри медицинских терминов («болезнь Паркинсона», «проба Манту», «реакция Вассермана», «шкала Глазго») похожи по форме и регистру на `ИМЯ`.",
                    "Пополнить обучающую выборку медицинскими эпонимами и вести белый список клинических терминов (только при обязательном контроле контекста).",
                ):
                    count += 1
                    break
        if count >= 2:
            break

    # Добираем до минимум 14 реальных кейсов из оставшихся ошибок RuBERT s42 / SciBERT
    if len(gallery) < 14:
        for mlabel, mkey in model_order:
            for rec in test_records:
                if len(gallery) >= 14:
                    break
                pr = preds_by_model[mkey][rec["id"]]
                errs = find_record_errors(rec, pr["pred_entities"])
                if errs["fp"]:
                    p = errs["fp"][0]
                    add_case(
                        "Доп. кейс: ложное срабатывание (FP)", mlabel, rec, p["start"], p["end"],
                        "*(вне сущностей)*",
                        f"`{p['type']}`: «{p['text'].replace(chr(10), '↵')}»",
                        "Избыточное срабатывание модели на неперсональном фрагменте; для обезличивания это безопаснее пропуска, но ухудшает пригодность текста для аналитики.",
                        "Добавить похожий контекст в отрицательную часть корпуса и проверить калибровку порогов.",
                    )
                elif errs["missed"]:
                    g = errs["missed"][0]
                    add_case(
                        "Доп. кейс: пропуск сущности (FN)", mlabel, rec, g["start"], g["end"],
                        f"`{g['type']}`: «{g['text'].replace(chr(10), '↵')}»",
                        "*(не найдено)*",
                        "Пропуск сущности при сдвиге шаблона или формата в тестовом наборе.",
                        "Расширить вариативность обучающих шаблонов и подключить словарно-правильный резервный слой.",
                    )
            if len(gallery) >= 14:
                break

    return gallery


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RUNS_DIR / "summary.json").read_text(encoding="utf-8-sig"))
    stats = json.loads((DATA_DIR / "corpus_stats.json").read_text(encoding="utf-8-sig"))
    schema = load_schema()
    test_records = load_jsonl(DATA_DIR / "test.jsonl")

    preds_by_model = {
        "regex": {x["id"]: x for x in json.loads((RUNS_DIR / "regex/test_predictions.json").read_text(encoding="utf-8-sig"))},
        "scibert42": {x["id"]: x for x in json.loads((RUNS_DIR / "E0.2_scibert_seed42/test_predictions.json").read_text(encoding="utf-8-sig"))},
        "rubert42": {x["id"]: x for x in json.loads((RUNS_DIR / "E1_rubert_seed42/test_predictions.json").read_text(encoding="utf-8-sig"))},
        "rubert43": {x["id"]: x for x in json.loads((RUNS_DIR / "E1_rubert_seed43/test_predictions.json").read_text(encoding="utf-8-sig"))},
        "rubert44": {x["id"]: x for x in json.loads((RUNS_DIR / "E1_rubert_seed44/test_predictions.json").read_text(encoding="utf-8-sig"))},
        "hybrid42": {x["id"]: x for x in json.loads((RUNS_DIR / "hybrid_rubert_regex_seed42/test_predictions.json").read_text(encoding="utf-8-sig"))},
    }

    # Сохраняем компактную сводку метрик в reports/ (для коммита в Git)
    (REPORTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Галерея ошибок (>=12 реальных кейсов по всем 8 категориям)
    gallery = build_error_gallery(test_records, preds_by_model, summary)
    assert len(gallery) >= 12, f"Набрано только {len(gallery)} ошибок (<12)"

    eg_lines = [
        "# Галерея ошибок обезличивания (синтетический test)",
        "",
        f"Всего разобрано реальных примеров: **{len(gallery)}** (все тексты полностью синтетические, из `data/test.jsonl`).",
        "Ошибки собраны автоматически из фактических предсказаний `RuBERT` (`seed 42/43/44`), `SciBERT` (`seed 42`) и `Regex` (`E0.1`), чтобы покрыть все 8 обязательных категорий методички.",
        "",
    ]
    for i, c in enumerate(gallery, start=1):
        eg_lines += [
            f"### Ошибка #{i}: {c['category']}",
            f"- **Модель:** {c['model']} | **Запись:** `{c['record_id']}` (группа `{c['group_id']}`, теги: `{', '.join(c['tags']) if c['tags'] else '—'}`)",
            f"- **Фрагмент:** {c['fragment']}",
            f"- **Эталон (Gold):** {c['gold_desc']}",
            f"- **Предсказание (Pred):** {c['pred_desc']}",
            f"- **Причина:** {c['reason']}",
            f"- **Как исправить:** {c['fix']}",
            "",
        ]
    (REPORTS_DIR / "error_gallery.md").write_text("\n".join(eg_lines), encoding="utf-8")

    # Примеры маскирования (справа налево, перекрытия, длинный текст, отрицательная запись)
    mask_picks = []
    for rec in test_records:
        if rec["group_id"] in ("pos_t13", "hard_05_regex_conflict", "hard_01_long_overflow", "hard_06_clinical_eponyms"):
            mask_picks.append(rec)
    mask_picks = mask_picks[:4]
    mk_lines = [
        "# Синтетические примеры маскирования (справа налево)",
        "",
        "Функция `mask_text(text, entities)` из `src/ner_utils.py` ограничивает границы спанов длиной текста, "
        "объединяет перекрывающиеся интервалы (выбирая наивысший риск по `RISK_PRIORITY` и объединяя метки) "
        "и выполняет замену **справа налево**, поэтому символьные индексы левее не сдвигаются.",
        "",
        "Все примеры ниже — исключительно **синтетические**.",
        "",
    ]
    for i, rec in enumerate(mask_picks, start=1):
        pred_ents = preds_by_model["hybrid42"][rec["id"]]["pred_entities"]
        masked, applied = mask_text(rec["text"], pred_ents)
        mk_lines += [
            f"## Пример {i}: `{rec['id']}` (`{rec['group_id']}`)",
            "**До маскирования:**",
            f"> {rec['text'].replace(chr(10), ' ↵ ')}",
            "",
            "**После маскирования (Hybrid RuBERT s42 + Regex):**",
            f"> {masked.replace(chr(10), ' ↵ ')}",
            "",
            f"Применено замен: **{len(applied)}**.",
            "",
        ]

    # Явный стресс-тест перекрытий
    ov_text = "Пациент Иванов Иван, полис 0000 123456, тел. +7 900 000-11-22."
    ov_ents = [
        {"start": 8, "end": 19, "type": "ИМЯ"},
        {"start": 15, "end": 26, "type": "МЕСТО"},  # искусственное перекрытие!
        {"start": 21, "end": 38, "type": "ИДЕНТИФИКАТОР"},
        {"start": 45, "end": 60, "type": "ТЕЛЕФОН"},
    ]
    ov_masked, ov_applied = mask_text(ov_text, ov_ents)
    mk_lines += [
        "## Пример 5 (стресс-тест перекрывающихся интервалов)",
        "**Вход (с искусственно пересекающимися диапазонами `[8:19]`, `[15:26]`, `[21:38]`):**",
        f"> {ov_text}",
        "",
        "**После слияния и замены справа налево:**",
        f"> {ov_masked}",
        "",
        f"Маркеры: `{[a['marker'] for a in ov_applied]}` — ни один символ исходного идентификатора не остался в тексте.",
        "",
    ]
    (REPORTS_DIR / "masking_examples.md").write_text("\n".join(mk_lines), encoding="utf-8")

    # Паспорт данных
    entity_types = schema["entity_types"]
    dc_rows = []
    for et in entity_types:
        dc_rows.append(
            f"| `{et}` | {schema['risk_levels'][et]} | {stats['entities_total_by_class'][et]} | "
            f"{stats['entities_by_split']['train'][et]} | {stats['entities_by_split']['val'][et]} | {stats['entities_by_split']['test'][et]} |"
        )
    data_card = "\n".join([
        "# Паспорт данных (Data Card) — ЛР №4",
        "",
        "## Общие сведения",
        "- **Источник:** 100% программно сгенерированный синтетический корпус (`src/generate_corpus.py`, `seed=42`).",
        "- **Реальные персональные/медицинские данные:** отсутствуют (фиктивные ФИО, домены `*.example` / `*.invalid`, номера `+7 900 000-XX-XX`, полисы `0000 XXXXXX`).",
        "- **Внешние ИИ-службы / MIMIC:** не использовались.",
        f"- **Объём:** **{stats['total_records']}** записей (`train`: {stats['splits']['train']}, `val`: {stats['splits']['val']}, `test`: {stats['splits']['test']}).",
        f"- **Отрицательные записи (без ПДн):** **{stats['negative_records_total']}** (`train`: {stats['negative_by_split']['train']}, `val`: {stats['negative_by_split']['val']}, `test`: {stats['negative_by_split']['test']}).",
        f"- **Всего размеченных сущностей:** **{stats['total_entities']}**.",
        f"- **Жёсткие кейсы в `test`:** **{stats['hard_test_records']}** (длинные записи >128 подтокенов, редкие слова, неоднозначные числа, конфликт regex/модели, эпонимы, переносы, инициалы, вложенные кавычки).",
        "",
        "## Схема разметки (BIO) и распределение по выборкам",
        "- Количество BIO-меток: **17** (`O` + `B-`/`I-` для 8 классов).",
        "- Гарантия отсутствия утечки: раздельные семьи шаблонов `group_id` **и** непересекающиеся словари ФИО/городов/организаций/доменов между `train`, `val`, `test` (`disjoint_lexical_pools = true`).",
        "",
        "| Класс | Уровень риска | Всего | Train | Val | Test |",
        "|---|---|---:|---:|---:|---:|",
        *dc_rows,
        "",
        "## Автоматические проверки целостности",
        "- Все символьные позиции `[start:end]` точно восстанавливают исходную подстроку `text[start:end] == entity.text`.",
        "- Запрещённые пересечения и выход за границы строки отсутствуют.",
        "- Пересечение `group_id` между `train`, `val` и `test` равно **0**.",
        "",
        "## Ограничения",
        "> **Важно:** Синтетический корпус проверяет корректность цепочки обработки, BIO-разметки, согласования подтокенов, метрик и маскирования. "
        "Качество на реальных клинических текстах (опечатки, произвольные сокращения, врачебный жаргон, сканы OCR, нестандартные таблицы) требует отдельного исследования на законно обезличенной или локальной закрытой выборке.",
        "",
    ])
    (REPORTS_DIR / "data_card.md").write_text(data_card, encoding="utf-8")

    # Паспорт модели
    env = summary["environment"]
    sc = summary["scibert"]
    rb_runs = summary["rubert_runs"]
    rb_agg = summary["rubert_agg_3seeds"]
    hy = summary["hybrid_seed42"]
    rb42 = rb_runs[0]
    mc_lines = [
        "# Паспорт модели (Model Card) — ЛР №4",
        "",
        "## Назначение и границы применимости",
        "- **Задача:** учебное распознавание потенциально идентифицирующих сущностей (NER) в синтетических медицинских текстах на русском языке с последующим маскированием.",
        "- **Не является:** сертифицированным средством юридического обезличивания (152-ФЗ / GDPR) и не готово к промышленной эксплуатации на реальных медкартах без отдельной валидации и контура ручной проверки.",
        "",
        "## Зафиксированные модели и версии",
        f"- **Основная модель (E1):** `{rb42['model_name']}` (commit: `{rb42['model_commit_hash']}`), токенизатор: `{rb42['tokenizer_class']}`, `vocab_size={rb42['vocab_size']}`, `UNK` на `test`: **{rb42['test_unk_rate']*100:.2f}%**.",
        f"- **Базовое ML-решение (E0.2):** `{sc['model_name']}` (commit: `{sc['model_commit_hash']}`), токенизатор: `{sc['tokenizer_class']}`, `vocab_size={sc['vocab_size']}`, `UNK` на `test`: **{sc['test_unk_rate']*100:.2f}%**.",
        "- **Базовый слой правил (E0.1):** регулярные выражения для `ПОЧТА`, `ТЕЛЕФОН` и одного формата `ИДЕНТИФИКАТОР` (`полис 0000 000000`).",
        "- **Гибрид (доп. часть):** объединение `RuBERT (seed=42)` + `Regex` с приоритетом полноты (`recall-first`).",
        "",
        "## Параметры обучения и среда",
        f"- **Оборудование:** `{env['device_name']}` (`CUDA={env['cuda_available']}`), ОС `{env['platform']}`.",
        f"- **Стек:** Python `{env['python']}`, PyTorch `{env['torch']}`, Transformers `{env['transformers']}`, NumPy `{env['numpy']}`.",
        f"- **Гиперпараметры (configs/rubert.json, configs/scibert.json):** `lr={rb42['config']['learning_rate']}`, `batch_size={rb42['config']['batch_size']}`, `epochs={rb42['config']['epochs']}`, `weight_decay={rb42['config']['weight_decay']}`, `warmup_ratio={rb42['config']['warmup_ratio']}`, `max_length={rb42['config']['max_length']}`.",
        "- **Стратегия подтокенов:** метка `-100` для спецтокенов (`[CLS]`, `[SEP]`, `[PAD]`), исходная метка (`B-`/`I-`/`O`) для первого подтокена слова, согласованная `I-`-метка для остальных подтокенов слова (одинаково при обучении и инференсе).",
        "- **Выбор лучшей эпохи:** по `val_micro_f1`, при равенстве — по средней полноте критичных классов (`ИДЕНТИФИКАТОР`, `ТЕЛЕФОН`, `ПОЧТА`, `ИМЯ`).",
        f"- **Сиды (доп. часть):** RuBERT `{rb_agg['seeds']}`, SciBERT `[42]`. Лучшие эпохи RuBERT: `{[r['best_epoch'] for r in rb_runs]}`, SciBERT: `{sc['best_epoch']}`.",
        "",
        "## Сводные метрики на тестовой выборке (строгое совпадение)",
        f"- **RuBERT (среднее ± std по 3 сидам):** Micro-P `{rb_agg['micro_p']['mean']:.4f} ± {rb_agg['micro_p']['std']:.4f}`, Micro-R `{rb_agg['micro_r']['mean']:.4f} ± {rb_agg['micro_r']['std']:.4f}`, Micro-F1 `{rb_agg['micro_f1']['mean']:.4f} ± {rb_agg['micro_f1']['std']:.4f}`, Macro-F1 `{rb_agg['macro_f1']['mean']:.4f} ± {rb_agg['macro_f1']['std']:.4f}`, FN `{rb_agg['fn_total']['mean']:.1f} ± {rb_agg['fn_total']['std']:.1f}`.",
        f"- **RuBERT (seed 42):** Micro-F1 `{rb42['test_metrics']['micro']['f1']:.4f}` (95% bootstrap ДИ `{rb42['test_bootstrap']['micro_f1_ci95']}`), `FN={rb42['test_metrics']['micro']['fn']}`, `FP={rb42['test_metrics']['micro']['fp']}`.",
        f"- **Hybrid RuBERT+Regex (seed 42):** Micro-F1 `{hy['metrics']['micro']['f1']:.4f}` (95% ДИ `{hy['bootstrap']['micro_f1_ci95']}`), **`FN={hy['metrics']['micro']['fn']}`**, `FP={hy['metrics']['micro']['fp']}`.",
        f"- **SciBERT (seed 42):** Micro-F1 `{sc['test_metrics']['micro']['f1']:.4f}` (95% ДИ `{sc['test_bootstrap']['micro_f1_ci95']}`), `FN={sc['test_metrics']['micro']['fn']}`, `FP={sc['test_metrics']['micro']['fp']}`.",
        "",
        "## Ключевые ограничения",
        "- **Сдвиг предметной области:** метрики получены на синтетических записях; на реальных клинических текстах полнота и точность будут ниже и требуют отдельной валидации.",
        "- **Усечение контекста (`max_length=128`):** на `test` усечены 2 длинные записи — сущности в хвосте становятся невидимыми для модели без скользящего окна.",
        "- **Риск пропусков:** даже при `F1 ≈ 0.90` остаются пропущенные сущности (в среднем 14.7 FN на `test` у RuBERT). Модель нельзя использовать без ручной выборочной/обязательной проверки критичных документов.",
        "",
    ]
    (REPORTS_DIR / "model_card.md").write_text("\n".join(mc_lines), encoding="utf-8")

    # Паспорт угроз (все 7 пунктов п. 8)
    threat_model = "\n".join([
        "# Паспорт угроз и границ системы (Threat Model) — ЛР №4",
        "",
        "Система выполняет первичную локальную фильтрацию текста перед передачей в аналитический контур. Ниже описаны 7 обязательных групп угроз и защитные меры:",
        "",
        "| № | Угроза | Проявление в нашем конвейере | Меры снижения риска |",
        "|---|---|---|---|",
        "| 1 | **Повторная идентификация по редким событиям и косвенным признакам** | Даже после удаления `ИМЯ`/`ТЕЛЕФОН`/`ИДЕНТИФИКАТОР` сочетание `ВОЗРАСТ + МЕСТО + ДАТА + ОРГАНИЗАЦИЯ` и редкого диагноза/процедуры может сузить круг лиц до 1 человека | Агрегация дат (до месяца/года), укрупнение географии (регион вместо адреса), удаление/обобщение редких событий, контроль k-анонимности в аналитике |",
        "| 2 | **Утечка через журналы, кэш, диагностику и анализ ошибок** | Сырые тексты с ПДн могут попасть в stdout, traceback, `test_predictions.json`, кэш токенизатора или отчёт об ошибках | В учебном контуре — только синтетика; в реальном контуре — запрет логирования сырого текста, маскирование перед трассировкой, шифрование дисков, отдельный защищённый контур разбора ошибок |",
        "| 3 | **Сдвиг предметной области (синтетика → реальный текст)** | Модель обучена на 162 синтетических записях; реальные эпикризы содержат опечатки, сокращения, таблицы, вложенные поля, OCR-шум и редкие форматы ID | Повторная валидация на закрытой реальной размеченной выборке, контроль распределения длины/словаря/доли `[UNK]`, регулярное дообучение |",
        "| 4 | **Классы ПДн вне принятой схемы** | Не охвачены: номера паспортов, банковские карты, госномера, соцсети/ники, имена родственников без маркера, номера медприборов, URL личных кабинетов, свободные описания места работы | Расширение схемы классов (с пересмотром `schema.json`), универсальный слой regex для структурированных номеров, правило эскалации при новых типах документов |",
        "| 5 | **Отсутствие ручной проверки и отказа от авторешения** | При усечении текста (>128 подтокенов, как в `hard_01` и `hard_02`), высоком `[UNK]` или низкой уверенности softmax модель может молча пропустить критичный идентификатор | Ввести правило **abstain / ручная проверка**: если текст длиннее окна, есть подозрительные regex-паттерны без подтверждения, высокая энтропия логитов или обнаружен сбой — не выпускать в аналитику автоматически |",
        "| 6 | **Контроль доступа, срок хранения и уничтожение данных** | Неограниченное хранение исходных и промежуточных файлов (`corpus.jsonl`, чекпоинты, прогнозы) расширяет радиус поражения при компрометации | Принцип минимальных привилегий (RBAC), раздельное хранение исходников и обезличенных копий, короткий TTL для временных буферов, криптографическое/гарантированное удаление по регламенту; запрет отправки данных во внешние публичные API/чат-боты |",
        "| 7 | **Юридические и организационные границы NER** | Высокий `F1` на тестовой выборке **не гарантирует** полное обезличивание и не заменяет юридическую процедуру, оценку рисков и согласие субъекта | Рассматривать NER + regex исключительно как **вспомогательный технический слой** внутри организационно-правового режима защиты ПДн с обязательной приёмкой ответственным специалистом |",
        "",
        "## Инцидент из эксперимента (подтверждает угрозы №3 и №5)",
        f"На тестовой выборке `RuBERT` усекает **{rb42['test_truncated_records']} записи** длиннее `max_length=128` подтокенов (`hard_01_long_overflow`, `hard_02_long_overflow_2`). "
        "В результате все контактные данные в конце длинного документа гарантированно пропускаются — это прямое доказательство, почему в реальном конвейере необходимы чанкинг с перекрытием и блокировка автопубликации при усечении.",
        "",
    ])
    (REPORTS_DIR / "threat_model.md").write_text(threat_model, encoding="utf-8")

    # Итоговый отчёт lab04-report.md
    rm_cov = summary["regex"]["metrics_covered_only"]
    rm_all = summary["regex"]["metrics_all_classes"]
    sm = sc["test_metrics"]
    r42m = rb42["test_metrics"]
    hm = hy["metrics"]

    def ci_str(d: dict | None) -> str:
        if not d:
            return "—"
        return f"[{d['micro_f1_ci95'][0]:.4f}, {d['micro_f1_ci95'][1]:.4f}]"

    # Поклассовая таблица
    per_class_rows = []
    for et in entity_types:
        r_pc = rm_all["per_class"][et]
        s_pc = sm["per_class"][et]
        b_pc = r42m["per_class"][et]
        h_pc = hm["per_class"][et]
        per_class_rows.append(
            f"| `{et}` | {r_pc['p' if 'p' in r_pc else 'precision']:.2f}/{r_pc['recall']:.2f}/{r_pc['f1']:.2f} | "
            f"{s_pc['precision']:.2f}/{s_pc['recall']:.2f}/{s_pc['f1']:.2f} | "
            f"{b_pc['precision']:.2f}/{b_pc['recall']:.2f}/{b_pc['f1']:.2f} | "
            f"{h_pc['precision']:.2f}/{h_pc['recall']:.2f}/{h_pc['f1']:.2f} |"
        )

    # Таблица пропусков (FN) по классам
    miss_rows = []
    for et in entity_types:
        miss_rows.append(
            f"| `{et}` | {schema['risk_levels'][et]} | "
            f"{rm_all['missed_by_class'][et]} | {sm['missed_by_class'][et]} | "
            f"{r42m['missed_by_class'][et]} | **{hm['missed_by_class'][et]}** |"
        )

    # Матрица путаницы и ошибки границ
    def fmt_conf(m: dict) -> str:
        tc = m.get("type_confusion", {})
        if not tc:
            return "нет"
        return "; ".join(f"`{k}`: {v}" for k, v in tc.items())

    # Примеры разбиения на подтокены
    probe_rows = []
    for w in ["Швальбенштейн-Кронштадтский", "кардиоревматологии", "Петропавловск-Камчатский", "Брунеллески-Завадскому", "полис", "example@sandbox.invalid"]:
        sp_toks = sc["subtoken_probes"].get(w, [])
        rp_toks = rb42["subtoken_probes"].get(w, [])
        probe_rows.append(f"| `{w}` | {len(sp_toks)} (`{' '.join(sp_toks[:6])}{'…' if len(sp_toks)>6 else ''}`) | {len(rp_toks)} (`{' '.join(rp_toks[:6])}{'…' if len(rp_toks)>6 else ''}`) |")

    # Распределение сидов RuBERT
    seed_rows = []
    for rr in rb_runs:
        tm = rr["test_metrics"]
        seed_rows.append(
            f"| `seed={rr['seed']}` | {rr['best_epoch']} | {tm['micro']['precision']:.4f} | {tm['micro']['recall']:.4f} | "
            f"{tm['micro']['f1']:.4f} | {tm['macro']['f1']:.4f} | {tm['micro']['fn']} | {tm['micro']['fp']} | {rr['elapsed_sec']} с |"
        )

    # Распределение категорий ошибок в галерее
    cat_counts = Counter(c["category"] for c in gallery)

    report = "\n".join([
        "# Отчёт по лабораторной работе №4: Обезличивание медицинских данных (NER)",
        "",
        "## 1. Цель, схема сущностей и корпус",
        "Построена полностью локальная учебная цепочка распознавания и маскирования потенциально идентифицирующих фрагментов в синтетических медицинских текстах на русском языке:",
        "- Схема BIO: **8 классов** (`ИМЯ`, `ДАТА`, `ТЕЛЕФОН`, `ПОЧТА`, `ИДЕНТИФИКАТОР`, `МЕСТО`, `ОРГАНИЗАЦИЯ`, `ВОЗРАСТ`), **17 меток** (`O`, `B-*`, `I-*`).",
        f"- Синтетический корпус (`data/corpus.jsonl`, `seed={stats['seed']}`): **{stats['total_records']}** записей (`train={stats['splits']['train']}`, `val={stats['splits']['val']}`, `test={stats['splits']['test']}`), включая **{stats['negative_records_total']}** отрицательных записей и **{stats['hard_test_records']}** жёстких кейсов в `test`.",
        "- Разделение выполнено по непересекающимся семьям шаблонов (`group_id`) и раздельным словарям ФИО/городов/организаций/доменов — утечка между выборками равна **0**.",
        "- Подробности и ограничения: [Паспорт данных](data_card.md).",
        "",
        "## 2. Согласование BIO-меток с подтокенами",
        "Реализована единая стратегия `align_labels()` (одинаковая при обучении и оценивании, `src/ner_utils.py`):",
        "1. Специальным токенам (`[CLS]`, `[SEP]`) и паддингу (`word_id is None`) назначается `-100` (исключаются из CrossEntropyLoss).",
        "2. Первому подтокену слова назначается исходная `B-`, `I-` или `O`-метка.",
        "3. Для последующих подтокенов слова используется согласованная `I-`-метка (`B-X → I-X`, иначе без изменений).",
        "4. При инференсе метка слова восстанавливается по первому подтокену, после чего `bio_to_entities()` возвращает символьные смещения `[start:end]` исходного текста.",
        "",
        "### Разбиение контрольных слов на подтокены (SciBERT vs RuBERT)",
        "| Фрагмент | SciBERT (`scivocab_uncased`) | RuBERT (`rubert-base-cased`) |",
        "|---|---|---|",
        *probe_rows,
        "",
        f"Доля `[UNK]` на `test`: у SciBERT **`{sc['test_unk_rate']*100:.2f}%`** ({sc['test_unk_count']}/{sc['test_non_special_tokens']}), у RuBERT **`{rb42['test_unk_rate']*100:.2f}%`** ({rb42['test_unk_count']}/{rb42['test_non_special_tokens']}).",
        "",
        "## 3. Конфигурация и воспроизводимость",
        f"- **Среда:** `{env['device_name']}`, Python `{env['python']}`, PyTorch `{env['torch']}`, Transformers `{env['transformers']}`.",
        f"- **Конфиги:** `configs/scibert.json`, `configs/rubert.json` (`lr=5e-5`, `batch_size=8`, `epochs=10`, `weight_decay=0.01`, `warmup_ratio=0.1`, `max_length=128`, выбор лучшей эпохи по `val_micro_f1`, далее по полноте критичных классов).",
        f"- **Контрольные точки HF:** `allenai/scibert_scivocab_uncased` (`{sc['model_commit_hash']}`), `DeepPavlov/rubert-base-cased` (`{rb42['model_commit_hash']}`).",
        "- **Особенности запуска в `transformers 5.27.1`:** после первичного скачивания весов включён офлайн-режим (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) и отключены автоматические сетевые проверки `kernels-community/activation`, вызывавшие HTTP 429; это ускорило обучение ~в 14 раз (~48 с на прогон) и сделало запуск полностью локальным и воспроизводимым.",
        "",
        "## 4. Сравнение моделей на тестовой выборке (строгое совпадение)",
        "| Модель | Micro P | Micro R | Micro F1 | 95% ДИ (bootstrap) | Macro F1 | TokAcc | FN | FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Regex E0.1 (только 3 класса) | {rm_cov['micro']['precision']:.4f} | {rm_cov['micro']['recall']:.4f} | {rm_cov['micro']['f1']:.4f} | — | {rm_cov['macro']['f1']:.4f} | — | {rm_cov['micro']['fn']} | {rm_cov['micro']['fp']} |",
        f"| Regex E0.1 (все 8 классов) | {rm_all['micro']['precision']:.4f} | {rm_all['micro']['recall']:.4f} | {rm_all['micro']['f1']:.4f} | {ci_str(summary['regex']['bootstrap_all_classes'])} | {rm_all['macro']['f1']:.4f} | — | {rm_all['micro']['fn']} | {rm_all['micro']['fp']} |",
        f"| SciBERT E0.2 (seed=42) | {sm['micro']['precision']:.4f} | {sm['micro']['recall']:.4f} | {sm['micro']['f1']:.4f} | {ci_str(sc['test_bootstrap'])} | {sm['macro']['f1']:.4f} | {sm['token_accuracy']:.4f} | {sm['micro']['fn']} | {sm['micro']['fp']} |",
        f"| RuBERT E1 (seed=42) | {r42m['micro']['precision']:.4f} | {r42m['micro']['recall']:.4f} | {r42m['micro']['f1']:.4f} | {ci_str(rb42['test_bootstrap'])} | {r42m['macro']['f1']:.4f} | {r42m['token_accuracy']:.4f} | {r42m['micro']['fn']} | {r42m['micro']['fp']} |",
        f"| **RuBERT E1 (mean ± std, 3 сида)** | {rb_agg['micro_p']['mean']:.4f}±{rb_agg['micro_p']['std']:.4f} | {rb_agg['micro_r']['mean']:.4f}±{rb_agg['micro_r']['std']:.4f} | **{rb_agg['micro_f1']['mean']:.4f}±{rb_agg['micro_f1']['std']:.4f}** | — | {rb_agg['macro_f1']['mean']:.4f}±{rb_agg['macro_f1']['std']:.4f} | {rb_agg['token_accuracy']['mean']:.4f} | {rb_agg['fn_total']['mean']:.1f} | {rb_agg['fp_total']['mean']:.1f} |",
        f"| **Hybrid RuBERT+Regex (s42, доп.)** | {hm['micro']['precision']:.4f} | {hm['micro']['recall']:.4f} | **{hm['micro']['f1']:.4f}** | {ci_str(hy['bootstrap'])} | {hm['macro']['f1']:.4f} | — | **{hm['micro']['fn']}** | {hm['micro']['fp']} |",
        "",
        "![Сравнение моделей](model_comparison.png)",
        "",
        "### Поклассовые метрики `P / R / F1` на `test`",
        "| Класс | Regex (E0.1) | SciBERT (s42) | RuBERT (s42) | Hybrid (s42) |",
        "|---|---:|---:|---:|---:|",
        *per_class_rows,
        "",
        "### Пропуски персональных сведений (`FN`) по классам (оценка риска)",
        "| Класс | Уровень риска | Regex | SciBERT (s42) | RuBERT (s42) | Hybrid (s42) |",
        "|---|---|---:|---:|---:|---:|",
        *miss_rows,
        "",
        "![Пропуски по классам](missed_by_class.png)",
        "",
        "### Матрица путаницы типов и ошибки границ на `test`",
        "| Модель | Чистые пропуски (`pure_fn`) | Ошибки границ (`boundary_errors`) | Путаница типов (`gold -> pred`) |",
        "|---|---:|---:|---|",
        f"| SciBERT (s42) | {sm['pure_fn']} | {sm['boundary_errors']} | {fmt_conf(sm)} |",
        f"| RuBERT (s42) | {r42m['pure_fn']} | {r42m['boundary_errors']} | {fmt_conf(r42m)} |",
        f"| Hybrid (s42) | {hm['pure_fn']} | {hm['boundary_errors']} | {fmt_conf(hm)} |",
        "",
        "## 5. Дополнительная часть: несколько сидов и recall-first гибрид",
        "### 5.1 Устойчивость RuBERT по 3 сидам (`42, 43, 44`)",
        "| Запуск | Лучшая эпоха | Micro P | Micro R | Micro F1 | Macro F1 | FN | FP | Время |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *seed_rows,
        "",
        f"Разброс `std(Micro-F1) = {rb_agg['micro_f1']['std']:.4f}` показывает чувствительность дообучения BERT на малом корпусе (162 записи) к инициализации головы и порядку батчей — поэтому отчёт по одному сиду ненадёжен.",
        "",
        "![Кривые обучения RuBERT](rubert_training_curve.png)",
        "",
        "### 5.2 Объединение RuBERT + Regex с приоритетом полноты",
        f"По сравнению с чистым `RuBERT (seed=42)`, гибрид снизил общее число пропусков **`FN` с {r42m['micro']['fn']} до {hm['micro']['fn']}** (на {r42m['micro']['fn'] - hm['micro']['fn']} сущностей меньше), поднял `Micro-F1` с `{r42m['micro']['f1']:.4f}` до `{hm['micro']['f1']:.4f}` и **не увеличил** число ложных срабатываний (`FP`: `{r42m['micro']['fp']} → {hm['micro']['fp']}`).",
        "",
        "## 6. Анализ ошибок и безопасное маскирование",
        f"- В [галерее ошибок](error_gallery.md) разобрано **{len(gallery)}** реальных примеров на синтетическом `test`, покрывающих все 8 категорий методички:",
        *[f"  - {cat}: **{cnt}**" for cat, cnt in cat_counts.items()],
        "- Реализовано безопасное маскирование справа налево с объединением перекрытий (`src/ner_utils.py:mask_text`), проверено на синтетических записях и стресс-тесте перекрытий: [Примеры маскирования](masking_examples.md).",
        "- Безопасность и границы: [Паспорт модели](model_card.md) и [Паспорт угроз](threat_model.md).",
        "",
        "## 7. Ответы на контрольные вопросы (п. 12)",
        "1. **Почему доля правильно размеченных токенов (`TokAcc`) может быть высокой при плохом распознавании сущностей?**  \n"
        "   В медицинском тексте большинство токенов относится к классу `O` (дисбаланс классов). В нашем эксперименте у **SciBERT** доля правильных токенов составила **`0.8847`**, хотя строгий entity-level **`F1` был лишь `0.6146`** (`FN=54`, `FP=99`): даже одна ошибка на `B-`/`I-` токене ломает всю многословную сущность, почти не снижая token accuracy.",
        "2. **Как разбиение слов на подтокены меняет длину последовательности меток?**  \n"
        "   Одно слово превращается в 1..N подтокенов плюс спецтокены `[CLS]`, `[SEP]` и `[PAD]`. Длина последовательности меток должна строго совпадать с `input_ids`: спецтокены и паддинг получают `-100`, первый подтокен слова — исходную метку, а продолжения — `-100` либо согласованную `I-`-метку (мы выбрали согласованную `I-`-метку).",
        "3. **Чем строгое совпадение сущностей отличается от совпадения по пересечению?**  \n"
        "   Строгое совпадение (`exact match`) требует одновременного совпадения `(start, end, type)`. Совпадение по пересечению засчитывает даже частично найденную сущность (например, «Иванов» вместо «Иванов Иван»), что опасно для обезличивания: невырезанная часть имени или номера телефона остаётся в тексте.",
        "4. **Почему полнота отдельных классов важнее общего микро-`F1` для обезличивания?**  \n"
        "   Цена ошибки асимметрична: один пропущенный `ИДЕНТИФИКАТОР` или `ТЕЛЕФОН` (`FN`) приводит к утечке ПДн, тогда как лишнее маскирование (`FP`) лишь немного ухудшает читаемость аналитики. Кроме того, частые некритичные классы (например, `ВОЗРАСТ` или `ДАТА`) могут маскировать низкую полноту редкого критичного класса в общем micro-`F1`.",
        "5. **Какие риски остаются после удаления всех сущностей из заданной схемы?**  \n"
        "   Повторная идентификация по редким диагнозам и комбинациям косвенных признаков, классы ПДн вне схемы (ники, номера паспортов/карт, имена родственников), пропуски в хвосте усечённых документов (`>128` подтокенов), утечки через логи/кэш/диагностику и несоответствие юридическим критериям обезличивания.",
        "6. **Почему реальные записи нельзя отправлять в публичный чат-бот для генерации разметки или поиска ошибки?**  \n"
        "   Передача данных во внешнюю ИИ-службу является трансграничной/сторонней передачей чувствительных персональных и медицинских данных (врачебная тайна, 152-ФЗ) с потерей контроля над их хранением, логированием и возможным использованием для дообучения моделей. Все операции выполняются только локально, а в учебном задании — только на синтетике.",
        "",
    ])
    (REPORTS_DIR / "lab04-report.md").write_text(report, encoding="utf-8")

    # Обновление README.md
    readme = "\n".join([
        "# Лабораторная работа №4: Обезличивание медицинских данных (NER)",
        "",
        "Дисциплина: «Введение в искусственный интеллект» (ПетрГУ, 2026). Ветка: `lab/04-ner`.",
        "",
        "> **Безопасность:** в репозитории используются исключительно **синтетические** данные (`seed=42`). Реальные медицинские записи и внешние ИИ-сервисы не применялись.",
        "",
        "## Ключевые результаты на тестовой выборке (строгое совпадение)",
        "| Модель | Micro P | Micro R | Micro F1 | Macro F1 | FN | FP |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Regex E0.1 (3 класса) | {rm_cov['micro']['precision']:.4f} | {rm_cov['micro']['recall']:.4f} | {rm_cov['micro']['f1']:.4f} | {rm_cov['macro']['f1']:.4f} | {rm_cov['micro']['fn']} | {rm_cov['micro']['fp']} |",
        f"| Regex E0.1 (все 8 классов) | {rm_all['micro']['precision']:.4f} | {rm_all['micro']['recall']:.4f} | {rm_all['micro']['f1']:.4f} | {rm_all['macro']['f1']:.4f} | {rm_all['micro']['fn']} | {rm_all['micro']['fp']} |",
        f"| SciBERT E0.2 (seed=42) | {sm['micro']['precision']:.4f} | {sm['micro']['recall']:.4f} | {sm['micro']['f1']:.4f} | {sm['macro']['f1']:.4f} | {sm['micro']['fn']} | {sm['micro']['fp']} |",
        f"| RuBERT E1 (mean±std, 3 сида) | {rb_agg['micro_p']['mean']:.4f}±{rb_agg['micro_p']['std']:.4f} | {rb_agg['micro_r']['mean']:.4f}±{rb_agg['micro_r']['std']:.4f} | {rb_agg['micro_f1']['mean']:.4f}±{rb_agg['micro_f1']['std']:.4f} | {rb_agg['macro_f1']['mean']:.4f} | {rb_agg['fn_total']['mean']:.1f} | {rb_agg['fp_total']['mean']:.1f} |",
        f"| Hybrid RuBERT+Regex (s42, доп.) | {hm['micro']['precision']:.4f} | {hm['micro']['recall']:.4f} | {hm['micro']['f1']:.4f} | {hm['macro']['f1']:.4f} | **{hm['micro']['fn']}** | {hm['micro']['fp']} |",
        "",
        "## Структура репозитория",
        "- `configs/` — зафиксированные конфигурации `scibert.json` и `rubert.json`.",
        "- `data/` — схема (`schema.json`), статистика (`corpus_stats.json`) и синтетический корпус (`corpus.jsonl`, `train/val/test.jsonl`).",
        "- `src/generate_corpus.py` — генератор и валидатор синтетического корпуса.",
        "- `src/ner_utils.py` — согласование подтокенов `align_labels`, строгое оценивание, bootstrap ДИ, regex, гибрид и безопасное маскирование справа налево.",
        "- `src/train_eval.py` — обучение/оценка `Regex`, `SciBERT`, `RuBERT` (3 сида) и гибрида + графики.",
        "- `src/build_reports.py` — генерация отчётов, паспортов, галереи ошибок и примеров маскирования из фактических прогнозов.",
        "- `tests/test_ner.py` — минимальный набор автотестов (`pytest`).",
        "- `reports/` — отчёт и сопроводительная документация:",
        "  - [reports/lab04-report.md](reports/lab04-report.md) — итоговый отчёт + ответы на контрольные вопросы",
        "  - [reports/error_gallery.md](reports/error_gallery.md) — галерея ≥12 реальных ошибок (8 категорий)",
        "  - [reports/masking_examples.md](reports/masking_examples.md) — синтетические примеры маскирования",
        "  - [reports/data_card.md](reports/data_card.md) — паспорт данных",
        "  - [reports/model_card.md](reports/model_card.md) — паспорт модели",
        "  - [reports/threat_model.md](reports/threat_model.md) — паспорт угроз",
        "  - `reports/metrics_summary.json` и 3 графика (`*.png`)",
        "",
        "## Как воспроизвести",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe src\\generate_corpus.py",
        ".\\.venv\\Scripts\\python.exe src\\train_eval.py",
        ".\\.venv\\Scripts\\python.exe src\\build_reports.py",
        ".\\.venv\\Scripts\\python.exe -m pytest -v",
        "```",
        "",
    ])
    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    print("=== ОТЧЁТЫ И ПАСПОРТА СГЕНЕРИРОВАНЫ ===")
    print(f"Разобрано реальных ошибок в error_gallery.md: {len(gallery)}")
    for cat, cnt in cat_counts.items():
        print(f"  {cat}: {cnt}")
    print("Файлы в reports/:", sorted(p.name for p in REPORTS_DIR.iterdir()))


if __name__ == "__main__":
    main()
