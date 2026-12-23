# Лабораторная работа №4: Обезличивание медицинских данных (NER)

Дисциплина: «Введение в искусственный интеллект» (ПетрГУ, 2026). Ветка: `lab/04-ner`.

> **Безопасность:** в репозитории используются исключительно **синтетические** данные (`seed=42`). Реальные медицинские записи и внешние ИИ-сервисы не применялись.

## Ключевые результаты на тестовой выборке (строгое совпадение)
| Модель | Micro P | Micro R | Micro F1 | Macro F1 | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| Regex E0.1 (3 класса) | 0.9841 | 0.8611 | 0.9185 | 0.9096 | 10 | 1 |
| Regex E0.1 (все 8 классов) | 0.9841 | 0.3523 | 0.5188 | 0.3411 | 114 | 1 |
| SciBERT E0.2 (seed=42) | 0.5520 | 0.6932 | 0.6146 | 0.6077 | 54 | 99 |
| RuBERT E1 (mean±std, 3 сида) | 0.8882±0.0313 | 0.9167±0.0262 | 0.9022±0.0288 | 0.8934 | 14.7 | 20.3 |
| Hybrid RuBERT+Regex (s42, доп.) | 0.8564 | 0.9148 | 0.8846 | 0.8695 | **15** | 27 |

## Структура репозитория
- `configs/` — зафиксированные конфигурации `scibert.json` и `rubert.json`.
- `data/` — схема (`schema.json`), статистика (`corpus_stats.json`) и синтетический корпус (`corpus.jsonl`, `train/val/test.jsonl`).
- `src/generate_corpus.py` — генератор и валидатор синтетического корпуса.
- `src/ner_utils.py` — согласование подтокенов `align_labels`, строгое оценивание, bootstrap ДИ, regex, гибрид и безопасное маскирование справа налево.
- `src/train_eval.py` — обучение/оценка `Regex`, `SciBERT`, `RuBERT` (3 сида) и гибрида + графики.
- `src/build_reports.py` — генерация отчётов, паспортов, галереи ошибок и примеров маскирования из фактических прогнозов.
- `tests/test_ner.py` — минимальный набор автотестов (`pytest`).
- `reports/` — отчёт и сопроводительная документация:
  - [reports/lab04-report.md](reports/lab04-report.md) — итоговый отчёт + ответы на контрольные вопросы
  - [reports/error_gallery.md](reports/error_gallery.md) — галерея ≥12 реальных ошибок (8 категорий)
  - [reports/masking_examples.md](reports/masking_examples.md) — синтетические примеры маскирования
  - [reports/data_card.md](reports/data_card.md) — паспорт данных
  - [reports/model_card.md](reports/model_card.md) — паспорт модели
  - [reports/threat_model.md](reports/threat_model.md) — паспорт угроз
  - `reports/metrics_summary.json` и 3 графика (`*.png`)

## Как воспроизвести
```powershell
.\.venv\Scripts\python.exe src\generate_corpus.py
.\.venv\Scripts\python.exe src\train_eval.py
.\.venv\Scripts\python.exe src\build_reports.py
.\.venv\Scripts\python.exe -m pytest -v
```
