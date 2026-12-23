from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForTokenClassification, AutoTokenizer

def _noop_kernelize(model=None, *args, **kwargs):
    return model

def _disable_hub_kernels() -> list[str]:
    patched: list[str] = []
    targets = [
        ("transformers.integrations.hub_kernels", "kernelize"),
        ("transformers.integrations.hub_kernels", "_kernels_kernelize"),
        ("transformers.modeling_utils", "kernelize"),
        ("kernels", "kernelize"),
        ("kernels._internals.layer.kernelize", "kernelize"),
    ]
    for mod_name, attr in targets:
        try:
            mod = __import__(mod_name, fromlist=[attr])
            if hasattr(mod, attr):
                setattr(mod, attr, _noop_kernelize)
                patched.append(f"{mod_name}.{attr}")
        except Exception:
            pass
    return patched

_PATCHED_KERNELS = _disable_hub_kernels()
print(f"[offline/no-kernels] patched: {_PATCHED_KERNELS}")


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ner_utils import (
    REGEX_CLASSES,
    align_labels,
    bio_to_entities,
    bootstrap_ci,
    evaluate_entities,
    extract_regex_entities,
    load_jsonl,
    load_schema,
    merge_hybrid_entities,
    reconstruct_word_labels,
)

DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
REPORTS_DIR = ROOT / "reports"
CRITICAL_CLASSES = ["ИДЕНТИФИКАТОР", "ТЕЛЕФОН", "ПОЧТА", "ИМЯ"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_json_safe(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class NERDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        tokenizer,
        label2id: dict[str, int],
        max_length: int,
    ) -> None:
        self.items: list[dict] = []
        for rec in records:
            tokens = rec["tokens"]
            raw_enc = tokenizer(tokens, is_split_into_words=True, truncation=False)
            raw_len = len(raw_enc["input_ids"])

            enc = tokenizer(
                tokens,
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            word_ids = enc.word_ids()
            labels = align_labels(rec["bio_tags"], word_ids, label2id)
            assert len(labels) == len(enc["input_ids"]), "Label/token length mismatch"
            for lbl, wid in zip(labels, word_ids):
                if wid is None:
                    assert lbl == -100, f"Special token label must be -100, got {lbl}"

            covered_words = (max((w for w in word_ids if w is not None), default=-1) + 1)
            item = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": labels,
                "word_ids": word_ids,
                "raw_subtoken_len": raw_len,
                "was_truncated": raw_len > max_length,
                "covered_words": covered_words,
                "total_words": len(tokens),
            }
            if "token_type_ids" in enc:
                item["token_type_ids"] = enc["token_type_ids"]
            self.items.append(item)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        return self.items[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels, word_ids_batch = [], [], [], []
        has_tti = "token_type_ids" in batch[0]
        token_type_ids = [] if has_tti else None

        for x in batch:
            pad_len = max_len - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)
            word_ids_batch.append(x["word_ids"] + [None] * pad_len)
            if has_tti:
                token_type_ids.append(x["token_type_ids"] + [0] * pad_len)

        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "word_ids": word_ids_batch,
            "meta": [
                {
                    "raw_subtoken_len": x["raw_subtoken_len"],
                    "was_truncated": x["was_truncated"],
                    "covered_words": x["covered_words"],
                    "total_words": x["total_words"],
                }
                for x in batch
            ],
        }
        if has_tti:
            out["token_type_ids"] = torch.tensor(token_type_ids, dtype=torch.long)
        return out

    return collate


@torch.no_grad()
def predict_split(
    model,
    loader: DataLoader,
    records: list[dict],
    id2label: dict[int, str],
    entity_types: list[str],
    device: torch.device,
    unk_token_id: int | None,
) -> dict:
    model.eval()
    pred_bio_list: list[list[str]] = []
    pred_ents_list: list[list[dict]] = []
    metas: list[dict] = []
    unk_count = 0
    non_special_count = 0
    rec_idx = 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in batch:
            kwargs["token_type_ids"] = batch["token_type_ids"].to(device)
        outputs = model(**kwargs)
        preds = outputs.logits.argmax(dim=-1).cpu().tolist()
        ids_cpu = batch["input_ids"].tolist()

        for pred_row, id_row, wids, meta in zip(preds, ids_cpu, batch["word_ids"], batch["meta"]):
            rec = records[rec_idx]
            rec_idx += 1
            for tid, wid in zip(id_row, wids):
                if wid is not None:
                    non_special_count += 1
                    if unk_token_id is not None and tid == unk_token_id:
                        unk_count += 1
            wbio = reconstruct_word_labels(pred_row, wids, id2label, len(rec["tokens"]))
            ents = bio_to_entities(wbio, rec["token_offsets"], rec["text"])
            pred_bio_list.append(wbio)
            pred_ents_list.append(ents)
            metas.append(meta)

    metrics = evaluate_entities(records, pred_ents_list, entity_types, pred_bio_list)
    crit_recall = float(np.mean([metrics["per_class"][c]["recall"] for c in CRITICAL_CLASSES]))
    unk_rate = (unk_count / non_special_count) if non_special_count > 0 else 0.0
    return {
        "metrics": metrics,
        "crit_recall": round(crit_recall, 4),
        "unk_rate": round(unk_rate, 4),
        "unk_count": unk_count,
        "non_special_count": non_special_count,
        "pred_bio_list": pred_bio_list,
        "pred_ents_list": pred_ents_list,
        "metas": metas,
    }


def serialize_predictions(records: list[dict], pred_ents_list: list[list[dict]], pred_bio_list: list[list[str]] | None, metas: list[dict] | None) -> list[dict]:
    out = []
    for i, (rec, ents) in enumerate(zip(records, pred_ents_list)):
        item = {
            "id": rec["id"],
            "group_id": rec["group_id"],
            "is_negative": rec["is_negative"],
            "tags": rec["tags"],
            "pred_entities": ents,
        }
        if pred_bio_list is not None:
            item["pred_bio"] = pred_bio_list[i]
        if metas is not None:
            item["meta"] = metas[i]
        out.append(item)
    return out


def run_regex_baseline(test_records: list[dict], entity_types: list[str]) -> dict:
    pred_ents = [extract_regex_entities(r["text"]) for r in test_records]
    metrics_all = evaluate_entities(test_records, pred_ents, entity_types, None)
    ci_all = bootstrap_ci(test_records, pred_ents, entity_types, n_boot=1000, seed=42)

    # Отдельная оценка строго по классам, охваченным правилами (ПОЧТА, ТЕЛЕФОН, ИДЕНТИФИКАТОР)
    cov_records = []
    cov_preds = []
    for r, pe in zip(test_records, pred_ents):
        rc = dict(r)
        rc["entities"] = [e for e in r["entities"] if e["type"] in REGEX_CLASSES]
        cov_records.append(rc)
        cov_preds.append([e for e in pe if e["type"] in REGEX_CLASSES])
    metrics_cov = evaluate_entities(cov_records, cov_preds, REGEX_CLASSES, None)

    out_dir = RUNS_DIR / "regex"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "test_predictions.json").write_text(
        json.dumps(serialize_predictions(test_records, pred_ents, None, None), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    res = {
        "name": "E0.1_regex",
        "covered_classes": REGEX_CLASSES,
        "metrics_all_classes": metrics_all,
        "bootstrap_all_classes": ci_all,
        "metrics_covered_only": metrics_cov,
    }
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[E0.1 Regex] covered_only P={metrics_cov['micro']['precision']:.4f} "
        f"R={metrics_cov['micro']['recall']:.4f} F1={metrics_cov['micro']['f1']:.4f} "
        f"| all_classes F1={metrics_all['micro']['f1']:.4f} FN={metrics_all['micro']['fn']}"
    )
    return {"summary": res, "pred_ents": pred_ents}


def train_one_run(
    cfg: dict,
    seed: int,
    schema: dict,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    device: torch.device,
) -> dict:
    set_seed(seed)
    exp_tag = f"{cfg['experiment']}_seed{seed}"
    out_dir = RUNS_DIR / exp_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = cfg["model_name"]
    entity_types = schema["entity_types"]
    label2id = {k: int(v) for k, v in schema["label2id"].items()}
    id2label = {int(k): v for k, v in schema["id2label"].items()}

    print(f"\n=== Запуск {exp_tag} | {model_name} | seed={seed} | device={device} ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    assert tokenizer.is_fast, f"Fast tokenizer required for word_ids(): {model_name}"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    unk_id = tokenizer.unk_token_id

    collate_fn = make_collate_fn(pad_id)
    train_ds = NERDataset(train_records, tokenizer, label2id, cfg["max_length"])
    val_ds = NERDataset(val_records, tokenizer, label2id, cfg["max_length"])
    test_ds = NERDataset(test_records, tokenizer, label2id, cfg["max_length"])

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_fn, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_fn)

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    total_steps = len(train_loader) * cfg["epochs"]
    warmup_steps = max(1, int(total_steps * cfg["warmup_ratio"]))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    best_score = (-1.0, -1.0)
    best_epoch = 0
    best_state = None
    best_val_metrics = None

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            kwargs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "labels": batch["labels"].to(device),
            }
            if "token_type_ids" in batch:
                kwargs["token_type_ids"] = batch["token_type_ids"].to(device)
            outputs = model(**kwargs)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        val_res = predict_split(model, val_loader, val_records, id2label, entity_types, device, unk_id)
        vm = val_res["metrics"]
        score = (vm["micro"]["f1"], val_res["crit_recall"])
        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_micro_p": vm["micro"]["precision"],
            "val_micro_r": vm["micro"]["recall"],
            "val_micro_f1": vm["micro"]["f1"],
            "val_macro_f1": vm["macro"]["f1"],
            "val_crit_recall": val_res["crit_recall"],
            "val_token_acc": vm["token_accuracy"],
        })
        mark = ""
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_val_metrics = vm
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = " *BEST*"
        print(
            f"  ep {epoch:02d}/{cfg['epochs']} | loss={avg_loss:.4f} | "
            f"val F1={vm['micro']['f1']:.4f} (R={vm['micro']['recall']:.4f}, critR={val_res['crit_recall']:.4f}, tokAcc={vm['token_accuracy']:.4f}){mark}"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_res = predict_split(model, test_loader, test_records, id2label, entity_types, device, unk_id)
    tm = test_res["metrics"]
    ci = bootstrap_ci(test_records, test_res["pred_ents_list"], entity_types, n_boot=1000, seed=seed)
    elapsed = round(time.time() - t0, 2)

    subtoken_probes = {}
    for w in ["Швальбенштейн-Кронштадтский", "кардиоревматологии", "Петропавловск-Камчатский", "Брунеллески-Завадскому", "полис", "example@sandbox.invalid"]:
        subtoken_probes[w] = tokenizer.tokenize(w)

    commit_hash = getattr(model.config, "_commit_hash", None)
    run_summary = {
        "exp_tag": exp_tag,
        "experiment": cfg["experiment"],
        "model_name": model_name,
        "model_commit_hash": commit_hash,
        "tokenizer_class": tokenizer.__class__.__name__,
        "vocab_size": tokenizer.vocab_size,
        "seed": seed,
        "config": cfg,
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed,
        "test_unk_rate": test_res["unk_rate"],
        "test_unk_count": test_res["unk_count"],
        "test_non_special_tokens": test_res["non_special_count"],
        "test_truncated_records": sum(1 for m in test_res["metas"] if m["was_truncated"]),
        "val_metrics_best": best_val_metrics,
        "test_metrics": tm,
        "test_bootstrap": ci,
        "history": history,
        "subtoken_probes": subtoken_probes,
    }
    (out_dir / "metrics.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "test_predictions.json").write_text(
        json.dumps(
            serialize_predictions(test_records, test_res["pred_ents_list"], test_res["pred_bio_list"], test_res["metas"]),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"--> TEST {exp_tag}: P={tm['micro']['precision']:.4f} R={tm['micro']['recall']:.4f} "
        f"F1={tm['micro']['f1']:.4f} (95%CI {ci['micro_f1_ci95']}) | "
        f"MacroF1={tm['macro']['f1']:.4f} | TokAcc={tm['token_accuracy']:.4f} | "
        f"FN={tm['micro']['fn']} | FP={tm['micro']['fp']} | UNK={test_res['unk_rate']*100:.1f}% | {elapsed}s"
    )

    pred_ents = test_res["pred_ents_list"]
    pred_metas = test_res["metas"]
    del model, optimizer, scheduler, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"summary": run_summary, "pred_ents": pred_ents, "metas": pred_metas}


def make_charts(
    regex_res: dict,
    scibert_res: dict,
    rubert_runs: list[dict],
    hybrid_res: dict,
    entity_types: list[str],
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"

    # 1. Общее сравнение моделей
    labels = ["Regex\n(все классы)", "SciBERT\n(E0.2)", "RuBERT\n(средн. 3 сида)", "Hybrid\nRuBERT+Regex"]
    rub_p = float(np.mean([r["summary"]["test_metrics"]["micro"]["precision"] for r in rubert_runs]))
    rub_r = float(np.mean([r["summary"]["test_metrics"]["micro"]["recall"] for r in rubert_runs]))
    rub_f = float(np.mean([r["summary"]["test_metrics"]["micro"]["f1"] for r in rubert_runs]))
    rub_mf = float(np.mean([r["summary"]["test_metrics"]["macro"]["f1"] for r in rubert_runs]))

    rm = regex_res["summary"]["metrics_all_classes"]
    sm = scibert_res["summary"]["test_metrics"]
    hm = hybrid_res["metrics"]

    vals_p = [rm["micro"]["precision"], sm["micro"]["precision"], rub_p, hm["micro"]["precision"]]
    vals_r = [rm["micro"]["recall"], sm["micro"]["recall"], rub_r, hm["micro"]["recall"]]
    vals_f = [rm["micro"]["f1"], sm["micro"]["f1"], rub_f, hm["micro"]["f1"]]
    vals_mf = [rm["macro"]["f1"], sm["macro"]["f1"], rub_mf, hm["macro"]["f1"]]

    x = np.arange(len(labels))
    w = 0.19
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(x - 1.5 * w, vals_p, w, label="Micro P")
    ax.bar(x - 0.5 * w, vals_r, w, label="Micro R")
    ax.bar(x + 0.5 * w, vals_f, w, label="Micro F1")
    ax.bar(x + 1.5 * w, vals_mf, w, label="Macro F1")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение моделей NER на тестовой выборке (строгое совпадение)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Число пропусков (FN) по классам
    r42 = rubert_runs[0]["summary"]["test_metrics"]["missed_by_class"]
    s42 = sm["missed_by_class"]
    h42 = hm["missed_by_class"]

    x2 = np.arange(len(entity_types))
    w2 = 0.27
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(x2 - w2, [s42[c] for c in entity_types], w2, label="SciBERT (seed 42)")
    ax.bar(x2, [r42[c] for c in entity_types], w2, label="RuBERT (seed 42)")
    ax.bar(x2 + w2, [h42[c] for c in entity_types], w2, label="Hybrid RuBERT+Regex (seed 42)")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%d", fontsize=8, padding=2)
    ax.set_xticks(x2)
    ax.set_xticklabels(entity_types, rotation=20, ha="right")
    ax.set_ylabel("Пропущенные сущности (FN)")
    ax.set_title("Пропуски персональных сведений (FN) по классам на test")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "missed_by_class.png", dpi=150)
    plt.close(fig)

    # 3. Кривые обучения RuBERT (3 сида)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for r in rubert_runs:
        s = r["summary"]["seed"]
        hist = r["summary"]["history"]
        eps = [h["epoch"] for h in hist]
        ax1.plot(eps, [h["train_loss"] for h in hist], marker="o", label=f"seed {s}")
        ax2.plot(eps, [h["val_micro_f1"] for h in hist], marker="o", label=f"seed {s}")
    ax1.set_title("Train Loss (RuBERT)")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()
    ax2.set_title("Val Entity Micro-F1 (RuBERT)")
    ax2.set_xlabel("Эпоха")
    ax2.set_ylabel("Micro-F1")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "rubert_training_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    schema = load_schema()
    entity_types = schema["entity_types"]
    train_records = load_jsonl(DATA_DIR / "train.jsonl")
    val_records = load_jsonl(DATA_DIR / "val.jsonl")
    test_records = load_jsonl(DATA_DIR / "test.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env_info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "transformers": __import__("transformers").__version__,
        "numpy": np.__version__,
    }
    print("Environment:", json.dumps(env_info, ensure_ascii=False))

    # E0.1 Regex
    regex_res = run_regex_baseline(test_records, entity_types)

    # E0.2 SciBERT (seed 42)
    scibert_cfg = load_json_safe(ROOT / "configs/scibert.json")
    scibert_res = train_one_run(scibert_cfg, scibert_cfg["seeds"][0], schema, train_records, val_records, test_records, device)

    # E1 RuBERT (3 seeds: 42, 43, 44)
    rubert_cfg = load_json_safe(ROOT / "configs/rubert.json")
    rubert_runs = []
    for sd in rubert_cfg["seeds"]:
        rubert_runs.append(train_one_run(rubert_cfg, sd, schema, train_records, val_records, test_records, device))

    # Дополнительная часть: гибрид RuBERT (seed 42) + Regex с приоритетом полноты
    rubert_seed42 = rubert_runs[0]
    hybrid_ents_list = []
    for m_ents, r_ents in zip(rubert_seed42["pred_ents"], regex_res["pred_ents"]):
        hybrid_ents_list.append(merge_hybrid_entities(m_ents, r_ents))
    hybrid_metrics = evaluate_entities(test_records, hybrid_ents_list, entity_types, None)
    hybrid_ci = bootstrap_ci(test_records, hybrid_ents_list, entity_types, n_boot=1000, seed=42)
    hybrid_dir = RUNS_DIR / "hybrid_rubert_regex_seed42"
    hybrid_dir.mkdir(parents=True, exist_ok=True)
    hybrid_summary = {
        "name": "Extra_hybrid_rubert_regex_seed42",
        "base_model": rubert_seed42["summary"]["exp_tag"],
        "metrics": hybrid_metrics,
        "bootstrap": hybrid_ci,
    }
    (hybrid_dir / "metrics.json").write_text(json.dumps(hybrid_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (hybrid_dir / "test_predictions.json").write_text(
        json.dumps(serialize_predictions(test_records, hybrid_ents_list, None, rubert_seed42["metas"]), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"\n[EXTRA Hybrid RuBERT+Regex seed42] P={hybrid_metrics['micro']['precision']:.4f} "
        f"R={hybrid_metrics['micro']['recall']:.4f} F1={hybrid_metrics['micro']['f1']:.4f} "
        f"(95%CI {hybrid_ci['micro_f1_ci95']}) | FN={hybrid_metrics['micro']['fn']} | FP={hybrid_metrics['micro']['fp']}"
    )

    # Агрегация RuBERT по 3 сидам (mean ± std)
    def agg(fn):
        arr = np.array([fn(r["summary"]["test_metrics"]) for r in rubert_runs], dtype=float)
        return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4), "values": [round(float(x), 4) for x in arr]}

    rubert_agg = {
        "seeds": rubert_cfg["seeds"],
        "micro_p": agg(lambda m: m["micro"]["precision"]),
        "micro_r": agg(lambda m: m["micro"]["recall"]),
        "micro_f1": agg(lambda m: m["micro"]["f1"]),
        "macro_f1": agg(lambda m: m["macro"]["f1"]),
        "token_accuracy": agg(lambda m: m["token_accuracy"]),
        "fn_total": agg(lambda m: m["micro"]["fn"]),
        "fp_total": agg(lambda m: m["micro"]["fp"]),
    }

    make_charts(regex_res, scibert_res, rubert_runs, hybrid_summary, entity_types)

    summary = {
        "environment": env_info,
        "regex": regex_res["summary"],
        "scibert": scibert_res["summary"],
        "rubert_runs": [r["summary"] for r in rubert_runs],
        "rubert_agg_3seeds": rubert_agg,
        "hybrid_seed42": hybrid_summary,
    }
    (RUNS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ИТОГОВАЯ СВОДКА НА TEST ===")
    print(f"{'Модель':28s} | {'P':>6s} | {'R':>6s} | {'F1':>6s} | {'MacroF1':>7s} | {'TokAcc':>6s} | {'FN':>3s} | {'FP':>3s}")
    print("-" * 82)
    rmc = regex_res["summary"]["metrics_covered_only"]
    rma = regex_res["summary"]["metrics_all_classes"]
    sm = scibert_res["summary"]["test_metrics"]
    r42 = rubert_runs[0]["summary"]["test_metrics"]
    hm = hybrid_metrics
    print(f"{'Regex (3 класса)':28s} | {rmc['micro']['precision']:6.4f} | {rmc['micro']['recall']:6.4f} | {rmc['micro']['f1']:6.4f} | {rmc['macro']['f1']:7.4f} | {'—':>6s} | {rmc['micro']['fn']:3d} | {rmc['micro']['fp']:3d}")
    print(f"{'Regex (все 8 классов)':28s} | {rma['micro']['precision']:6.4f} | {rma['micro']['recall']:6.4f} | {rma['micro']['f1']:6.4f} | {rma['macro']['f1']:7.4f} | {'—':>6s} | {rma['micro']['fn']:3d} | {rma['micro']['fp']:3d}")
    print(f"{'SciBERT (E0.2, seed=42)':28s} | {sm['micro']['precision']:6.4f} | {sm['micro']['recall']:6.4f} | {sm['micro']['f1']:6.4f} | {sm['macro']['f1']:7.4f} | {sm['token_accuracy']:6.4f} | {sm['micro']['fn']:3d} | {sm['micro']['fp']:3d}")
    print(f"{'RuBERT (E1, seed=42)':28s} | {r42['micro']['precision']:6.4f} | {r42['micro']['recall']:6.4f} | {r42['micro']['f1']:6.4f} | {r42['macro']['f1']:7.4f} | {r42['token_accuracy']:6.4f} | {r42['micro']['fn']:3d} | {r42['micro']['fp']:3d}")
    print(f"{'RuBERT (mean, 3 seeds)':28s} | {rubert_agg['micro_p']['mean']:6.4f} | {rubert_agg['micro_r']['mean']:6.4f} | {rubert_agg['micro_f1']['mean']:6.4f} | {rubert_agg['macro_f1']['mean']:7.4f} | {rubert_agg['token_accuracy']['mean']:6.4f} | {rubert_agg['fn_total']['mean']:3.1f} | {rubert_agg['fp_total']['mean']:3.1f}")
    print(f"{'Hybrid RuBERT+Regex (s42)':28s} | {hm['micro']['precision']:6.4f} | {hm['micro']['recall']:6.4f} | {hm['micro']['f1']:6.4f} | {hm['macro']['f1']:7.4f} | {'—':>6s} | {hm['micro']['fn']:3d} | {hm['micro']['fp']:3d}")
    print("\nRuBERT 3 seeds std: "
          f"P={rubert_agg['micro_p']['std']:.4f}, R={rubert_agg['micro_r']['std']:.4f}, "
          f"F1={rubert_agg['micro_f1']['std']:.4f}, MacroF1={rubert_agg['macro_f1']['std']:.4f}")
    print(f"SciBERT [UNK] rate на test: {scibert_res['summary']['test_unk_rate']*100:.2f}% | "
          f"RuBERT (s42) [UNK] rate на test: {rubert_runs[0]['summary']['test_unk_rate']*100:.2f}%")
    print(f"Усечено записей (>128 подтокенов) на test: {rubert_runs[0]['summary']['test_truncated_records']}")
    print("Графики сохранены: reports/model_comparison.png, reports/missed_by_class.png, reports/rubert_training_curve.png")


if __name__ == "__main__":
    main()
