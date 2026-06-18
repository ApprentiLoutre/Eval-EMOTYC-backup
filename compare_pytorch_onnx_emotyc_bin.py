#!/usr/bin/env python3
"""
Compare EMOTYC_bin/pytorch_model.bin et EMOTYC_bin/model.onnx.

Conditions:
- 1 input = 1 cellule TEXT;
- aucun contexte;
- aucun template;
- add_special_tokens=False;
- seuil de binarisation: 0.5 par defaut.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    ALL_LABELS,
    compute_group_f1_from_per_label,
    compute_metrics,
    load_gold_xlsx,
    write_json,
)


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
DEFAULT_XLSX = SCRIPT_DIR / "golds" / "CyberAdoAgg_gold_global_total.xlsx"
DEFAULT_MODEL_DIR = WORKSPACE_DIR / "EMOTYC_bin"
DEFAULT_TOKENIZER_PATH = SCRIPT_DIR / "model_onnx" / "tokenizer.json"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results" / "compare_pytorch_onnx_emotyc_bin"


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    out = np.empty_like(x, dtype=np.float32)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def labels_from_config(config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = config.get("id2label", {})
    return [raw.get(str(index), f"LABEL_{index}") for index in range(len(raw))]


def assert_label_order(model_dir: Path) -> None:
    labels = labels_from_config(model_dir / "config.json")
    if labels != ALL_LABELS:
        raise SystemExit(f"Ordre des labels incompatible dans {model_dir / 'config.json'}")


def load_tokenizer(tokenizer_path: Path) -> Any:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=512)
    return tokenizer


def encode_batch(
    *,
    tokenizer: Any,
    texts: list[str],
    pad_id: int,
    input_names: set[str],
) -> dict[str, np.ndarray]:
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    max_len = max((len(encoding.ids) for encoding in encodings), default=1)
    max_len = max(max_len, 1)

    input_ids = np.full((len(encodings), max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(encodings), max_len), dtype=np.int64)

    for row_index, encoding in enumerate(encodings):
        ids = encoding.ids or [pad_id]
        input_ids[row_index, : len(ids)] = ids
        attention_mask[row_index, : len(ids)] = 1

    inputs: dict[str, np.ndarray] = {"input_ids": input_ids}
    if "attention_mask" in input_names:
        inputs["attention_mask"] = attention_mask
    if "token_type_ids" in input_names:
        inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
    return inputs


def load_onnx_session(model_dir: Path, intra_threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_cpu_mem_arena = True
    options.enable_mem_pattern = True
    options.log_severity_level = 3

    providers = ["CPUExecutionProvider"]
    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(model_dir / "model.onnx"), sess_options=options, providers=providers)


def predict_onnx(
    *,
    texts: list[str],
    tokenizer: Any,
    model_dir: Path,
    batch_size: int,
    intra_threads: int,
) -> np.ndarray:
    session = load_onnx_session(model_dir, intra_threads=intra_threads)
    input_names = {inp.name for inp in session.get_inputs()}
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 1

    all_logits: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        inputs = encode_batch(
            tokenizer=tokenizer,
            texts=batch_texts,
            pad_id=int(pad_id),
            input_names=input_names,
        )
        logits = np.asarray(session.run(None, inputs)[0], dtype=np.float32)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)
        all_logits.append(logits)

    return sigmoid(np.vstack(all_logits))


def predict_pytorch(
    *,
    texts: list[str],
    tokenizer: Any,
    model_dir: Path,
    batch_size: int,
    intra_threads: int,
) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.set_num_threads(intra_threads)
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    model_input_names = {"input_ids", "attention_mask"}
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 1

    all_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            inputs_np = encode_batch(
                tokenizer=tokenizer,
                texts=batch_texts,
                pad_id=int(pad_id),
                input_names=model_input_names,
            )
            inputs_torch = {
                name: torch.from_numpy(value).long()
                for name, value in inputs_np.items()
                if name in model_input_names
            }
            outputs = model(**inputs_torch)
            all_logits.append(outputs.logits.detach().cpu().numpy().astype(np.float32))

    return sigmoid(np.vstack(all_logits))


def compact_global_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("micro_f1", "macro_f1", "exact_match", "exact_match_count", "n_samples", "n_labels")
    compact = {}
    for key in keys:
        if key not in metrics:
            continue
        value = metrics[key]
        compact[key] = round(value, 4) if isinstance(value, float) and math.isfinite(value) else value
    return compact


def build_model_summary(
    *,
    name: str,
    probs: np.ndarray,
    gold: np.ndarray,
    threshold: float,
    source_xlsx: Path,
    model_dir: Path,
    tokenizer_path: Path,
) -> dict[str, Any]:
    pred = (probs >= threshold).astype(np.int8)
    per_label, global_metrics = compute_metrics(gold, pred, ALL_LABELS)
    return {
        "model_name": name,
        "source_xlsx": source_xlsx.name,
        "n_samples": int(gold.shape[0]),
        "threshold": threshold,
        "template": None,
        "use_context": False,
        "input_policy": "one_TEXT_cell_equals_one_input",
        "add_special_tokens": False,
        "model_dir": str(model_dir),
        "tokenizer_path": str(tokenizer_path),
        "global_metrics": compact_global_metrics(global_metrics),
        "group_macro_f1": compute_group_f1_from_per_label(per_label),
        "per_label": per_label,
    }


def compare_predictions(
    *,
    pytorch_probs: np.ndarray,
    onnx_probs: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    pytorch_pred = (pytorch_probs >= threshold).astype(np.int8)
    onnx_pred = (onnx_probs >= threshold).astype(np.int8)
    diff = pytorch_pred != onnx_pred
    abs_prob_diff = np.abs(pytorch_probs - onnx_probs)

    per_label = []
    for index, label in enumerate(ALL_LABELS):
        per_label.append(
            {
                "label": label,
                "prediction_disagreements": int(diff[:, index].sum()),
                "prediction_disagreement_rate": round(float(diff[:, index].mean()), 6),
                "max_abs_probability_diff": round(float(abs_prob_diff[:, index].max()), 8),
                "mean_abs_probability_diff": round(float(abs_prob_diff[:, index].mean()), 8),
            }
        )

    return {
        "total_binary_decisions": int(diff.size),
        "prediction_disagreements": int(diff.sum()),
        "prediction_disagreement_rate": round(float(diff.mean()), 8),
        "rows_with_any_prediction_disagreement": int(diff.any(axis=1).sum()),
        "rows_with_any_prediction_disagreement_rate": round(float(diff.any(axis=1).mean()), 8),
        "max_abs_probability_diff": round(float(abs_prob_diff.max()), 8),
        "mean_abs_probability_diff": round(float(abs_prob_diff.mean()), 8),
        "median_abs_probability_diff": round(float(np.median(abs_prob_diff)), 8),
        "p95_abs_probability_diff": round(float(np.quantile(abs_prob_diff, 0.95)), 8),
        "per_label": per_label,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare pytorch_model.bin et model.onnx pour EMOTYC_bin."
    )
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="Fichier gold .xlsx")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Dossier EMOTYC_bin")
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=DEFAULT_TOKENIZER_PATH,
        help="Tokenizer JSON utilise pour PyTorch et ONNX",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Dossier de sortie")
    parser.add_argument("--threshold", type=float, default=0.5, help="Seuil de binarisation")
    parser.add_argument("--batch-size", type=int, default=64, help="Taille de batch")
    parser.add_argument("--intra-threads", type=int, default=2, help="Threads CPU")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    xlsx_path = args.xlsx.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    tokenizer_path = args.tokenizer_path.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    assert_label_order(model_dir)
    _, texts, gold = load_gold_xlsx(str(xlsx_path))
    tokenizer = load_tokenizer(tokenizer_path)

    print(f"Inference ONNX sur {len(texts)} lignes TEXT brutes...")
    onnx_probs = predict_onnx(
        texts=texts,
        tokenizer=tokenizer,
        model_dir=model_dir,
        batch_size=args.batch_size,
        intra_threads=args.intra_threads,
    )

    print(f"Inference PyTorch sur {len(texts)} lignes TEXT brutes...")
    pytorch_probs = predict_pytorch(
        texts=texts,
        tokenizer=tokenizer,
        model_dir=model_dir,
        batch_size=args.batch_size,
        intra_threads=args.intra_threads,
    )

    summaries = {
        "onnx": build_model_summary(
            name="onnx",
            probs=onnx_probs,
            gold=gold,
            threshold=args.threshold,
            source_xlsx=xlsx_path,
            model_dir=model_dir,
            tokenizer_path=tokenizer_path,
        ),
        "pytorch": build_model_summary(
            name="pytorch",
            probs=pytorch_probs,
            gold=gold,
            threshold=args.threshold,
            source_xlsx=xlsx_path,
            model_dir=model_dir,
            tokenizer_path=tokenizer_path,
        ),
    }
    comparison = {
        "source_xlsx": str(xlsx_path),
        "model_dir": str(model_dir),
        "conditions": {
            "template": None,
            "use_context": False,
            "input_policy": "one_TEXT_cell_equals_one_input",
            "threshold": args.threshold,
            "add_special_tokens": False,
            "tokenizer_path": str(tokenizer_path),
        },
        "metrics": {
            name: {
                "global_metrics": summary["global_metrics"],
                "group_macro_f1": summary["group_macro_f1"],
            }
            for name, summary in summaries.items()
        },
        "pytorch_vs_onnx": compare_predictions(
            pytorch_probs=pytorch_probs,
            onnx_probs=onnx_probs,
            threshold=args.threshold,
        ),
    }

    write_json(out_dir / "onnx_summary.json", summaries["onnx"])
    write_json(out_dir / "pytorch_summary.json", summaries["pytorch"])
    write_json(out_dir / "comparison_summary.json", comparison)

    print("\nComparaison globale")
    print("modele\tmicro_f1\tmacro_f1\texact_match")
    for name in ("onnx", "pytorch"):
        metrics = summaries[name]["global_metrics"]
        print(
            f"{name}\t{metrics['micro_f1']:.4f}\t"
            f"{metrics['macro_f1']:.4f}\t{metrics['exact_match']:.4f}"
        )

    diff = comparison["pytorch_vs_onnx"]
    print("\nEcarts PyTorch vs ONNX")
    print(f"decisions divergentes: {diff['prediction_disagreements']} / {diff['total_binary_decisions']}")
    print(f"lignes avec au moins une divergence: {diff['rows_with_any_prediction_disagreement']}")
    print(f"max abs diff proba: {diff['max_abs_probability_diff']}")
    print(f"mean abs diff proba: {diff['mean_abs_probability_diff']}")
    print(f"\nResumes ecrits dans: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
