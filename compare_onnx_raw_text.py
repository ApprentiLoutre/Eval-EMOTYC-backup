#!/usr/bin/env python3
"""
Compare deux modeles EMOTYC ONNX sur les cellules TEXT brutes.

Conditions d'inference:
- 1 input = 1 cellule de la colonne TEXT;
- aucune injection de contexte;
- aucun template;
- tokenisation avec add_special_tokens=False;
- seuil de binarisation par defaut: 0.5.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from dataclasses import dataclass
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
DEFAULT_FIRST_MODEL_DIR = WORKSPACE_DIR / "EMOTYC_bin"
DEFAULT_SECOND_MODEL_DIR = SCRIPT_DIR / "model_onnx"
DEFAULT_TOKENIZER_PATH = DEFAULT_SECOND_MODEL_DIR / "tokenizer.json"
DEFAULT_IMPLEMENTATION = DEFAULT_FIRST_MODEL_DIR / "implementation_officielle.py"
DEFAULT_OUT_DIR = SCRIPT_DIR / "results" / "compare_onnx_raw_text"


@dataclass(frozen=True)
class RawTextPredictor:
    session: Any
    tokenizer: Any
    labels: list[str]
    input_names: set[str]
    pad_id: int

    def predict_texts(self, texts: list[str], batch_size: int) -> np.ndarray:
        all_probs: list[np.ndarray] = []

        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            inputs = encode_batch_without_special_tokens(
                tokenizer=self.tokenizer,
                texts=batch_texts,
                pad_id=self.pad_id,
                input_names=self.input_names,
            )
            logits = np.asarray(self.session.run(None, inputs)[0], dtype=np.float32)
            if logits.ndim == 1:
                logits = logits.reshape(1, -1)
            all_probs.append(sigmoid(logits))

        if not all_probs:
            return np.empty((0, len(self.labels)), dtype=np.float32)
        return np.vstack(all_probs)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    out = np.empty_like(x, dtype=np.float32)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def encode_batch_without_special_tokens(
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


def extract_assigned_literal(path: Path, variable_name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == variable_name:
                return ast.literal_eval(node.value)
    raise KeyError(f"Variable {variable_name!r} introuvable dans {path}")


def labels_from_model_config(config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = config.get("id2label", {})
    if not raw:
        raise ValueError(f"Champ id2label absent ou vide dans {config_path}")
    return [raw.get(str(index), f"LABEL_{index}") for index in range(len(raw))]


def label_order_error(reference: list[str], candidate: list[str], candidate_name: str) -> str:
    rows = []
    max_len = max(len(reference), len(candidate))
    for index in range(max_len):
        expected = reference[index] if index < len(reference) else "<absent>"
        actual = candidate[index] if index < len(candidate) else "<absent>"
        if expected != actual:
            rows.append(f"  index {index}: attendu {expected!r}, trouve {actual!r}")
    details = "\n".join(rows) if rows else "  longueurs differentes"
    return f"Ordre des labels incompatible pour {candidate_name}:\n{details}"


def assert_same_label_order(candidate: list[str], candidate_name: str) -> None:
    if candidate != ALL_LABELS:
        raise SystemExit(label_order_error(ALL_LABELS, candidate, candidate_name))


def load_tokenizer(tokenizer_path: Path) -> Any:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=512)
    return tokenizer


def load_predictor(model_dir: Path, tokenizer: Any, intra_threads: int) -> RawTextPredictor:
    import onnxruntime as ort

    onnx_path = model_dir / "model.onnx"
    config_path = model_dir / "config.json"
    labels = labels_from_model_config(config_path)
    assert_same_label_order(labels, str(config_path))

    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 1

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

    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=providers)
    input_names = {inp.name for inp in session.get_inputs()}

    return RawTextPredictor(
        session=session,
        tokenizer=tokenizer,
        labels=labels,
        input_names=input_names,
        pad_id=int(pad_id),
    )


def resolve_existing_path(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"{label} introuvable: {path}")
    return path


def round_float(value: Any, decimals: int = 4) -> Any:
    if isinstance(value, float) and math.isfinite(value):
        return round(value, decimals)
    return value


def compact_full_global_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("micro_f1", "macro_f1", "exact_match", "exact_match_count", "n_samples", "n_labels")
    return {key: round_float(metrics[key]) for key in keys if key in metrics}


def evaluate_model(
    *,
    model_key: str,
    model_dir: Path,
    tokenizer: Any,
    texts: list[str],
    gold: np.ndarray,
    source_xlsx: Path,
    out_dir: Path,
    batch_size: int,
    threshold: float,
    intra_threads: int,
    tokenizer_path: Path,
) -> dict[str, Any]:
    predictor = load_predictor(model_dir, tokenizer=tokenizer, intra_threads=intra_threads)

    print(f"\n[{model_key}] Inference sur {len(texts)} lignes TEXT brutes...")
    probs = predictor.predict_texts(texts, batch_size=batch_size)
    pred = (probs >= threshold).astype(np.int8)
    per_label, global_metrics = compute_metrics(gold, pred, ALL_LABELS)
    group_macro_f1 = compute_group_f1_from_per_label(per_label)

    summary = {
        "source_xlsx": source_xlsx.name,
        "n_samples": len(texts),
        "threshold": threshold,
        "template": None,
        "use_context": False,
        "input_policy": "one_TEXT_cell_equals_one_input",
        "add_special_tokens": False,
        "tokenizer_path": str(tokenizer_path),
        "model_dir": str(model_dir),
        "model_path": str(model_dir / "model.onnx"),
        "per_label": per_label,
        "global_metrics": compact_full_global_metrics(global_metrics),
        "group_macro_f1": group_macro_f1,
    }

    model_out_dir = out_dir / model_key
    write_json(model_out_dir / "emotyc_predictions_summary.json", summary)
    return summary


def delta_metrics(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    first_global = first["global_metrics"]
    second_global = second["global_metrics"]
    first_groups = first["group_macro_f1"]
    second_groups = second["group_macro_f1"]
    return {
        "global_metrics": {
            key: round(second_global[key] - first_global[key], 4)
            for key in ("micro_f1", "macro_f1", "exact_match")
            if key in first_global and key in second_global
        },
        "group_macro_f1": {
            key: round(second_groups[key] - first_groups[key], 4)
            for key in first_groups
            if key in second_groups
        },
    }


def print_comparison_table(results: dict[str, dict[str, Any]]) -> None:
    print("\nComparaison globale")
    print("modele\tmicro_f1\tmacro_f1\texact_match")
    for key, result in results.items():
        metrics = result["global_metrics"]
        print(
            f"{key}\t{metrics.get('micro_f1'):.4f}\t"
            f"{metrics.get('macro_f1'):.4f}\t{metrics.get('exact_match'):.4f}"
        )

    print("\nMacro-F1 par groupe")
    preferred_order = ("meta", "modes", "types", "emotions")
    present_groups = {group for result in results.values() for group in result["group_macro_f1"]}
    groups = [group for group in preferred_order if group in present_groups]
    groups.extend(sorted(present_groups - set(groups)))
    print("modele\t" + "\t".join(groups))
    for key, result in results.items():
        values = [f"{result['group_macro_f1'][group]:.4f}" for group in groups]
        print(key + "\t" + "\t".join(values))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare deux modeles ONNX EMOTYC sur TEXT brut, sans contexte ni template."
    )
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="Fichier gold .xlsx")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Dossier de sortie")
    parser.add_argument(
        "--first-model-dir",
        type=Path,
        default=DEFAULT_FIRST_MODEL_DIR,
        help="Dossier du premier modele ONNX",
    )
    parser.add_argument(
        "--second-model-dir",
        type=Path,
        default=DEFAULT_SECOND_MODEL_DIR,
        help="Dossier du second modele ONNX",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=DEFAULT_TOKENIZER_PATH,
        help="Tokenizer JSON CamemBERT a utiliser pour les deux modeles",
    )
    parser.add_argument(
        "--implementation",
        type=Path,
        default=DEFAULT_IMPLEMENTATION,
        help="Implementation officielle utilisee uniquement pour verifier l'ordre des labels",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Seuil de binarisation")
    parser.add_argument("--batch-size", type=int, default=128, help="Taille de batch")
    parser.add_argument("--intra-threads", type=int, default=2, help="Threads ONNX intra-op")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    xlsx_path = resolve_existing_path(args.xlsx, "Fichier xlsx")
    out_dir = args.out_dir.expanduser().resolve()
    first_model_dir = resolve_existing_path(args.first_model_dir, "Premier dossier modele")
    second_model_dir = resolve_existing_path(args.second_model_dir, "Second dossier modele")
    tokenizer_path = resolve_existing_path(args.tokenizer_path, "Tokenizer")
    implementation_path = resolve_existing_path(args.implementation, "Implementation officielle")

    official_labels = extract_assigned_literal(implementation_path, "labels")
    assert_same_label_order(official_labels, str(implementation_path))
    print("Ordre des labels verifie: implementation_officielle.py == common.py")

    _, texts, gold = load_gold_xlsx(str(xlsx_path))
    tokenizer = load_tokenizer(tokenizer_path)

    results = {
        "emotyc_bin": evaluate_model(
            model_key="emotyc_bin",
            model_dir=first_model_dir,
            tokenizer=tokenizer,
            texts=texts,
            gold=gold,
            source_xlsx=xlsx_path,
            out_dir=out_dir,
            batch_size=args.batch_size,
            threshold=args.threshold,
            intra_threads=args.intra_threads,
            tokenizer_path=tokenizer_path,
        ),
        "default_model_onnx": evaluate_model(
            model_key="default_model_onnx",
            model_dir=second_model_dir,
            tokenizer=tokenizer,
            texts=texts,
            gold=gold,
            source_xlsx=xlsx_path,
            out_dir=out_dir,
            batch_size=args.batch_size,
            threshold=args.threshold,
            intra_threads=args.intra_threads,
            tokenizer_path=tokenizer_path,
        ),
    }

    comparison = {
        "source_xlsx": str(xlsx_path),
        "n_samples": len(texts),
        "condition": {
            "template": None,
            "use_context": False,
            "input_policy": "one_TEXT_cell_equals_one_input",
            "threshold": args.threshold,
            "add_special_tokens": False,
            "tokenizer_path": str(tokenizer_path),
        },
        "models": {
            key: {
                "model_dir": result["model_dir"],
                "model_path": result["model_path"],
                "global_metrics": result["global_metrics"],
                "group_macro_f1": result["group_macro_f1"],
            }
            for key, result in results.items()
        },
        "delta_default_minus_emotyc_bin": delta_metrics(
            results["emotyc_bin"], results["default_model_onnx"]
        ),
    }
    write_json(out_dir / "comparison_summary.json", comparison)

    print_comparison_table(results)
    print(f"\nResumes ecrits dans: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
