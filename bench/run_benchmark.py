#!/usr/bin/env python3
"""
Benchmark script for Hinglish NLU.

Measures the real pipeline behind libvaani_runtime.so (normalizer +
WordPiece tokenizer + in-process ONNX Runtime) on the test sets:

  python3 bench/run_benchmark.py                # runtime passes only
  python3 bench/run_benchmark.py --llm          # + Qwen2.5-0.5B passes
  LLM_MODEL_PATH=/path/to/model.gguf python3 bench/run_benchmark.py --llm

Metrics (all measured, nothing hardcoded):
  - Intent Accuracy %      : intent == gold intent
  - Slot Exact-Match %     : same slot key set AND same values, after
                             stripping whitespace and case-folding values
  - Token Fertility        : mean number of whitespace tokens per emitted
                             slot value (lower = more compact values)
  - p50 / p95 / Avg (ms)   : wall time per call, after warmup calls
  - Peak RSS (MB)          : peak process RSS during that pass (includes
                             the harness process; for LLM passes that
                             includes the loaded GGUF model)

The LLM passes run a small GGUF instruct model as an alternative backend
for comparison. They need llama-cpp-python and a GGUF file (point
LLM_MODEL_PATH at it); the runtime passes need neither. psutil is used for
RSS reporting when available.

Results are written to README.md between the benchmark-results markers.
"""

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is optional
    psutil = None  # type: ignore

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_SET_PATH = os.path.join(PROJECT_ROOT, "data", "eval_set.jsonl")
HINGLISH_TOP_TEST_PATH = os.path.join(PROJECT_ROOT, "data", "hinglish_top_test.jsonl")
NORMALIZER_LIB = os.path.join(PROJECT_ROOT, "build", "libnormalizer.so")
RUNTIME_LIB = os.path.join(PROJECT_ROOT, "build", "libvaani_runtime.so")
NLU_MODEL = os.path.join(PROJECT_ROOT, "models", "vaani_nlu.onnx")
NLU_VOCAB = os.path.join(PROJECT_ROOT, "models", "vocab.txt")
NLU_INTENT_LABELS = os.path.join(PROJECT_ROOT, "models", "intent_labels.json")
NLU_SLOT_LABELS = os.path.join(PROJECT_ROOT, "models", "slot_labels.json")

INTENT_LABELS = ["set_reminder", "send_message", "play_media", "check_weather", "set_alarm"]
SLOT_KEYS = ["time", "recipient", "message", "title", "media_type", "location"]

LLM_PROMPT = (
    "Extract the intent and slots from this noisy Hinglish/English voice "
    "command.\n"
    "Reply with ONLY a JSON object of the form "
    '{{"intent": <intent>, "slots": {{<key>: <value>}}}}.\n'
    f"Intent must be one of: {', '.join(INTENT_LABELS)}.\n"
    f"Slot keys (include only when clearly present): {', '.join(SLOT_KEYS)}.\n"
    "Command: {text}"
)


# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────

def load_gold(path: str) -> List[Dict[str, Any]]:
    """Gold records: {'text', 'intent', 'slots'} for both dataset formats."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if "slots" in row and "noisy" in row:
                # eval_set.jsonl: {"clean", "slots": {"intent": ..., ...}, "noisy"}
                slots = {k: v for k, v in row["slots"].items() if k != "intent"}
                records.append({
                    "text": row["noisy"],
                    "intent": row["slots"]["intent"],
                    "slots": slots,
                })
            else:
                # hinglish_top_test.jsonl: {"text", "intent", "slots", ...}
                records.append({
                    "text": row["text"],
                    "intent": row["intent"],
                    "slots": row.get("slots", {}),
                })
    return records


# ──────────────────────────────────────────────
# Runtime pass (libvaani_runtime.so via ctypes)
# ──────────────────────────────────────────────

def load_runtime() -> ctypes.CDLL:
    lib = ctypes.CDLL(RUNTIME_LIB)
    lib.vaani_init.argtypes = [ctypes.c_char_p] * 4
    lib.vaani_init.restype = ctypes.c_bool
    lib.vaani_parse.argtypes = [ctypes.c_char_p]
    lib.vaani_parse.restype = ctypes.c_char_p
    lib.vaani_free_result.argtypes = [ctypes.c_char_p]
    lib.vaani_free_result.restype = None
    if not lib.vaani_init(NLU_MODEL.encode(), NLU_VOCAB.encode(),
                          NLU_INTENT_LABELS.encode(), NLU_SLOT_LABELS.encode()):
        sys.exit(f"vaani_init() failed; wrong model paths? ({NLU_MODEL})")
    return lib


def peak_rss_mb() -> float:
    if psutil is None:
        return float("nan")
    return psutil.Process().memory_info().rss / (1024 * 1024)


def measure_runtime(records: List[Dict[str, Any]], warmup: int = 5
                    ) -> Tuple[List[Dict[str, Any]], List[float], float]:
    """Run every record through libvaani_runtime.so.

    Returns (predictions, latencies_ms, peak_rss_mb).
    """
    lib = load_runtime()
    predictions: List[Dict[str, Any]] = []
    latencies: List[float] = []

    for record in records[:warmup]:
        lib.vaani_parse(record["text"].encode("utf-8"))

    for record in records:
        started = time.perf_counter()
        raw = lib.vaani_parse(record["text"].encode("utf-8"))
        latencies.append((time.perf_counter() - started) * 1000.0)
        predictions.append(json.loads(raw.decode("utf-8").strip()))
        lib.vaani_free_result(raw)
    return predictions, latencies, peak_rss_mb()


# ──────────────────────────────────────────────
# LLM passes (optional, needs a GGUF model)
# ──────────────────────────────────────────────

def load_llm(model_path: str):
    try:
        from llama_cpp import Llama
    except ImportError:
        sys.exit("--llm requires llama-cpp-python: pip install llama-cpp-python")
    if not os.path.exists(model_path):
        sys.exit(f"LLM model not found: {model_path}")
    return Llama(model_path=model_path, n_ctx=512, verbose=False)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """First balanced {...} block in the model response, parsed as JSON."""
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index in range(start, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:index + 1])
                except json.JSONDecodeError:
                    return None
    return None


def measure_llm(records: List[Dict[str, Any]], llm, normalize: bool
                ) -> Tuple[List[Dict[str, Any]], List[float], float]:
    """Run records through the GGUF model, optionally normalizing first."""
    predictions: List[Dict[str, Any]] = []
    latencies: List[float] = []
    normalizer = None
    if normalize:
        normalizer = ctypes.CDLL(NORMALIZER_LIB)
        normalizer.normalize_text.argtypes = [ctypes.c_char_p]
        normalizer.normalize_text.restype = ctypes.c_char_p

    for record in records:
        text = record["text"]
        if normalizer is not None:
            text = normalizer.normalize_text(text.encode("utf-8")).decode("utf-8")
        message = LLM_PROMPT.format(text=text)
        started = time.perf_counter()
        response = llm.create_chat_completion(
            messages=[{"role": "user", "content": message}],
            max_tokens=96,
            temperature=0.0,
        )
        latencies.append((time.perf_counter() - started) * 1000.0)
        content = response["choices"][0]["message"].get("content", "")
        parsed = extract_json_object(content) or {"intent": "error", "slots": {}}
        predictions.append(parsed)
    return predictions, latencies, peak_rss_mb()


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

def normalize_slots(slots: Dict[str, str]) -> Dict[str, str]:
    return {key: str(value).strip().lower() for key, value in slots.items()}


def score(predictions: List[Dict[str, Any]], records: List[Dict[str, Any]],
          latencies: List[float], rss_mb: float) -> Dict[str, float]:
    intent_hits = 0
    unknown_count = 0
    slot_exact_hits = 0
    value_token_counts: List[int] = []

    for parsed, gold in zip(predictions, records):
        intent = parsed.get("intent")
        if intent == "unknown":
            # Out-of-domain gate: the runtime declined instead of guessing.
            unknown_count += 1
        elif intent == gold["intent"]:
            intent_hits += 1
        if normalize_slots(parsed.get("slots", {})) == normalize_slots(gold["slots"]):
            slot_exact_hits += 1
        for value in parsed.get("slots", {}).values():
            value_token_counts.append(len(str(value).split()))

    n = len(predictions)
    return {
        "intent_accuracy_pct": 100.0 * intent_hits / n,
        "unknown_pct": 100.0 * unknown_count / n,
        "slot_exact_match_pct": 100.0 * slot_exact_hits / n,
        "token_fertility": (statistics.mean(value_token_counts)
                            if value_token_counts else 0.0),
        "p50_ms": statistics.median(latencies),
        "p95_ms": (sorted(latencies)[int(0.95 * (len(latencies) - 1))]
                   if latencies else 0.0),
        "avg_ms": statistics.mean(latencies),
        "peak_rss_mb": rss_mb,
    }


def summarize(label: str, metrics: Dict[str, float]) -> str:
    return (f"  {label:22s}: IA={metrics['intent_accuracy_pct']:5.1f}%  "
            f"Unknown={metrics['unknown_pct']:5.1f}%  "
            f"SEM={metrics['slot_exact_match_pct']:5.1f}%  "
            f"fertility={metrics['token_fertility']:.2f}  "
            f"p50={metrics['p50_ms']:7.1f}ms  "
            f"p95={metrics['p95_ms']:7.1f}ms  "
            f"RSS={metrics['peak_rss_mb']:.0f}MB")


# ──────────────────────────────────────────────
# README update
# ──────────────────────────────────────────────

def write_readme(rows: List[Tuple[str, str, Dict[str, float]]]) -> None:
    readme_path = os.path.join(PROJECT_ROOT, "README.md")
    if not os.path.exists(readme_path):
        print("[bench] README.md not found; skipping README update")
        return
    with open(readme_path, encoding="utf-8") as handle:
        existing = handle.read()

    marker = "<!-- benchmark-results-start -->"
    marker_end = "<!-- benchmark-results-end -->"
    start_index = existing.find(marker)
    end_index = existing.find(marker_end)
    if start_index == -1 or end_index == -1:
        print("[bench] benchmark markers not found in README.md; skipping update")
        return

    block = [f"\n{marker}", f"Measured by `bench/run_benchmark.py` on "
             f"{time.strftime('%Y-%m-%d')} (x86_64). Slot EM compares the "
             "slot key set and values after whitespace strip + case fold. "
             "Unknown % = utterances the out-of-domain gate declined to "
             "answer (counted as an intent miss).",
             "",
             "| Dataset | Pass | Samples | Intent Acc. % | Unknown % | Slot EM % | "
             "Token Fertility | p50 (ms) | p95 (ms) | Avg (ms) | Peak RSS (MB) |",
             "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for dataset, label, metrics in rows:
        block.append(
            f"| {dataset} | {label} | {metrics['samples']} | "
            f"{metrics['intent_accuracy_pct']:.1f} | {metrics['unknown_pct']:.1f} | "
            f"{metrics['slot_exact_match_pct']:.1f} | "
            f"{metrics['token_fertility']:.2f} | {metrics['p50_ms']:.1f} | "
            f"{metrics['p95_ms']:.1f} | {metrics['avg_ms']:.1f} | {metrics['peak_rss_mb']:.0f} |"
        )
    block.append(f"{marker_end}\n")
    new_block = "\n".join(block)

    with open(readme_path, "w", encoding="utf-8") as handle:
        handle.write(existing[:start_index] + new_block + existing[end_index + len(marker_end):])
    print(f"[bench] Updated {readme_path} with measured results.")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true",
                        help="also run the Qwen2.5-0.5B GGUF passes (needs "
                             "llama-cpp-python and LLM_MODEL_PATH)")
    parser.add_argument("--llm-datasets", default="",
                        help="comma-separated substrings of dataset names to "
                             "run LLM passes on (default: all datasets)")
    parser.add_argument("--limit", type=int, default=0,
                        help="cap samples per dataset (0 = all; useful with --llm)")
    parser.add_argument("--warmup", type=int, default=5,
                        help="untimed warmup calls before the runtime pass")
    parser.add_argument("--no-readme", action="store_true",
                        help="do not rewrite the README benchmark section")
    args = parser.parse_args()

    datasets = []
    for label, path in (("eval_set (ASR-noised)", EVAL_SET_PATH),
                        ("hinglish_top_test (human)", HINGLISH_TOP_TEST_PATH)):
        if os.path.exists(path):
            records = load_gold(path)
            if args.limit:
                records = records[:args.limit]
            datasets.append((label, records))
        else:
            print(f"[bench] missing {path}")

    if not datasets:
        sys.exit("no datasets found")

    print("=" * 78)
    print("Hinglish NLU Benchmark (measured in-process, no hardcoded numbers)")
    print("=" * 78)
    if not os.path.exists(RUNTIME_LIB):
        sys.exit(f"runtime library not found: {RUNTIME_LIB} (build first)")

    rows: List[Tuple[str, str, Dict[str, float]]] = []
    runtime_metrics: Dict[str, Dict[str, float]] = {}
    llm_metrics: Dict[str, Dict[Tuple[bool, str], Dict[str, float]]] = {}

    # Phase 1: runtime passes, before any LLU model loads, so the reported
    # RSS reflects the runtime pipeline only (measured in-process).
    for label, records in datasets:
        print(f"\n=== {label}: {len(records)} samples ===")
        predictions, latencies, rss_mb = measure_runtime(records, warmup=args.warmup)
        metrics = score(predictions, records, latencies, rss_mb)
        metrics["samples"] = len(records)
        print(summarize("full_cpp_pipeline", metrics))
        runtime_metrics[label] = metrics

    # Phase 2: LLM passes (optional), one model load for all datasets.
    if args.llm:
        wanted = [name for name in args.llm_datasets.split(",") if name.strip()] or None
        llm = load_llm(os.environ.get(
            "LLM_MODEL_PATH",
            os.path.join(PROJECT_ROOT, "models", "qwen2.5-0.5b-instruct-q4_k_m.gguf")))
        for pass_label, normalize in (("raw text", False),
                                      ("normalized text", True)):
            for label, records in datasets:
                if wanted and not any(token.strip() in label for token in wanted):
                    continue
                print(f"\n  {label}: running LLM pass ({pass_label})...")
                llm_predictions, llm_latencies, llm_rss = measure_llm(
                    records, llm, normalize=normalize)
                metrics = score(llm_predictions, records, llm_latencies, llm_rss)
                metrics["samples"] = len(records)
                print(summarize(pass_label, metrics))
                llm_metrics.setdefault(label, {})[(normalize, pass_label)] = metrics

    # README rows: dataset-major order (runtime row then LLM rows per dataset).
    for label, _ in datasets:
        rows.append((label.split(" (")[0], "full_cpp_pipeline", runtime_metrics[label]))
        for _normalize, pass_label in sorted(llm_metrics.get(label, {})):
            rows.append((label.split(" (")[0], pass_label,
                         llm_metrics[label][(_normalize, pass_label)]))

    if not args.no_readme:
        write_readme(rows)


if __name__ == "__main__":
    main()