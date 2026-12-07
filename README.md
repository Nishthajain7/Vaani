# Vaani NLU

<div align="center">

  <a href="https://github.com/Nishthajain7/Vaani/actions">
    <img src="https://img.shields.io/github/actions/workflow/status/Nishthajain7/Vaani/ci.yml?branch=main&style=flat-square" alt="Build" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/Nishthajain7/Vaani?style=flat-square" alt="License" />
  </a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus" alt="C++20" />
  <img src="https://img.shields.io/badge/Runtime-ONNX%20Runtime-005CED?style=flat-square" alt="ONNX Runtime" />
 

  <br />

  <img src="https://img.shields.io/badge/Hinglish--TOP-83.1%25-success?style=flat-square" alt="Hinglish-TOP Accuracy" />
  <img src="https://img.shields.io/badge/p50%20Latency-0.6%20ms-brightgreen?style=flat-square" alt="Linux benchmark p50 latency" />
  <img src="https://img.shields.io/badge/Peak%20RSS-54%20MB-blue?style=flat-square" alt="Linux benchmark peak RSS" />

</div>

Hinglish voice-command understanding: a compact C++20 runtime that maps noisy,
code-switched Hindi/English utterances to an intent and typed slot values,
plus a voice-first browser demo, Android JNI bindings, a reproducible training
pipeline, and a three-way benchmark harness.

## Architecture

```mermaid
graph TD
    App[Android app / CLI / C caller]
    Kotlin[VaaniNLU.kt]
    JNI[jni_bridge.cpp]
    Normalizer[libnormalizer.so<br/>Devanagari to ITRANS + whitespace]
    Tokenizer[WordPiece tokenizer<br/>models/vocab.txt]
    Backend[libonnxruntime.so<br/>ONNX Runtime C++ CPU]
    Model[models/vaani_nlu.onnx<br/>5 intents + 13 BIO tags]
    JSON[JSON assembler<br/>intent argmax + BIO spans]
    App --> Kotlin --> JNI --> Normalizer
    Normalizer --> Tokenizer --> Backend --> Model
    Backend --> JSON
    JSON --> JNI
    JSON --> App
```

Pipeline inside `vaani_parse()` (all in-process, one shared library):

1. `normalize_text()` from `libnormalizer.so`: Devanagari → ITRANS and
   whitespace canonicalization. English words are preserved verbatim.
2. WordPiece tokenization: split on non-word characters, lowercase each word,
   greedily match the vocabulary, then wrap with `[CLS]`/`[SEP]`. Word spans
   are kept so slot tags can be mapped back to original words.
3. Run `models/vaani_nlu.onnx` — a 353K-parameter transformer with two heads,
   `intent_logits [1,5]` and `slot_logits [1,64,13]` — through ONNX Runtime
   C++ (`libonnxruntime.so`, linked at build time by `cmake/OnnxRuntime.cmake`).
4. Argmax intent logits; argmax per-token BIO logits and merge consecutive
   tags into slot values using the original words.

The runtime never spawns a subprocess and never invents an answer: on any
failure (null input, failed initialization, missing label, session error) it
returns the parseable payload `{"intent":"error","slots":{}}`.
`vaani_get_estimated_latency_ms()` reports the rolling average of real parse
times measured by the library.

## Requirements

- Linux x86_64 (Android needs the NDK), CMake ≥ 3.18, C++20 compiler.
- The build fetches the ONNX Runtime C/C++ headers and native library
  (~180 MB NuGet package `microsoft.ml.onnxruntime`, native library extracted
  into `build/`). Requires network access at configure time, or an existing
  install: `-DVAANI_ONNXRUNTIME_ROOT=<dir containing include/ and lib/>`.
- Python ≥ 3.9 with `numpy` and `onnxruntime` for the reference inference
  script, training, and the e2e parity test.
- For training: PyTorch and `onnx`.
- Optional, for the benchmark's LLM comparison: `llama-cpp-python`,
  `psutil`, and a GGUF model.

```bash
python3 -m pip install numpy onnxruntime
python3 -m pip install torch onnx                 # training only
python3 -m pip install llama-cpp-python psutil    # benchmark --llm only
```

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # fetches ONNX Runtime C++
cmake --build build -j
```

Artifacts:

- `build/libnormalizer.so`
- `build/libvaani_runtime.so` (links `build/_deps/onnxruntime-*/lib/`)
- `build/vaani_cli`

To build without network access, download ONNX Runtime manually and point
CMake at it:

```bash
cmake -S . -B build -DVAANI_ONNXRUNTIME_ROOT=/path/to/onnxruntime-install
```

where `/path/to/onnxruntime-install` contains `include/onnxruntime_cxx_api.h`
and `lib/libonnxruntime.so`.

Install to a custom prefix (the default `/usr/local` usually needs root):

```bash
cmake --install build --prefix "$HOME/.local"
```

## Test

```bash
cd build && ctest --output-on-failure
```

or directly:

```bash
python3 tests/test_e2e.py
```

## CLI

```bash
LD_LIBRARY_PATH=build ./build/vaani_cli "set a reminder at 8 AM"
```

```text
=== Vaani NLU CLI ===
Input: "set a reminder at 8 AM"

Result: {"intent":"set_reminder","slots":{"time":"8 AM"}}

Latency (avg of recent parses): 0.9 ms
```

## Voice demo (browser)

The repo ships a zero-install, **voice-first** browser demo at `docs/`
(`docs/index.html`). It runs the real `models/vaani_nlu.onnx` in-page via
ONNX Runtime Web (WASM), accepts speech through the Web Speech API, and
shows every pipeline stage — normalizer → tokens → logits → intent/slots:

```bash
python3 -m http.server 8000          # from the repo root
# open http://localhost:8000/docs/  (Chrome or Edge for the mic)
```

Press the mic and say things like *"kal subah 8 baje alarm laga do"*,
*"set a reminder at 8 AM"*, or *"मम्मी को call करो"* — or just type. Use
the `hi-IN` / `en-IN` selector to match how you speak. Demo-day notes:

- Speech recognition needs Chrome or Edge and a localhost/https origin
  (the CLI stays text-only; the browser page is the voice surface).
- ONNX Runtime Web is vendored in `docs/vendor/` with a CDN fallback, so
  the demo runs fully offline once the page is served — no wifi needed at
  the venue. If even that fails, it degrades to a built-in rule-based
  simulator and says so in the UI.

## C ABI

```c
#include "vaani_nlu.h"

bool vaani_init(const char* model_path, const char* vocab_path,
                const char* intent_labels_path, const char* slot_labels_path);
bool vaani_init_default(void);

const char* vaani_parse(const char* raw_text);

void vaani_free_result(const char* json_str);

float vaani_get_estimated_latency_ms(void);
```

- `vaani_init()` loads the vocabulary and label maps, creates the ONNX Runtime
  session, and validates that the model path exists. `vaani_parse()` lazily
  initializes with default paths if `vaani_init()` was not called.
- `vaani_parse()` returns a pointer to a thread-local buffer. It is valid until
  the next call on the same thread; copy it if you need to retain it.
- Failure contract: null input, a failed initialization, or a session/label
  error return the parseable JSON `{"intent":"error","slots":{}}` — never
  nullptr, and never a plausible-looking fabricated answer. Utterances
  outside the five command families return
  `{"intent":"unknown","slots":{}}` (see "Status and limitations").

## Training

```bash
# Build the normalizer first so training uses the exact same text normalization path as inference:
cmake --build build -j

python3 scripts/train_vaani_nlu.py --samples 6000 --epochs 15
```

Training takes about a minute on CPU, generating `data/train_nlu.jsonl`,
`models/vocab.txt`, both label files, and the ONNX model.





<!-- benchmark-results-start -->
Measured by `bench/run_benchmark.py` on 2026-11-28 (x86_64). Slot EM compares the slot key set and values after whitespace strip + case fold. Unknown % = utterances the out-of-domain gate declined to answer (counted as an intent miss).

| Dataset | Pass | Samples | Intent Acc. % | Unknown % | Slot EM % | Token Fertility | p50 (ms) | p95 (ms) | Avg (ms) | Peak RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| eval_set | full_cpp_pipeline | 100 | 82.0 | 14.0 | 52.0 | 1.53 | 0.8 | 0.9 | 0.8 | 53 |
| hinglish_top_test | full_cpp_pipeline | 2838 | 83.1 | 11.6 | 14.6 | 1.00 | 0.6 | 0.8 | 0.6 | 54 |
<!-- benchmark-results-end -->



Run it with:

```bash
python3 bench/run_benchmark.py                        # runtime pipeline
python3 bench/run_benchmark.py --llm                  # + Qwen2.5-0.5B GGUF passes
LLM_MODEL_PATH=/path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  python3 bench/run_benchmark.py --llm
```

Every number is measured: latency around real `vaani_parse()` calls (after
warmup), accuracy against the gold labels in each dataset, and peak RSS of
the harness process. The LLM passes need `llama-cpp-python` and a GGUF file.

## Status and limitations

- The model is a small reference model: 5 intents and 6 slot types, ~353K
  parameters trained on ~6K synthetic + Hinglish-TOP samples. Intent
  accuracy is good (see the measured table); slot *values* on the human test
  set are still weak (slot exact-match is in the low teens), so slot output
  should be treated as a hint, not ground truth.
- **Closed vocabulary**: the 5 intents above are the whole vocabulary.
  `vaani_parse()` never force-fits an unrecognized utterance: three
  out-of-domain gates (a command-keyword lexicon covering Hinglish and
  English, prefix/one-edit tolerant to ASR noise; a top1−top2 logit margin
  below 1.5; a softmax peak below 0.5) return
  `{"intent":"unknown","slots":{}}` instead. Measured cost: 14% of
  ASR-noised and 12% of human test samples are declined (many of those are
  otherwise 50% likely to be wrong anyway); 76% of a 17-phrase
  out-of-domain probe set is declined. The same gates run in the browser
  demo (`docs/app.js`) — the two implementations are checked for
  parity by the e2e suite.
- Android: `sdk/android/` contains the JNI bridge and Kotlin wrapper. The
  wrapper copies model assets into app-private storage before initializing;
  the NDK build still needs an arm64 ONNX Runtime
  (`-DVAANI_ONNXRUNTIME_ROOT=...`).
- The e2e suite gates contract, accuracy floors, and 100 ms latency, and
  asserts parity against the Python reference implementation
  (`scripts/onnx_inference.py`) on `data/eval_set.jsonl`.

## Android

```kotlin
// Package the four files under app/src/main/assets/vaani/
VaaniNLU.initialize(context, "vaani")
val result = VaaniNLU.parse("set a reminder at 8 PM")
val intent = result.getString("intent")
val slots = result.getJSONObject("slots")
```

Build `libvaani_runtime.so` and `libnormalizer.so` with the NDK, then package
them in the app's `jniLibs/arm64-v8a/`. See "Status and limitations" above
for what is still missing on Android.

## License

MIT. See [LICENSE](LICENSE).
