#ifndef VAANI_NLU_H
#define VAANI_NLU_H

/**
 * vaani_nlu.h - C++20 Hinglish NLU runtime
 *
 * Provides vaani_parse() C ABI function that performs:
 *   1. Normalization via libnormalizer (Devanagari→ITRANS + whitespace)
 *   2. Fast WordPiece tokenization (greedy longest-match, spans per word)
 *   3. ONNX Runtime C++ inference in-process (libonnxruntime.so, linked at
 *      build time via cmake/OnnxRuntime.cmake)
 *   4. BIO slot tags → JSON assembly
 *
 * Target latency: < 15 ms end-to-end on CPU.
 */

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <string>

/**
 * @brief Initialize the Vaani NLU runtime.
 *
 * Loads vocabulary, intent labels, and slot labels from the specified
 * or default paths, and creates the ONNX Runtime session. Must be called
 * before vaani_parse(), or vaani_parse() will perform lazy initialization
 * on first call.
 *
 * @param model_path Path to ONNX model file (default: models/vaani_nlu.onnx)
 * @param vocab_path Path to WordPiece vocabulary file (default: models/vocab.txt)
 * @param intent_labels_path Path to intent labels JSON (default: models/intent_labels.json)
 * @param slot_labels_path Path to slot labels JSON (default: models/slot_labels.json)
 * @return true if initialization succeeded, false otherwise. On failure the
 *         runtime is marked failed and vaani_parse() returns
 *         {"intent":"error","slots":{}} until the next successful init.
 */
extern "C" bool vaani_init(const char* model_path, const char* vocab_path,
                           const char* intent_labels_path, const char* slot_labels_path);

/**
 * @brief Initialize by copying model assets into app-private storage.
 *
 * Android-only. asset_manager must be an AAssetManager pointer obtained
 * through AAssetManager_fromJava(), and storage_directory must be a writable
 * app-private directory such as Context.getFilesDir().getAbsolutePath().
 * asset_directory may be empty to read the four files from assets root.
 *
 * Expected assets:
 *   vaani_nlu.onnx, vocab.txt, intent_labels.json, slot_labels.json
 *
 * @return true if all assets were copied and the runtime initialized.
 */
extern "C" bool vaani_init_from_assets(void* asset_manager,
                                       const char* asset_directory,
                                       const char* storage_directory);

/**
 * @brief Convenience wrapper: initialize with the default model paths
 *        (models/vaani_nlu.onnx, models/vocab.txt, models/intent_labels.json,
 *        models/slot_labels.json), resolved relative to the working directory.
 *
 * @return true if initialization succeeded, false otherwise (same failure
 *         contract as vaani_init()).
 */
extern "C" bool vaani_init_default();

/**
 * @brief Parse a Hinglish voice command and return JSON with intent + slots.
 *
 * Execution pipeline (all in-process):
 *   1. Normalize via C++17 normalizer (normalizer.cpp)
 *   2. Tokenize with pre-baked WordPiece vocabulary, keeping word spans
 *   3. Run one ONNX Runtime session Run()
 *   4. Map logits → intent + BIO tags → slot values → JSON
 *
 * @param raw_text Input Hinglish text (UTF-8, may contain Devanagari or Romanized Hindi)
 * @return const char* JSON string in a thread-local buffer. Copy it if you need
 *         to retain it. On any failure (null input, failed initialization,
 *         missing labels, session error) returns the parseable payload
 *         {"intent":"error","slots":{}}. An utterance outside the trained
 *         command families (set_reminder, send_message, play_media,
 *         check_weather, set_alarm) returns {"intent":"unknown","slots":{}}
 *         instead of a forced, wrong answer — see the out-of-domain gates in
 *         src/runtime.cpp.
 *
 * @note The returned pointer is valid until the next call to vaani_parse() on
 *       the same thread. vaani_free_result() is a no-op kept for ABI
 *       stability.
 *
 * @thread_safety vaani_init() must be called on each thread that will call
 *       vaani_parse(); lexer/label state is thread_local. The ONNX Runtime
 *       session is process-wide and safe for concurrent Run() calls.
 *
 * @latency Measured per call: normalizer + tokenizer + one session Run() on
 *         a single intra-op thread. Typical p50 is single-digit to low
 *         tens of ms on a modern CPU core. vaani_get_estimated_latency_ms()
 *         returns the rolling average actually measured by this library.
 */
extern "C" const char* vaani_parse(const char* raw_text);

/**
 * @brief Free the JSON result returned by vaani_parse().
 *
 * Kept for ABI compliance; the result lives in a thread-local buffer and is
 * overwritten on the next call.
 *
 * @param json_str Pointer returned by vaani_parse(). May be nullptr.
 */
extern "C" void vaani_free_result(const char* json_str);

/**
 * @brief Estimated latency of a single vaani_parse() call in milliseconds.
 *
 * @return float Rolling average (exponential moving average) of the real
 *         elapsed time of parse() calls on the calling thread. Returns 0.0f
 *         before the first call completes.
 *
 * @note This is a live measurement, not a hardcoded benchmark value. Latency
 *       varies with input length, sequence length, and system load.
 */
extern "C" float vaani_get_estimated_latency_ms();

#endif // VAANI_NLU_H