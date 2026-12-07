/**
 * src/runtime.cpp - C++20 Hinglish NLU runtime
 *
 * Pipeline: normalizer.cpp → WordPiece tokenizer → ONNX Runtime C++ → JSON output
 *
 * Exposes C ABI: vaani_init(), vaani_parse(), vaani_free_result(), vaani_get_estimated_latency_ms()
 *
 * Inference runs in-process against libonnxruntime.so (fetched at build time by
 * cmake/OnnxRuntime.cmake). There is no Python subprocess: a parse call costs
 * normalize + tokenize + one session Run().
 *
 * The tokenizer and BIO→slot merge mirror scripts/vaani_tokenizer.py exactly
 * (same greedy WordPiece matching, same span→word tag mapping, same BIO
 * merging), so the C++ runtime and the Python reference implementation
 * (scripts/onnx_inference.py) produce identical JSON. tests/test_e2e.py
 * enforces that parity.
 *
 * Build:
 *   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
 *   cmake --build build -j
 */

#include "vaani_nlu.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <unordered_set>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include <filesystem>

#if defined(__ANDROID__)
#include <android/asset_manager.h>
#endif

// Forward declaration for the C++17 normalizer
extern "C" const char* normalize_text(const char* input);

namespace {

using Clock = std::chrono::steady_clock;

// ──────────────────────────────────────────────
// WordPiece Tokenizer (mirror of scripts/vaani_tokenizer.py)
// ──────────────────────────────────────────────

// Load the vocabulary: one token per line, line number = token id.
// (models/vocab.txt has no blank lines; ids therefore match the Python
// loader, which enumerates every line.)
std::unordered_map<std::string, int> load_vocab(const char* vocab_path) {
    std::unordered_map<std::string, int> vocab;
    std::ifstream file(vocab_path ? vocab_path : "models/vocab.txt");
    if (!file.is_open()) {
        vocab["[PAD]"] = 0;
        vocab["[UNK]"] = 1;
        vocab["[CLS]"] = 2;
        vocab["[SEP]"] = 3;
        return vocab;
    }

    std::string line;
    int id = 0;
    while (std::getline(file, line)) {
        if (!line.empty()) {
            vocab[line] = id++;
        }
    }
    return vocab;
}

int vocab_id(const std::unordered_map<std::string, int>& vocab,
             const char* token, int fallback) {
    auto it = vocab.find(token);
    return it != vocab.end() ? it->second : fallback;
}

// Match scripts/vaani_tokenizer.py: words are runs of [A-Za-z0-9:.], with
// leading/trailing ':' and '.' trimmed. Case is preserved (slot values are
// reconstructed from these words).
std::vector<std::string> split_words(std::string_view text) {
    std::vector<std::string> words;
    std::string current;

    auto flush = [&]() {
        std::size_t begin = 0;
        std::size_t end = current.size();
        while (begin < end && (current[begin] == ':' || current[begin] == '.')) ++begin;
        while (end > begin && (current[end - 1] == ':' || current[end - 1] == '.')) --end;
        if (end > begin) words.push_back(current.substr(begin, end - begin));
        current.clear();
    };

    for (char c : text) {
        const unsigned char uc = static_cast<unsigned char>(c);
        if (std::isalnum(uc) || c == ':' || c == '.') {
            current += c;
        } else {
            flush();
        }
    }
    flush();
    return words;
}

std::string lower_ascii(std::string value) {
    for (char& c : value) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return value;
}

// Greedy longest-match WordPiece encoding for one word.
std::vector<int> encode_word(
    const std::string& word,
    const std::unordered_map<std::string, int>& vocab) {
    const std::string lowered = lower_ascii(word);
    auto direct = vocab.find(lowered);
    if (direct != vocab.end()) return {direct->second};

    const int unk = vocab_id(vocab, "[UNK]", 1);
    std::vector<int> ids;
    std::size_t start = 0;
    while (start < lowered.size()) {
        bool found = false;
        for (std::size_t end = lowered.size(); end > start; --end) {
            std::string piece = lowered.substr(start, end - start);
            if (start > 0) piece = "##" + piece;
            auto it = vocab.find(piece);
            if (it != vocab.end()) {
                ids.push_back(it->second);
                start = end;
                found = true;
                break;
            }
        }
        if (!found) return {unk};
    }
    return ids;
}

// Tokenized text plus the alignment data needed to map token tags back to
// words: token id 0 is [CLS], spans[i] is the half-open token range of
// words[i], and the final token is [SEP]. Mirrors encode() in
// scripts/vaani_tokenizer.py.
struct EncodedText {
    std::vector<int> ids;
    std::vector<std::string> words;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
};

EncodedText encode_text(std::string_view text, std::size_t max_len,
                        const std::unordered_map<std::string, int>& vocab,
                        int cls_id, int sep_id) {
    EncodedText out;
    out.ids.push_back(cls_id);
    for (const std::string& word : split_words(text)) {
        const std::size_t start = out.ids.size();
        const std::vector<int> pieces = encode_word(word, vocab);
        out.ids.insert(out.ids.end(), pieces.begin(), pieces.end());
        out.spans.emplace_back(start, out.ids.size());
        out.words.push_back(word);
        if (out.ids.size() + 1 >= max_len) break;  // ids >= max_len - 1
    }
    out.ids.push_back(sep_id);
    return out;
}

// Parse the flat {"0": "label"} JSON files without a JSON dependency.
// A hand-rolled scanner (not a line splitter): the files are pretty-printed
// one key per line, and splitting on ':' loses the trailing comma.
void load_label_json(const char* path,
                     std::unordered_map<int, std::string>& out) {
    if (!path || !*path) return;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return;
    const std::string content((std::istreambuf_iterator<char>(ifs)),
                              std::istreambuf_iterator<char>());

    std::size_t pos = content.find('{');
    if (pos == std::string::npos) return;
    ++pos;
    const std::size_t end = content.rfind('}');
    if (end == std::string::npos || end < pos) return;

    auto skip_ws = [&]() {
        while (pos < end && std::isspace(static_cast<unsigned char>(content[pos]))) ++pos;
    };

    auto read_string = [&]() -> std::string {
        ++pos;  // opening quote
        std::string value;
        while (pos < end && content[pos] != '"') {
            char c = content[pos];
            if (c == '\\' && pos + 1 < end) {
                switch (content[pos + 1]) {
                    case 'n': value += '\n'; break;
                    case 't': value += '\t'; break;
                    case 'r': value += '\r'; break;
                    case 'b': value += '\b'; break;
                    case 'f': value += '\f'; break;
                    case '"': value += '"'; break;
                    case '\\': value += '\\'; break;
                    case '/': value += '/'; break;
                    default: value += content[pos + 1]; break;
                }
                pos += 2;
            } else {
                value += c;
                ++pos;
            }
        }
        if (pos < end) ++pos;  // closing quote
        return value;
    };

    while (pos < end) {
        skip_ws();
        if (pos >= end) break;
        if (content[pos] == ',') {
            ++pos;
            continue;
        }
        if (content[pos] != '"') {
            ++pos;  // ignore anything unexpected, keep scanning
            continue;
        }
        const std::string key = read_string();
        skip_ws();
        if (pos < end && content[pos] == ':') ++pos;
        skip_ws();
        if (pos >= end || content[pos] != '"') break;
        const std::string value = read_string();
        try {
            out[std::stoi(key)] = value;
        } catch (...) {
            // Skip non-integer keys.
        }
    }
}

// ──────────────────────────────────────────────
// ONNX Runtime backend (process-wide singleton)
// ──────────────────────────────────────────────

struct OnnxBackend {
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "vaani"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    std::string model_path;      // path the current session was created from
    std::string input_name;
    std::string intent_output_name;
    std::string slot_output_name;
    std::int64_t sequence_length = 64;
    std::int64_t num_intents = 0;
    std::int64_t num_slot_labels = 0;
    bool ready = false;

    // Members initialize env-before-session and destroy in reverse order,
    // so the session is always torn down before the Ort::Env it belongs to.
};

OnnxBackend& backend() {
    static OnnxBackend instance;
    return instance;
}

std::mutex& backend_mutex() {
    static std::mutex mutex;
    return mutex;
}

// Create (or recreate) the session so it matches model_path. A model change
// reloads; an unchanged path is a no-op.
bool ensure_backend(const std::string& model_path, std::string& error) {
    std::lock_guard<std::mutex> guard(backend_mutex());
    OnnxBackend& b = backend();
    if (b.ready && b.model_path == model_path) return true;

    try {
        b.options.SetIntraOpNumThreads(1);
        b.options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        b.session = std::make_unique<Ort::Session>(b.env, model_path.c_str(), b.options);

        Ort::AllocatorWithDefaultOptions allocator;
        b.input_name = b.session->GetInputNameAllocated(0, allocator).get();
        b.intent_output_name = b.session->GetOutputNameAllocated(0, allocator).get();
        b.slot_output_name = b.session->GetOutputNameAllocated(1, allocator).get();

        const auto input_shape =
            b.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size() >= 2 && input_shape[1] > 0) {
            b.sequence_length = input_shape[1];
        }
        b.num_intents =
            b.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape().back();
        const auto slot_shape =
            b.session->GetOutputTypeInfo(1).GetTensorTypeAndShapeInfo().GetShape();
        b.num_slot_labels = slot_shape.empty() ? 0 : slot_shape.back();

        b.model_path = model_path;
        b.ready = true;
    } catch (const Ort::Exception& exception) {
        b.session.reset();
        b.ready = false;
        error = exception.what();
        return false;
    } catch (const std::exception& exception) {
        b.session.reset();
        b.ready = false;
        error = exception.what();
        return false;
    }
    return true;
}

// ──────────────────────────────────────────────
// Runtime State
// ──────────────────────────────────────────────

struct RuntimeState {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> intent_labels;
    std::unordered_map<int, std::string> slot_labels;
    std::string model_path = "models/vaani_nlu.onnx";
    int vocab_pad_id = 0;
    int vocab_unk_id = 1;
    int vocab_cls_id = 2;
    int vocab_sep_id = 3;
    bool initialized = false;
    // Sticky failure: once an explicit vaani_init() or lazy init has failed,
    // vaani_parse() reports errors instead of inventing an answer.
    bool init_failed = false;
};

// Thread-local runtime state
thread_local RuntimeState g_state;

// Rolling average (EMA) of real parse latency, per thread. -1 = not measured.
thread_local double g_parse_latency_ms = -1.0;

// ──────────────────────────────────────────────
// JSON helpers
// ──────────────────────────────────────────────

void append_json_string(std::string& out, const std::string& value) {
    out += '"';
    for (const unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buffer[7];
                    std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    out += buffer;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

std::string make_error_json() {
    return "{\"intent\":\"error\",\"slots\":{}}";
}

std::string make_unknown_json() {
    return "{\"intent\":\"unknown\",\"slots\":{}}";
}

// ──────────────────────────────────────────────
// Out-of-domain detection
// ──────────────────────────────────────────────
//
// The model is a closed-set classifier over 5 command families, so an
// utterance outside them would otherwise be force-fit into a confident
// answer. Three calibrated gates reject that (see README "Status and
// limitations" for the measured margins behind these numbers):
//
//   1. Logit margin: top1 - top2. In-domain p5 ≈ 3.1, median ≈ 21; many
//      out-of-domain inputs sit below 3.
//   2. Softmax peak: a soft floor; this tiny transformer is not calibrated
//      (softmax ≈ 1 for nearly everything), so it only catches the weakest
//      matches.
//   3. Trigger lexicon: the text must mention at least one known command
//      keyword (Hinglish + English), or the model is not even consulted.
//
// Gates 1 and 2 run on the intent logits; gate 3 runs on the normalized
// text. Keep these lists in sync with docs/app.js, which applies the same
// gates in the browser demo.
constexpr float kMinLogitMargin = 1.5f;
constexpr float kMinIntentProbability = 0.5f;

const std::unordered_set<std::string>& command_triggers() {
    static const std::unordered_set<std::string> triggers = {
        // set_reminder
        "remind", "reminder", "remember", "recall", "yaad",
        // send_message
        "message", "messages", "msg", "sandesh", "sms", "text", "whatsapp",
        "bhejo", "call", "dial", "phone", "bolo", "bol", "inform",
        // play_media
        "play", "gaana", "gaane", "gana", "song", "songs", "music", "bajao",
        "baja", "chalao", "chala", "listen", "sun", "suna",
        // check_weather
        "weather", "mausam", "mosam", "forecast", "barish", "rain",
        "raining", "rainy", "dhoop", "dhup", "badal", "monsoon", "snow",
        "snowing", "hurricane", "umbrella", "degrees", "degree",
        "celsius", "fahrenheit", "uv",
        "temperature", "garmi", "thand", "thandi", "hawa",
        // set_alarm
        "alarm", "jaga", "jagao", "wake", "uth", "utha", "uthna",
    };
    return triggers;
}

// True when a and b differ by at most one insert/delete/substitution.
bool one_edit_apart(const std::string& a, const std::string& b) {
    if (a.size() > b.size()) return one_edit_apart(b, a);
    if (b.size() - a.size() > 1) return false;
    bool used_edit = false;
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) {
            ++i;
            ++j;
            continue;
        }
        if (used_edit) return false;
        used_edit = true;
        if (a.size() == b.size()) {
            ++i;  // substitution
        }
        ++j;  // deletion from b / insertion into a
    }
    return true;
}

bool text_mentions_command(std::string_view normalized) {
    for (const std::string& word : split_words(normalized)) {
        const std::string lowered = lower_ascii(word);
        if (command_triggers().count(lowered) > 0) return true;
        // ASR noise corrupts the very words this list is made of
        // ("messagee", "messaga", "wakee", "Waka me at 7 PM"): accept a
        // prefix match or a one-character difference, mirroring what the
        // model's training data does to these same words.
        if (lowered.size() >= 4) {
            for (const std::string& trigger : command_triggers()) {
                if (trigger.size() < 4) continue;
                if (lowered.compare(0, trigger.size(), trigger) == 0) return true;
                if (one_edit_apart(lowered, trigger)) return true;
            }
        }
    }
    return false;
}

// Decide whether the intent logits describe a recognized command.
bool is_out_of_domain(const std::vector<float>& logits, std::string_view normalized) {
    // No known command keyword: outside the trained command families.
    // (Margin cannot stand in for this check - the model is confidently
    // wrong on out-of-domain input just as often as it is confidently
    // right on keyword-less in-domain phrasing.)
    if (!text_mentions_command(normalized)) return true;

    if (logits.size() < 2) return true;
    // Top-2 logits. Initialize below any real logit: seeding with logits[0]
    // would make the margin 0 whenever the argmax IS logits[0].
    float top1 = std::numeric_limits<float>::lowest();
    float top2 = std::numeric_limits<float>::lowest();
    for (const float value : logits) {
        if (value > top1) {
            top2 = top1;
            top1 = value;
        } else if (value > top2) {
            top2 = value;
        }
    }
    if (top1 - top2 < kMinLogitMargin) return true;

    double sum = 0.0;
    for (const float value : logits) sum += std::exp(static_cast<double>(value - top1));
    return static_cast<float>(1.0 / sum) < kMinIntentProbability;
}

// Merge BIO tags into ordered {slot_key: value} pairs, mirroring
// tags_to_slots() in scripts/vaani_tokenizer.py.
std::vector<std::pair<std::string, std::string>> merge_bio_tags(
    const std::vector<std::string>& words,
    const std::vector<std::string>& word_tags) {
    std::vector<std::pair<std::string, std::string>> slots;
    std::string current_key;
    std::string current_words;

    auto flush = [&]() {
        if (!current_key.empty() && !current_words.empty()) {
            slots.emplace_back(current_key, current_words);
        }
        current_key.clear();
        current_words.clear();
    };

    for (std::size_t i = 0; i < words.size() && i < word_tags.size(); ++i) {
        const std::string& tag = word_tags[i];
        const std::string& word = words[i];
        if (tag.rfind("B-", 0) == 0) {
            flush();
            current_key = tag.substr(2);
            current_words = word;
        } else if (tag.rfind("I-", 0) == 0) {
            const std::string key = tag.substr(2);
            if (current_key != key) {
                flush();
                current_key = key;
                current_words = word;
            } else {
                current_words += ' ';
                current_words += word;
            }
        } else {
            flush();
        }
    }
    flush();
    return slots;
}

// ──────────────────────────────────────────────
// Inference
// ──────────────────────────────────────────────

// Run the model on encoded text and assemble the result JSON.
// On success json_output receives {"intent":...,"slots":{...}}, or the
// unknown sentinel when the utterance is not a recognized command family.
// On any failure the function returns false with a human-readable reason.
bool run_inference(const EncodedText& encoded, std::string_view normalized,
                   std::string& json_output, std::string& error) {
    OnnxBackend& b = backend();
    if (!b.ready) {
        error = "ONNX Runtime session is not initialized";
        return false;
    }

    const std::size_t sequence =
        static_cast<std::size_t>(b.sequence_length > 0 ? b.sequence_length : 64);

    std::vector<std::int64_t> input_ids(encoded.ids.begin(), encoded.ids.end());
    if (input_ids.size() > sequence) input_ids.resize(sequence);
    input_ids.resize(sequence, g_state.vocab_pad_id);

    const std::array<std::int64_t, 2> input_shape{
        1, static_cast<std::int64_t>(sequence)};
    const Ort::MemoryInfo memory_info =
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<std::int64_t>(
        memory_info, input_ids.data(), input_ids.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {b.input_name.c_str()};
    const char* output_names[] = {b.intent_output_name.c_str(),
                                  b.slot_output_name.c_str()};

    std::vector<Ort::Value> outputs;
    try {
        outputs = b.session->Run(Ort::RunOptions{nullptr}, input_names, &tensor,
                                 1, output_names, 2);
    } catch (const Ort::Exception& exception) {
        error = std::string("session Run failed: ") + exception.what();
        return false;
    } catch (const std::exception& exception) {
        error = std::string("session Run failed: ") + exception.what();
        return false;
    }

    const std::int64_t intent_count =
        outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const float* intent_logits = outputs[0].GetTensorData<float>();
    if (!intent_logits || intent_count <= 0) {
        error = "model returned no intent logits";
        return false;
    }
    const std::vector<float> intent_values(
        intent_logits, intent_logits + intent_count);
    if (is_out_of_domain(intent_values, normalized)) {
        json_output = make_unknown_json();
        return true;
    }
    const std::int64_t intent_index =
        std::max_element(intent_values.begin(), intent_values.end()) -
        intent_values.begin();
    auto intent_entry = g_state.intent_labels.find(static_cast<int>(intent_index));
    if (intent_entry == g_state.intent_labels.end()) {
        error = "no intent label registered for model output index " +
                std::to_string(intent_index);
        return false;
    }

    const auto slot_shape =
        outputs[1].GetTensorTypeAndShapeInfo().GetShape();
    if (slot_shape.size() != 3 || slot_shape[1] <= 0 || slot_shape[2] <= 0) {
        error = "model returned unexpected slot_logits shape";
        return false;
    }
    const std::int64_t positions = slot_shape[1];
    const std::int64_t label_count = slot_shape[2];
    const float* slot_logits = outputs[1].GetTensorData<float>();
    if (!slot_logits) {
        error = "model returned no slot logits";
        return false;
    }

    // Map token tags onto words using the span start token, exactly like
    // scripts/onnx_inference.py does.
    std::vector<std::string> word_tags;
    word_tags.reserve(encoded.spans.size());
    for (const auto& span : encoded.spans) {
        const std::size_t position = span.first;
        if (position >= static_cast<std::size_t>(positions)) break;
        const float* row = slot_logits + position * label_count;
        const std::int64_t tag_index =
            std::max_element(row, row + label_count) - row;
        auto tag_entry =
            g_state.slot_labels.find(static_cast<int>(tag_index));
        word_tags.push_back(tag_entry != g_state.slot_labels.end()
                                ? tag_entry->second
                                : "O");
    }

    const auto slots = merge_bio_tags(encoded.words, word_tags);

    json_output = "{\"intent\":";
    append_json_string(json_output, intent_entry->second);
    json_output += ",\"slots\":{";
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (i > 0) json_output += ',';
        append_json_string(json_output, slots[i].first);
        json_output += ':';
        append_json_string(json_output, slots[i].second);
    }
    json_output += "}}";
    return true;
}

// Build the encoded text for one parse call using the model's sequence
// length (session must already be ready).
EncodedText encode_for_session(std::string_view normalized) {
    const std::size_t sequence = static_cast<std::size_t>(
        backend().sequence_length > 0 ? backend().sequence_length : 64);
    return encode_text(normalized, sequence, g_state.vocab,
                       g_state.vocab_cls_id, g_state.vocab_sep_id);
}

// ──────────────────────────────────────────────
// Initialization
// ──────────────────────────────────────────────

bool initialize(const char* model_path, const char* vocab_path,
                const char* intent_labels_path, const char* slot_labels_path) {
    // Reset the global state. Never memset a non-trivial type: RuntimeState
    // contains std::string and std::unordered_map members.
    g_state = RuntimeState{};

    // 1. Load vocabulary
    g_state.vocab = load_vocab(vocab_path ? vocab_path : nullptr);

    // 2. Load intent labels
    load_label_json(intent_labels_path, g_state.intent_labels);
    if (g_state.intent_labels.empty()) {
        g_state.intent_labels = {
            {0, "set_reminder"}, {1, "send_message"}, {2, "play_media"},
            {3, "check_weather"}, {4, "set_alarm"},
        };
    }

    // 3. Load slot labels
    load_label_json(slot_labels_path, g_state.slot_labels);
    if (g_state.slot_labels.empty()) {
        g_state.slot_labels = {
            {0, "O"}, {1, "B-time"}, {2, "I-time"},
            {3, "B-recipient"}, {4, "I-recipient"},
            {5, "B-message"}, {6, "I-message"},
            {7, "B-title"}, {8, "I-title"},
            {9, "B-location"}, {10, "I-location"},
            {11, "B-media_type"}, {12, "I-media_type"},
        };
    }

    // 4. Resolve special token ids from the vocabulary itself.
    g_state.vocab_pad_id = vocab_id(g_state.vocab, "[PAD]", 0);
    g_state.vocab_unk_id = vocab_id(g_state.vocab, "[UNK]", 1);
    g_state.vocab_cls_id = vocab_id(g_state.vocab, "[CLS]", 2);
    g_state.vocab_sep_id = vocab_id(g_state.vocab, "[SEP]", 3);

    // 5. Resolve the model path (default: models/vaani_nlu.onnx relative
    //    to the working directory, then relative to the source tree).
    std::string model_to_use = model_path ? model_path : "models/vaani_nlu.onnx";
    if (!std::filesystem::exists(model_to_use)) {
        const std::string fallback = "models/" + std::string(model_path ? model_path : "vaani_nlu.onnx");
        if (std::filesystem::exists(fallback)) {
            model_to_use = fallback;
        }
    }

    // 6. Create the in-process ONNX Runtime session.
    std::string error;
    if (!ensure_backend(model_to_use, error)) {
        std::cerr << "vaani_init: ONNX Runtime session creation failed for "
                  << model_to_use << ": " << error << '\n';
        g_state.init_failed = true;
        return false;
    }
    g_state.model_path = model_to_use;

    g_state.initialized = true;
    return true;
}

}  // namespace

// ──────────────────────────────────────────────
// C ABI
// ──────────────────────────────────────────────

extern "C" bool vaani_init(const char* model_path, const char* vocab_path,
                           const char* intent_labels_path,
                           const char* slot_labels_path) {
    return initialize(model_path, vocab_path, intent_labels_path, slot_labels_path);
}

extern "C" bool vaani_init_from_assets(void* asset_manager,
                                       const char* asset_directory,
                                       const char* storage_directory) {
#if !defined(__ANDROID__)
    (void)asset_manager;
    (void)asset_directory;
    (void)storage_directory;
    std::cerr << "vaani_init_from_assets: assets API is available only on Android\n";
    return false;
#else
    if (!asset_manager || !storage_directory || !*storage_directory) {
        std::cerr << "vaani_init_from_assets: asset manager and storage directory are required\n";
        return false;
    }

    static std::mutex copy_mutex;
    std::lock_guard<std::mutex> lock(copy_mutex);

    AAssetManager* manager =
        static_cast<AAssetManager*>(asset_manager);
    const std::array<const char*, 4> names = {
        "vaani_nlu.onnx", "vocab.txt",
        "intent_labels.json", "slot_labels.json"
    };

    const std::filesystem::path asset_dir =
        asset_directory ? asset_directory : "";
    if (asset_dir.is_absolute()) {
        std::cerr << "vaani_init_from_assets: asset directory must be relative\n";
        return false;
    }
    for (const auto& component : asset_dir) {
        if (component == "..") {
            std::cerr << "vaani_init_from_assets: asset directory cannot escape assets root\n";
            return false;
        }
    }

    std::error_code ec;
    const std::filesystem::path storage_dir(storage_directory);
    std::filesystem::create_directories(storage_dir, ec);
    if (ec) {
        std::cerr << "vaani_init_from_assets: cannot create storage directory: "
                  << ec.message() << '\n';
        return false;
    }

    std::array<std::filesystem::path, 4> copied;
    for (std::size_t i = 0; i < names.size(); ++i) {
        const std::string asset_path =
            (asset_dir / names[i]).generic_string();
        AAsset* asset = AAssetManager_open(
            manager, asset_path.c_str(), AASSET_MODE_STREAMING);
        if (!asset) {
            std::cerr << "vaani_init_from_assets: missing asset "
                      << asset_path << '\n';
            return false;
        }

        copied[i] = storage_dir / names[i];
        const std::filesystem::path temporary = copied[i].string() + ".tmp";
        std::filesystem::remove(temporary, ec);
        ec.clear();
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) {
            AAsset_close(asset);
            std::cerr << "vaani_init_from_assets: cannot write "
                      << temporary << '\n';
            return false;
        }

        char buffer[64 * 1024];
        int bytes_read = 0;
        while ((bytes_read = AAsset_read(asset, buffer, sizeof(buffer))) > 0) {
            output.write(buffer, bytes_read);
        }
        AAsset_close(asset);
        output.close();
        if (bytes_read < 0 || !output) {
            std::filesystem::remove(temporary, ec);
            std::cerr << "vaani_init_from_assets: failed to copy "
                      << asset_path << '\n';
            return false;
        }
        std::filesystem::rename(temporary, copied[i], ec);
        if (ec) {
            std::filesystem::remove(temporary);
            std::cerr << "vaani_init_from_assets: cannot finalize "
                      << copied[i] << ": " << ec.message() << '\n';
            return false;
        }
    }

    const std::string model = copied[0].string();
    const std::string vocab = copied[1].string();
    const std::string intents = copied[2].string();
    const std::string slots = copied[3].string();
    return initialize(model.c_str(), vocab.c_str(),
                      intents.c_str(), slots.c_str());
#endif
}

// Legacy entry point with no arguments using default paths
extern "C" bool vaani_init_default() {
    return vaani_init("models/vaani_nlu.onnx",
                      "models/vocab.txt",
                      "models/intent_labels.json",
                      "models/slot_labels.json");
}

extern "C" const char* vaani_parse(const char* raw_text) {
    // Measures real per-call latency on every return path.
    struct LatencyRecorder {
        Clock::time_point started = Clock::now();
        ~LatencyRecorder() {
            const double elapsed =
                std::chrono::duration<double, std::milli>(Clock::now() - started).count();
            g_parse_latency_ms = g_parse_latency_ms < 0.0
                                     ? elapsed
                                     : 0.9 * g_parse_latency_ms + 0.1 * elapsed;
        }
    } latency_recorder;

    // Never invent an answer: a known-bad init, missing input, or failed
    // lazy init returns a parseable error payload.
    if (g_state.init_failed) {
        thread_local std::string error_buffer;
        error_buffer = make_error_json();
        return error_buffer.c_str();
    }
    if (!raw_text) {
        thread_local std::string null_buffer;
        null_buffer = make_error_json();
        return null_buffer.c_str();
    }

    if (!g_state.initialized) {
        if (!initialize(nullptr, nullptr, nullptr, nullptr)) {
            thread_local std::string init_buffer;
            init_buffer = make_error_json();
            return init_buffer.c_str();
        }
    }

    // Step 1: Normalize via C++17 normalizer
    const char* normalized = normalize_text(raw_text);
    if (!normalized) normalized = "";

    // Step 2: Tokenize (with word spans for slot reconstruction)
    const EncodedText encoded = encode_for_session(normalized);

    // Step 3 + 4: In-process ONNX Runtime inference and JSON assembly
    static thread_local std::string json_buffer;
    json_buffer.clear();
    std::string error;
    if (!run_inference(encoded, normalized, json_buffer, error)) {
        std::cerr << "vaani_parse: " << error << '\n';
        json_buffer = make_error_json();
    }
    return json_buffer.c_str();
}

extern "C" void vaani_free_result(const char* json_str) {
    // No-op: result lives in a thread_local buffer, overwritten each call.
    (void)json_str;
}

extern "C" float vaani_get_estimated_latency_ms() {
    // Rolling average of real parse() calls on this thread; 0 until the
    // first call completes. The library no longer reports a hardcoded
    // benchmark number.
    if (g_parse_latency_ms < 0.0) return 0.0f;
    return static_cast<float>(g_parse_latency_ms);
}