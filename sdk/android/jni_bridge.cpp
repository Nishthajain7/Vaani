/**
 * JNI bridge for the Android VaaniNLU Kotlin wrapper.
 */

#include <jni.h>

#include <mutex>
#include <string>
#include <utility>

#include <android/asset_manager_jni.h>

extern "C" {
const char* vaani_parse(const char* raw_text);
void vaani_free_result(const char* json_str);
float vaani_get_estimated_latency_ms();
bool vaani_init(const char* model_path, const char* vocab_path,
                const char* intent_labels_path, const char* slot_labels_path);
bool vaani_init_from_assets(void* asset_manager,
                            const char* asset_directory,
                            const char* storage_directory);
}

namespace {

struct RuntimePaths {
    std::string model;
    std::string vocab;
    std::string intents;
    std::string slots;
};

std::mutex g_paths_mutex;
RuntimePaths g_paths;
thread_local bool g_runtime_initialized = false;

void remember_paths(RuntimePaths paths) {
    {
        std::lock_guard<std::mutex> lock(g_paths_mutex);
        g_paths = std::move(paths);
    }
    g_runtime_initialized = true;
}

bool initialize_thread() {
    if (g_runtime_initialized) return true;

    RuntimePaths paths;
    {
        std::lock_guard<std::mutex> lock(g_paths_mutex);
        paths = g_paths;
    }
    if (paths.model.empty()) return false;

    g_runtime_initialized = vaani_init(
        paths.model.c_str(), paths.vocab.c_str(),
        paths.intents.c_str(), paths.slots.c_str());
    return g_runtime_initialized;
}

jobject make_json(JNIEnv* env, const char* json) {
    jclass cls = env->FindClass("org/json/JSONObject");
    if (!cls) return nullptr;
    jmethodID constructor = env->GetMethodID(
        cls, "<init>", "(Ljava/lang/String;)V");
    if (!constructor) {
        env->DeleteLocalRef(cls);
        return nullptr;
    }
    jstring value = env->NewStringUTF(json);
    if (!value) {
        env->DeleteLocalRef(cls);
        return nullptr;
    }
    jobject result = env->NewObject(cls, constructor, value);
    env->DeleteLocalRef(value);
    env->DeleteLocalRef(cls);
    return result;
}

bool read_string(JNIEnv* env, jstring input, std::string& output) {
    if (!input) return false;
    const char* chars = env->GetStringUTFChars(input, nullptr);
    if (!chars) return false;
    output.assign(chars);
    env->ReleaseStringUTFChars(input, chars);
    return true;
}

}  // namespace

extern "C" jobject Java_com_vaani_nlu_VaaniNLU_nativeParse(
    JNIEnv* env, jobject /*thiz*/, jstring text) {
    if (!text || !initialize_thread()) {
        return make_json(env, "{\"intent\":\"error\",\"slots\":{}}");
    }

    const char* raw_text = env->GetStringUTFChars(text, nullptr);
    if (!raw_text) {
        return make_json(env, "{\"intent\":\"error\",\"slots\":{}}");
    }

    const char* json = vaani_parse(raw_text);
    env->ReleaseStringUTFChars(text, raw_text);
    if (!json) {
        return make_json(env, "{\"intent\":\"error\",\"slots\":{}}");
    }

    jobject result = make_json(env, json);
    vaani_free_result(json);
    return result;
}

extern "C" jfloat Java_com_vaani_nlu_VaaniNLU_nativeGetEstimatedLatencyMs(
    JNIEnv* /*env*/, jobject /*thiz*/) {
    return vaani_get_estimated_latency_ms();
}

extern "C" jboolean Java_com_vaani_nlu_VaaniNLU_nativeInitializeFromAssets(
    JNIEnv* env, jobject /*thiz*/, jobject asset_manager,
    jstring asset_directory, jstring storage_directory) {
    if (!asset_manager) return JNI_FALSE;

    std::string asset_dir;
    std::string storage_dir;
    if (!read_string(env, asset_directory, asset_dir) ||
        !read_string(env, storage_directory, storage_dir)) {
        return JNI_FALSE;
    }

    AAssetManager* manager = AAssetManager_fromJava(env, asset_manager);
    if (!manager || !vaani_init_from_assets(
            manager, asset_dir.c_str(), storage_dir.c_str())) {
        return JNI_FALSE;
    }

    remember_paths({
        storage_dir + "/vaani_nlu.onnx",
        storage_dir + "/vocab.txt",
        storage_dir + "/intent_labels.json",
        storage_dir + "/slot_labels.json",
    });
    return JNI_TRUE;
}

extern "C" jboolean Java_com_vaani_nlu_VaaniNLU_nativeInitialize(
    JNIEnv* env, jobject /*thiz*/,
    jstring model_path, jstring vocab_path,
    jstring intent_labels_path, jstring slot_labels_path) {
    RuntimePaths paths;
    if (!read_string(env, model_path, paths.model) ||
        !read_string(env, vocab_path, paths.vocab) ||
        !read_string(env, intent_labels_path, paths.intents) ||
        !read_string(env, slot_labels_path, paths.slots)) {
        return JNI_FALSE;
    }
    if (!vaani_init(paths.model.c_str(), paths.vocab.c_str(),
                    paths.intents.c_str(), paths.slots.c_str())) {
        return JNI_FALSE;
    }
    remember_paths(std::move(paths));
    return JNI_TRUE;
}
