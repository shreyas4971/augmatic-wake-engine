#include "awe.h"
#include "awe_frontend.h"
#include <cstring>
#include "esp_log.h"
#include "esp_timer.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "tensorflow/lite/micro/c/common.h"

static const char *TAG = "AWE_CORE";

namespace awe {
namespace memory {
    esp_err_t allocate_arenas(void);
    uint8_t *get_tensor_arena(int slot, size_t *out_size);
    uint8_t *get_variable_arena(int slot, size_t *out_size);
}
namespace model {
    esp_err_t validate_model(const awe_model_t *model);
}
namespace detector {
    void init(const awe_config_t *cfg);
    void reset(void);
    bool evaluate_channel(int ch, uint8_t prob_uint8, float *out_raw, float *out_smoothed, float *out_win_max);
    float get_threshold(void);
    void set_threshold(float th);
    bool get_cooldown_status(uint32_t *out_remaining_ms);
}
} // namespace awe

namespace {

awe_config_t s_config = {
    .model_mode = AWE_MODEL_AUGTECH,
    .detection_threshold = 0.92f,
    .sliding_window_len = 5,
    .cooldown_ms = 1500,
    .callback = nullptr,
    .user_ctx = nullptr,
};

awe_state_t s_state = AWE_STATE_UNINITIALIZED;
awe_stats_t s_stats = {};
bool s_latest_detection = false;
const char *s_latest_phrase = nullptr;

// TFLM Runtime objects per model instance (Slot 0 = Augtech, Slot 1 = WittelB)
struct ModelEngine {
    const awe_model_t *descriptor;
    tflite::MicroAllocator *allocator;
    tflite::MicroResourceVariables *variables;
    const tflite::Model *tflm_model;
    tflite::MicroInterpreter *interpreter;
    TfLiteTensor *input_tensor;
    TfLiteTensor *output_tensor;
    bool active;
};

static ModelEngine s_engines[2] = {};
static tflite::micro::MicroMutableOpResolver<22> s_op_resolver;
static bool s_resolver_registered = false;
static uint8_t s_stride_step = 0;

void register_streaming_ops(void)
{
    if (s_resolver_registered) return;
    s_op_resolver.AddCallOnce();
    s_op_resolver.AddVarHandle();
    s_op_resolver.AddReshape();
    s_op_resolver.AddReadVariable();
    s_op_resolver.AddStridedSlice();
    s_op_resolver.AddConcatenation();
    s_op_resolver.AddAssignVariable();
    s_op_resolver.AddConv2D();
    s_op_resolver.AddMul();
    s_op_resolver.AddAdd();
    s_op_resolver.AddMean();
    s_op_resolver.AddFullyConnected();
    s_op_resolver.AddLogistic();
    s_op_resolver.AddQuantize();
    s_op_resolver.AddDepthwiseConv2D();
    s_op_resolver.AddAveragePool2D();
    s_op_resolver.AddMaxPool2D();
    s_op_resolver.AddPad();
    s_op_resolver.AddPack();
    s_op_resolver.AddSplitV();
    s_op_resolver.AddRelu();
    s_op_resolver.AddRelu6();
    s_resolver_registered = true;
}

esp_err_t setup_engine_slot(int slot, const awe_model_t *model)
{
    if (slot < 0 || slot > 1 || !model) return ESP_ERR_INVALID_ARG;
    ModelEngine &eng = s_engines[slot];

    esp_err_t err = awe::model::validate_model(model);
    if (err != ESP_OK) return err;

    eng.descriptor = model;

    // 1. Setup Resource Variables in pre-allocated Variable Arena
    size_t var_size = 0;
    uint8_t *var_arena = awe::memory::get_variable_arena(slot, &var_size);
    if (!eng.allocator) {
        eng.allocator = tflite::MicroAllocator::Create(var_arena, var_size);
        eng.variables = tflite::MicroResourceVariables::Create(eng.allocator, 28);
    }

    // 2. Setup MicroInterpreter in pre-allocated Tensor Arena
    size_t tensor_size = 0;
    uint8_t *tensor_arena = awe::memory::get_tensor_arena(slot, &tensor_size);
    eng.tflm_model = tflite::GetModel(model->tflite_bytes);

    if (eng.interpreter) {
        delete eng.interpreter;
        eng.interpreter = nullptr;
    }

    eng.interpreter = new tflite::MicroInterpreter(
        eng.tflm_model, s_op_resolver, tensor_arena, tensor_size, eng.variables);

    TfLiteStatus status = eng.interpreter->AllocateTensors();
    if (status != kTfLiteOk) {
        ESP_LOGE(TAG, "Slot %d AllocateTensors() failed: %d", slot, (int)status);
        return ESP_FAIL;
    }

    eng.input_tensor = eng.interpreter->input(0);
    eng.output_tensor = eng.interpreter->output(0);
    eng.active = true;

    ESP_LOGI(TAG, "Slot %d [%s] ready: Input=[%ld,%ld,%ld,%ld] (%d bytes), Output=[%ld,%ld]",
             slot, model->name,
             (long)(eng.input_tensor->dims->size > 0 ? eng.input_tensor->dims->data[0] : 0),
             (long)(eng.input_tensor->dims->size > 1 ? eng.input_tensor->dims->data[1] : 0),
             (long)(eng.input_tensor->dims->size > 2 ? eng.input_tensor->dims->data[2] : 0),
             (long)(eng.input_tensor->dims->size > 3 ? eng.input_tensor->dims->data[3] : 0),
             (int)eng.input_tensor->bytes,
             (long)(eng.output_tensor->dims->size > 0 ? eng.output_tensor->dims->data[0] : 0),
             (long)(eng.output_tensor->dims->size > 1 ? eng.output_tensor->dims->data[1] : 0));

    return ESP_OK;
}

void on_frontend_slice(const int8_t *slice_40_int8, void *user_ctx)
{
    if (s_state != AWE_STATE_LISTENING && s_state != AWE_STATE_DETECTED) {
        return;
    }

    // Stride 3 (3 slices = 30 ms)
    constexpr uint8_t STRIDE = 3;
    s_stride_step = s_stride_step % STRIDE;

    // Feed slice into active model input buffers
    for (int slot = 0; slot < 2; slot++) {
        ModelEngine &eng = s_engines[slot];
        if (eng.active && eng.input_tensor) {
            int8_t *buf = eng.input_tensor->data.int8;
            std::memcpy(buf + (AWE_FRONTEND_FEATURE_CHANNELS * s_stride_step),
                        slice_40_int8, AWE_FRONTEND_FEATURE_CHANNELS);
        }
    }
    s_stride_step++;

    // When stride reaches 3 (every 30 ms), invoke inference
    if (s_stride_step >= STRIDE) {
        int64_t t0 = esp_timer_get_time();

        // 1. Slot 0 (Augtech)
        bool aug_active = (s_config.model_mode == AWE_MODEL_AUGTECH || s_config.model_mode == AWE_MODEL_DUAL);
        if (aug_active && s_engines[0].active && s_engines[0].interpreter) {
            TfLiteStatus st = s_engines[0].interpreter->Invoke();
            if (st == kTfLiteOk) {
                s_stats.total_invocations++;
                uint8_t prob = 0;
                if (s_engines[0].output_tensor->type == kTfLiteUInt8) {
                    prob = s_engines[0].output_tensor->data.uint8[0];
                } else if (s_engines[0].output_tensor->type == kTfLiteInt8) {
                    int32_t val = (int32_t)s_engines[0].output_tensor->data.int8[0] + 128;
                    prob = (uint8_t)((val < 0) ? 0 : ((val > 255) ? 255 : val));
                }
                float raw = 0.0f, smooth = 0.0f, win_max = 0.0f;
                bool det = awe::detector::evaluate_channel(0, prob, &raw, &smooth, &win_max);
                s_stats.last_raw_score_augtech = raw;
                s_stats.last_smooth_score_augtech = smooth;
                if (smooth > s_stats.peak_score_augtech) {
                    s_stats.peak_score_augtech = smooth;
                }

                if (det) {
                    s_latest_detection = true;
                    s_latest_phrase = "Hey Augtech";
                    s_stats.last_detected_phrase = s_latest_phrase;
                    s_stats.total_detections++;
                    int64_t det_time_us = esp_timer_get_time();
                    float th = awe::detector::get_threshold();
                    ESP_LOGI(TAG, ">>> [AWE DETECTED] id=%lu, ts=%" PRId64 " ms, slot=0, model=\"%s\", trigger_score=%.3f, raw=%.3f, win_max=%.3f, th=%.2f, invokes=%lu, cd_rem=0ms, reason=\"score>=threshold\" <<<",
                             (unsigned long)s_stats.total_detections,
                             det_time_us / 1000,
                             s_latest_phrase,
                             smooth,
                             raw,
                             win_max,
                             th,
                             (unsigned long)s_stats.total_invocations);
                    if (s_config.callback) {
                        s_config.callback(s_latest_phrase, smooth, s_config.user_ctx);
                    }
                }
            }
        }

        // 2. Slot 1 (WittelB)
        bool wit_active = (s_config.model_mode == AWE_MODEL_WITTELB || s_config.model_mode == AWE_MODEL_DUAL);
        if (wit_active && s_engines[1].active && s_engines[1].interpreter && !s_latest_detection) {
            TfLiteStatus st = s_engines[1].interpreter->Invoke();
            if (st == kTfLiteOk) {
                s_stats.total_invocations++;
                uint8_t prob = 0;
                if (s_engines[1].output_tensor->type == kTfLiteUInt8) {
                    prob = s_engines[1].output_tensor->data.uint8[0];
                } else if (s_engines[1].output_tensor->type == kTfLiteInt8) {
                    int32_t val = (int32_t)s_engines[1].output_tensor->data.int8[0] + 128;
                    prob = (uint8_t)((val < 0) ? 0 : ((val > 255) ? 255 : val));
                }
                float raw = 0.0f, smooth = 0.0f, win_max = 0.0f;
                bool det = awe::detector::evaluate_channel(1, prob, &raw, &smooth, &win_max);
                s_stats.last_raw_score_wittelb = raw;
                s_stats.last_smooth_score_wittelb = smooth;
                if (smooth > s_stats.peak_score_wittelb) {
                    s_stats.peak_score_wittelb = smooth;
                }

                if (det) {
                    s_latest_detection = true;
                    s_latest_phrase = "Hey WittelB";
                    s_stats.last_detected_phrase = s_latest_phrase;
                    s_stats.total_detections++;
                    int64_t det_time_us = esp_timer_get_time();
                    float th = awe::detector::get_threshold();
                    ESP_LOGI(TAG, ">>> [AWE DETECTED] id=%lu, ts=%" PRId64 " ms, slot=1, model=\"%s\", trigger_score=%.3f, raw=%.3f, win_max=%.3f, th=%.2f, invokes=%lu, cd_rem=0ms, reason=\"score>=threshold\" <<<",
                             (unsigned long)s_stats.total_detections,
                             det_time_us / 1000,
                             s_latest_phrase,
                             smooth,
                             raw,
                             win_max,
                             th,
                             (unsigned long)s_stats.total_invocations);
                    if (s_config.callback) {
                        s_config.callback(s_latest_phrase, smooth, s_config.user_ctx);
                    }
                }
            }
        }

        int64_t t1 = esp_timer_get_time();
        s_stats.last_latency_us = (uint32_t)(t1 - t0);
    }
}

} // anonymous namespace

extern "C" {

esp_err_t awe_init(const awe_config_t *config)
{
    ESP_LOGI(TAG, "Initializing Augmatic Wake Engine (AWE v0.1 Production Integration)...");
    if (config) {
        s_config = *config;
    }

    // 1. Allocate deterministic memory arenas in PSRAM (Zero runtime heap policy)
    esp_err_t err = awe::memory::allocate_arenas();
    if (err != ESP_OK) return err;

    register_streaming_ops();

    // 2. Pre-load both built-in models into dedicated slots
    err = setup_engine_slot(0, &g_awe_builtin_model_augtech);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize Augtech model slot");
        return err;
    }

    err = setup_engine_slot(1, &g_awe_builtin_model_wittelb);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize WittelB model slot");
        return err;
    }

    // 3. Initialize Audio Frontend
    err = awe_frontend_init();
    if (err != ESP_OK) return err;

    // 4. Initialize Multi-Channel Temporal Detector
    awe::detector::init(&s_config);

    s_state = AWE_STATE_INITIALIZED;
    const char *mode_str = (s_config.model_mode == AWE_MODEL_AUGTECH) ? "AUGTECH" :
                           ((s_config.model_mode == AWE_MODEL_WITTELB) ? "WITTELB" : "DUAL (BOTH)");
    ESP_LOGI(TAG, "AWE Initialization Complete! Active Mode: %s, Threshold=%.2f, Cooldown=%lums",
             mode_str, s_config.detection_threshold, (unsigned long)s_config.cooldown_ms);

    return ESP_OK;
}

esp_err_t awe_register_model(const awe_model_t *model)
{
    if (s_state == AWE_STATE_UNINITIALIZED) {
        ESP_LOGE(TAG, "Call awe_init() first");
        return ESP_ERR_INVALID_STATE;
    }
    return setup_engine_slot(0, model);
}

esp_err_t awe_set_model_mode(awe_model_select_t mode)
{
    s_config.model_mode = mode;
    awe_reset();
    const char *mode_str = (mode == AWE_MODEL_AUGTECH) ? "AUGTECH" :
                           ((mode == AWE_MODEL_WITTELB) ? "WITTELB" : "DUAL (BOTH)");
    ESP_LOGI(TAG, "AWE Model Mode Switched -> %s", mode_str);
    return ESP_OK;
}

esp_err_t awe_start(void)
{
    if (s_state == AWE_STATE_UNINITIALIZED) {
        return ESP_ERR_INVALID_STATE;
    }
    s_state = AWE_STATE_LISTENING;
    awe_reset();
    ESP_LOGI(TAG, "AWE Engine Started (State: LISTENING)");
    return ESP_OK;
}

esp_err_t awe_stop(void)
{
    s_state = AWE_STATE_INITIALIZED;
    ESP_LOGI(TAG, "AWE Engine Stopped");
    return ESP_OK;
}

void awe_reset(void)
{
    awe_frontend_reset();
    awe::detector::reset();
    s_stride_step = 0;
    s_latest_detection = false;
    s_latest_phrase = nullptr;
    if (s_state == AWE_STATE_DETECTED) {
        s_state = AWE_STATE_LISTENING;
    }
}

esp_err_t awe_process_audio(const int16_t *pcm, size_t sample_count)
{
    s_latest_detection = false;
    s_latest_phrase = nullptr;
    if (s_state != AWE_STATE_LISTENING && s_state != AWE_STATE_DETECTED) {
        return ESP_OK;
    }
    return awe_frontend_process_samples(pcm, sample_count, on_frontend_slice, nullptr);
}

bool awe_wake_detected(const char **out_detected_phrase)
{
    bool detected = s_latest_detection;
    if (out_detected_phrase && detected) {
        *out_detected_phrase = s_latest_phrase;
    }
    s_latest_detection = false;
    s_latest_phrase = nullptr;
    return detected;
}

void awe_get_stats(awe_stats_t *stats)
{
    if (stats) {
        *stats = s_stats;
        stats->current_threshold = awe::detector::get_threshold();
        uint32_t rem_ms = 0;
        stats->in_cooldown = awe::detector::get_cooldown_status(&rem_ms);
        stats->cooldown_remaining_ms = rem_ms;
        stats->state = s_state;
    }
}

void awe_reset_peaks(void)
{
    s_stats.peak_score_augtech = 0.0f;
    s_stats.peak_score_wittelb = 0.0f;
}

esp_err_t awe_set_threshold(float threshold)
{
    awe::detector::set_threshold(threshold);
    s_config.detection_threshold = threshold;
    ESP_LOGI(TAG, "AWE Detection Threshold updated to: %.3f", threshold);
    return ESP_OK;
}

} // extern "C"
