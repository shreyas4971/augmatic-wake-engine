#include "awe_model.h"
#include "awe_model_augtech.h"
#include "awe_model_wittelb.h"
#include "esp_err.h"
#include "esp_log.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

static const char *TAG = "AWE_MODEL";

// Define built-in production model descriptors
const awe_model_t g_awe_builtin_model_augtech = {
    .name = "Hey Augtech",
    .tflite_bytes = g_awe_model_augtech_data,
    .tflite_len = g_awe_model_augtech_len,
    .expected_stride = 3,
    .feature_channels = 40,
    .default_threshold = 0.92f,
};

const awe_model_t g_awe_builtin_model_wittelb = {
    .name = "Hey WittelB",
    .tflite_bytes = g_awe_model_wittelb_data,
    .tflite_len = g_awe_model_wittelb_len,
    .expected_stride = 3,
    .feature_channels = 40,
    .default_threshold = 0.92f,
};

namespace awe {
namespace model {

esp_err_t validate_model(const awe_model_t *model)
{
    if (!model || !model->tflite_bytes || model->tflite_len == 0) {
        ESP_LOGE(TAG, "Invalid model pointer or length");
        return ESP_ERR_INVALID_ARG;
    }

    // Verify TFLite schema version
    const tflite::Model *tflm = tflite::GetModel(model->tflite_bytes);
    if (!tflm) {
        ESP_LOGE(TAG, "Failed to parse TFLite FlatBuffer header for %s", model->name ? model->name : "Model");
        return ESP_ERR_INVALID_ARG;
    }

    if (tflm->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Model %s schema version %ld != supported %d",
                 model->name ? model->name : "Model",
                 (long)tflm->version(), TFLITE_SCHEMA_VERSION);
        return ESP_ERR_INVALID_VERSION;
    }

    if (model->feature_channels != 40) {
        ESP_LOGE(TAG, "Model feature channels (%u) != 40", model->feature_channels);
        return ESP_ERR_INVALID_ARG;
    }

    ESP_LOGI(TAG, "Model \"%s\" validated: size=%u bytes, stride=%u, channels=%u",
             model->name ? model->name : "Unnamed",
             (unsigned int)model->tflite_len,
             model->expected_stride,
             model->feature_channels);

    return ESP_OK;
}

} // namespace model
} // namespace awe
