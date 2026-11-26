#include "awe_frontend.h"
#include <cstring>
#include "esp_log.h"

#include "frontend.h"
#include "frontend_util.h"

static const char *TAG = "AWE_FE";

namespace awe {
namespace frontend {

static struct FrontendState s_frontend_state;
static struct FrontendConfig s_frontend_config;
static bool s_initialized = false;

esp_err_t init(void)
{
    FrontendFillConfigWithDefaults(&s_frontend_config);
    s_frontend_config.window.size_ms = AWE_FRONTEND_WINDOW_MS;
    s_frontend_config.window.step_size_ms = AWE_FRONTEND_STEP_MS;
    s_frontend_config.filterbank.num_channels = AWE_FRONTEND_FEATURE_CHANNELS;
    s_frontend_config.filterbank.lower_band_limit = 125.0f;
    s_frontend_config.filterbank.upper_band_limit = 7500.0f;
    s_frontend_config.noise_reduction.smoothing_bits = 10;
    s_frontend_config.noise_reduction.even_smoothing = 0.025f;
    s_frontend_config.noise_reduction.odd_smoothing = 0.06f;
    s_frontend_config.noise_reduction.min_signal_remaining = 0.05f;
    s_frontend_config.pcan_gain_control.enable_pcan = 1;
    s_frontend_config.pcan_gain_control.strength = 0.95f;
    s_frontend_config.pcan_gain_control.offset = 80.0f;
    s_frontend_config.pcan_gain_control.gain_bits = 21;
    s_frontend_config.log_scale.enable_log = 1;
    s_frontend_config.log_scale.scale_shift = 6;

    if (!FrontendPopulateState(&s_frontend_config, &s_frontend_state, AWE_FRONTEND_SAMPLE_RATE)) {
        ESP_LOGE(TAG, "FrontendPopulateState failed");
        return ESP_FAIL;
    }

    s_initialized = true;
    ESP_LOGI(TAG, "AWE Frontend initialized (40 mel channels, PCAN, 30ms window, 10ms step)");
    return ESP_OK;
}

void reset(void)
{
    if (s_initialized) {
        FrontendReset(&s_frontend_state);
    }
}

esp_err_t process_samples(const int16_t *samples, size_t num_samples, awe_frontend_slice_cb_t slice_cb, void *user_ctx)
{
    if (!s_initialized || !samples || !slice_cb) {
        return ESP_ERR_INVALID_STATE;
    }

    size_t samples_remaining = num_samples;
    const int16_t *ptr = samples;
    int8_t slice_buffer[AWE_FRONTEND_FEATURE_CHANNELS];

    while (samples_remaining > 0) {
        size_t samples_read = 0;
        struct FrontendOutput out = FrontendProcessSamples(&s_frontend_state, ptr, samples_remaining, &samples_read);

        ptr += samples_read;
        samples_remaining -= samples_read;

        if (out.values != nullptr && out.size >= AWE_FRONTEND_FEATURE_CHANNELS) {
            for (size_t i = 0; i < AWE_FRONTEND_FEATURE_CHANNELS; i++) {
                slice_buffer[i] = awe_frontend_scale_to_int8(out.values[i]);
            }
            slice_cb(slice_buffer, user_ctx);
        }
    }

    return ESP_OK;
}

} // namespace frontend
} // namespace awe

extern "C" {
esp_err_t awe_frontend_init(void) { return awe::frontend::init(); }
void awe_frontend_reset(void) { awe::frontend::reset(); }
esp_err_t awe_frontend_process_samples(const int16_t *samples, size_t num_samples, awe_frontend_slice_cb_t slice_cb, void *user_ctx)
{
    return awe::frontend::process_samples(samples, num_samples, slice_cb, user_ctx);
}
}
