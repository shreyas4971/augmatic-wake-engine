#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AWE_FRONTEND_FEATURE_CHANNELS 40
#define AWE_FRONTEND_WINDOW_MS        30
#define AWE_FRONTEND_STEP_MS          10
#define AWE_FRONTEND_SAMPLE_RATE      16000

/**
 * @brief Initialize acoustic feature frontend with microWakeWord parameters.
 *
 * @return ESP_OK on success, ESP_FAIL otherwise.
 */
esp_err_t awe_frontend_init(void);

/**
 * @brief Reset frontend internal history buffers.
 */
void awe_frontend_reset(void);

/**
 * @brief Scale raw filterbank feature uint16 to signed INT8 matching model contract.
 *
 * Formula: ((frontend_val * 256) + 333) / 666 - 128
 */
static inline int8_t awe_frontend_scale_to_int8(uint16_t frontend_val)
{
    int32_t val = (((int32_t)frontend_val * 256) + 333) / 666;
    val -= 128;
    if (val < -128) val = -128;
    if (val > 127)  val = 127;
    return (int8_t)val;
}

/**
 * @brief Process PCM audio through frontend filterbank.
 *
 * Extracts 40-mel PCAN features and invokes slice callback for each 10 ms slice generated.
 *
 * @param samples 16-bit signed PCM audio.
 * @param num_samples Number of samples.
 * @param slice_cb Callback function invoked per 40-mel slice.
 * @param user_ctx User context passed to callback.
 * @return ESP_OK on success.
 */
typedef void (*awe_frontend_slice_cb_t)(const int8_t *slice_40_int8, void *user_ctx);
esp_err_t awe_frontend_process_samples(const int16_t *samples, size_t num_samples, awe_frontend_slice_cb_t slice_cb, void *user_ctx);

#ifdef __cplusplus
}
#endif
