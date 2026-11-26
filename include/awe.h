#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_err.h"

#include "awe_config.h"
#include "awe_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize the Augmatic Wake Engine subsystem.
 *
 * Pre-allocates fixed memory arenas in PSRAM. Configures the acoustic frontend.
 * Prepares TFLM interpreters and registers selected models (AUGTECH, WITTELB, or DUAL).
 *
 * @param config Pointer to engine configuration. If NULL, defaults are used.
 * @return ESP_OK on success, ESP_ERR_NO_MEM if PSRAM unavailable.
 */
esp_err_t awe_init(const awe_config_t *config);

/**
 * @brief Register a custom wake-word model descriptor with the engine.
 *
 * @param model Pointer to model descriptor.
 * @return ESP_OK on success, ESP_ERR_INVALID_ARG on incompatible tensor contract.
 */
esp_err_t awe_register_model(const awe_model_t *model);

/**
 * @brief Select active model mode (AWE_MODEL_AUGTECH, AWE_MODEL_WITTELB, AWE_MODEL_DUAL).
 *
 * Can be changed at runtime while engine is initialized or running.
 *
 * @param mode The desired model mode.
 * @return ESP_OK on success.
 */
esp_err_t awe_set_model_mode(awe_model_select_t mode);

/**
 * @brief Start wake engine listening mode.
 *
 * @return ESP_OK on success.
 */
esp_err_t awe_start(void);

/**
 * @brief Stop or pause wake engine listening mode.
 *
 * @return ESP_OK on success.
 */
esp_err_t awe_stop(void);

/**
 * @brief Reset internal rolling buffers, sliding windows, and cooldown timers.
 */
void awe_reset(void);

/**
 * @brief Feed 16 kHz 16-bit mono PCM audio samples to the engine.
 *
 * Operates with STRICT ZERO HEAP ALLOCATIONS.
 *
 * @param pcm Pointer to 16-bit PCM audio samples.
 * @param sample_count Number of samples in this chunk.
 * @return ESP_OK on success.
 */
esp_err_t awe_process_audio(const int16_t *pcm, size_t sample_count);

/**
 * @brief Query if a wake-word detection occurred in the latest audio frame.
 *
 * @param out_detected_phrase Optional pointer to store the name of the detected phrase.
 * @return true if wake word detected, false otherwise.
 */
bool awe_wake_detected(const char **out_detected_phrase);

/**
 * @brief Query real-time performance and diagnostic statistics.
 *
 * @param stats Pointer to output statistics structure.
 */
void awe_get_stats(awe_stats_t *stats);

/**
 * @brief Reset diagnostic peak score tracking.
 */
void awe_reset_peaks(void);

/**
 * @brief Set or calibrate detection threshold at runtime.
 *
 * @param threshold Float value typically between 0.80f and 0.98f.
 * @return ESP_OK on success.
 */
esp_err_t awe_set_threshold(float threshold);

#ifdef __cplusplus
}
#endif
