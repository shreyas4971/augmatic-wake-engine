#pragma once

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Descriptor structure for an AWE wake word model.
 */
typedef struct {
    const char *name;              /*!< Human-readable model identifier (e.g. "Hey Augtech") */
    const uint8_t *tflite_bytes;   /*!< Pointer to 16-byte aligned TFLite FlatBuffer binary */
    size_t tflite_len;             /*!< Length of model bytes */
    uint8_t expected_stride;       /*!< Stride steps (e.g. 3 for [1, 3, 40] tensor shape) */
    uint8_t feature_channels;      /*!< Number of Mel channels (must be 40) */
    float default_threshold;       /*!< Recommended probability detection cutoff [0.0 - 1.0] */
} awe_model_t;

/**
 * @brief Built-in production models.
 */
extern const awe_model_t g_awe_builtin_model_augtech;
extern const awe_model_t g_awe_builtin_model_wittelb;

#ifdef __cplusplus
}
#endif
