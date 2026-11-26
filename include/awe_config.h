#pragma once

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Model selection mode for Augmatic Wake Engine.
 */
typedef enum {
    AWE_MODEL_AUGTECH = 0,    /*!< Single model: "Hey Augtech" */
    AWE_MODEL_WITTELB,        /*!< Single model: "Hey WittelB" */
    AWE_MODEL_DUAL            /*!< Dual concurrent models: evaluates both models per stride */
} awe_model_select_t;

/**
 * @brief Engine operational states.
 */
typedef enum {
    AWE_STATE_UNINITIALIZED = 0,
    AWE_STATE_INITIALIZED,
    AWE_STATE_LISTENING,
    AWE_STATE_DETECTED,
    AWE_STATE_COOLDOWN,
    AWE_STATE_ERROR
} awe_state_t;

/**
 * @brief Asynchronous detection event callback.
 */
typedef void (*awe_detection_cb_t)(const char *model_name, float score, void *user_ctx);

/**
 * @brief Engine configuration parameters.
 */
typedef struct {
    awe_model_select_t model_mode; /*!< Model mode: AUGTECH, WITTELB, or DUAL (default: AWE_MODEL_AUGTECH) */
    float detection_threshold;     /*!< Detection probability cutoff, 0.80f - 0.98f (default: 0.92f) */
    size_t sliding_window_len;     /*!< Number of 10 ms slices to average (default: 5) */
    uint32_t cooldown_ms;          /*!< Debounce period between detections in ms (default: 1500) */
    awe_detection_cb_t callback;   /*!< Event callback function (optional, can be NULL) */
    void *user_ctx;                /*!< User context forwarded to callback */
} awe_config_t;

/**
 * @brief Real-time telemetry statistics.
 */
typedef struct {
    uint32_t total_invocations;    /*!< Total inference invokes completed */
    uint32_t total_detections;     /*!< Total confirmed wake triggers */
    uint32_t last_latency_us;      /*!< Last model invoke duration in microseconds */
    float last_raw_score_augtech;  /*!< Most recent instantaneous raw score for Augtech [0.0 - 1.0] */
    float last_smooth_score_augtech;/*!< Most recent smoothed score for Augtech [0.0 - 1.0] */
    float last_raw_score_wittelb;  /*!< Most recent instantaneous raw score for WittelB [0.0 - 1.0] */
    float last_smooth_score_wittelb;/*!< Most recent smoothed score for WittelB [0.0 - 1.0] */
    float peak_score_augtech;      /*!< Peak smoothed score for Augtech since last reset */
    float peak_score_wittelb;      /*!< Peak smoothed score for WittelB since last reset */
    float current_threshold;       /*!< Active detection threshold [0.0 - 1.0] */
    bool in_cooldown;              /*!< True if currently in cooldown debounce period */
    uint32_t cooldown_remaining_ms;/*!< Remaining cooldown in milliseconds */
    const char *last_detected_phrase; /*!< Phrase that triggered the most recent detection */
    awe_state_t state;             /*!< Current engine state */
} awe_stats_t;

#ifdef __cplusplus
}
#endif
