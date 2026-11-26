#include "awe_config.h"
#include <cstring>
#include "esp_timer.h"

namespace awe {
namespace detector {

// Maximum sliding window length (zero dynamic allocations)
constexpr size_t MAX_SLIDING_WINDOW_LEN = 16;
constexpr int16_t MIN_SLICES_BEFORE_DETECTION = 100;

struct ChannelDetector {
    uint8_t window_buf[MAX_SLIDING_WINDOW_LEN];
    size_t window_idx;
    int16_t ignore_slices;
    float last_raw;
    float last_smoothed;
};

static ChannelDetector s_det[2]; // 0: Augtech, 1: WittelB
static size_t s_window_len = 5;
static float s_threshold = 0.92f;
static uint32_t s_cooldown_ms = 1500;
static int64_t s_last_detection_time_ms = 0;

void reset(void);

void init(const awe_config_t *cfg)
{
    if (cfg) {
        s_threshold = (cfg->detection_threshold > 0.0f) ? cfg->detection_threshold : 0.92f;
        s_window_len = (cfg->sliding_window_len > 0 && cfg->sliding_window_len <= MAX_SLIDING_WINDOW_LEN)
                           ? cfg->sliding_window_len
                           : 5;
        s_cooldown_ms = (cfg->cooldown_ms > 0) ? cfg->cooldown_ms : 1500;
    }
    reset();
    s_last_detection_time_ms = 0;
}

void reset(void)
{
    for (int i = 0; i < 2; i++) {
        std::memset(s_det[i].window_buf, 0, sizeof(s_det[i].window_buf));
        s_det[i].window_idx = 0;
        s_det[i].ignore_slices = -MIN_SLICES_BEFORE_DETECTION;
        s_det[i].last_raw = 0.0f;
        s_det[i].last_smoothed = 0.0f;
    }
}

bool evaluate_channel(int ch, uint8_t prob_uint8, float *out_raw, float *out_smoothed, float *out_win_max)
{
    if (ch < 0 || ch > 1) return false;
    ChannelDetector &d = s_det[ch];

    float raw_score = (float)prob_uint8 / 255.0f;
    d.last_raw = raw_score;
    if (out_raw) *out_raw = raw_score;

    d.window_buf[d.window_idx] = prob_uint8;
    d.window_idx = (d.window_idx + 1) % s_window_len;

    if (d.ignore_slices < 0) {
        d.ignore_slices++;
        d.last_smoothed = 0.0f;
        if (out_smoothed) *out_smoothed = 0.0f;
        if (out_win_max) *out_win_max = 0.0f;
        return false;
    }

    uint32_t sum = 0;
    uint8_t max_val = 0;
    for (size_t i = 0; i < s_window_len; i++) {
        sum += d.window_buf[i];
        if (d.window_buf[i] > max_val) {
            max_val = d.window_buf[i];
        }
    }
    float avg_score = ((float)sum / (float)s_window_len) / 255.0f;
    d.last_smoothed = avg_score;
    if (out_smoothed) *out_smoothed = avg_score;
    if (out_win_max) *out_win_max = (float)max_val / 255.0f;

    uint8_t cutoff_uint8 = (uint8_t)(s_threshold * 255.0f);
    int64_t now_ms = esp_timer_get_time() / 1000;

    if (sum > (cutoff_uint8 * s_window_len)) {
        if (now_ms - s_last_detection_time_ms >= (int64_t)s_cooldown_ms) {
            s_last_detection_time_ms = now_ms;
            // Clear both detector windows on trigger to suppress cross-activation/bouncing
            std::memset(s_det[0].window_buf, 0, sizeof(s_det[0].window_buf));
            std::memset(s_det[1].window_buf, 0, sizeof(s_det[1].window_buf));
            s_det[0].ignore_slices = -MIN_SLICES_BEFORE_DETECTION;
            s_det[1].ignore_slices = -MIN_SLICES_BEFORE_DETECTION;
            return true;
        }
    }

    if (prob_uint8 < cutoff_uint8) {
        if (d.ignore_slices < 0) {
            d.ignore_slices++;
        }
    }

    return false;
}

float get_threshold(void)
{
    return s_threshold;
}

void set_threshold(float th)
{
    if (th > 0.05f && th < 1.0f) {
        s_threshold = th;
    }
}

bool get_cooldown_status(uint32_t *out_remaining_ms)
{
    int64_t now_ms = esp_timer_get_time() / 1000;
    int64_t elapsed = now_ms - s_last_detection_time_ms;
    if (elapsed < (int64_t)s_cooldown_ms && s_last_detection_time_ms > 0) {
        if (out_remaining_ms) {
            *out_remaining_ms = (uint32_t)((int64_t)s_cooldown_ms - elapsed);
        }
        return true;
    }
    if (out_remaining_ms) {
        *out_remaining_ms = 0;
    }
    return false;
}

} // namespace detector
} // namespace awe
