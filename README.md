# Augmatic Wake Engine (AWE)

Augmatic Wake Engine (AWE) is an offline, deterministic, multi-model streaming wake-word engine designed for ESP32-S3. It executes dual-model wake-word inference with strict zero-runtime-heap allocation, utilizing TensorFlow Lite for Microcontrollers (TFLM) and an optimized 40-channel log-mel PCAN acoustic frontend.

---

## 1. Features
- **Offline & Low Latency:** Continuous local wake-word inference (~12-15 ms latency per 30 ms stride on ESP32-S3).
- **Dual-Model Support:** Concurrently evaluates built-in models:
  - `"Hey Augtech"`
  - `"Hey WittelB"`
  - Or runs in single-model mode (`AWE_MODEL_AUGTECH` or `AWE_MODEL_WITTELB`).
- **Deterministic Memory:** Pre-allocates fixed arenas at boot; guarantees **zero dynamic heap allocations** during streaming audio ingestion.
- **Hardware-Agnostic Core:** Accepts standard 16 kHz 16-bit mono signed PCM from any source (I2S, PDM, ADC, or DMA buffers). Completely decoupled from GPIO, display, and microphone peripherals.
- **Flexible Event Dispatching:** Supports both asynchronous callback notification and synchronous polling.

---

## 2. Requirements & ESP-IDF Configuration

### Hardware
- **Target:** ESP32-S3
- **PSRAM:** Octal or Quad SPI PSRAM enabled in project configuration.

### ESP-IDF Prerequisites
- ESP-IDF v5.0 or later (tested on v6.0.2).
- Automatic transitive dependencies handled by IDF Component Manager:
  - `espressif/esp-tflite-micro` (`^1.4.2`)
  - `esphome/esp-micro-speech-features` (`^1.2.3`)

### Required `sdkconfig` Settings
In your project's `sdkconfig.defaults`:
```ini
CONFIG_IDF_TARGET="esp32s3"
CONFIG_SPIRAM=y
CONFIG_SPIRAM_MODE_OCT=y       # Or CONFIG_SPIRAM_MODE_QUAD depending on module
CONFIG_SPIRAM_SPEED_80M=y
```

---

## 3. Memory Architecture

AWE allocates its execution arenas dynamically once during `awe_init()`:
- **Slot 0 (Primary / Augtech):** 36 KB Tensor Arena + 2 KB Variable Arena.
- **Slot 1 (Secondary / WittelB):** 36 KB Tensor Arena + 2 KB Variable Arena.
- **Total Dynamic Footprint Allocated:** **76 KB** across both slots.
  - Tensor arenas (72 KB) strictly require PSRAM (`MALLOC_CAP_SPIRAM`).
  - Variable arenas (4 KB) attempt PSRAM first and safely fall back to internal SRAM (`MALLOC_CAP_INTERNAL`) if PSRAM is constrained.
- **Strict Zero-Heap Invariant:** Once initialized, `awe_process_audio()` executes without calling `malloc()`, `free()`, or `new`.

---

## 4. Audio Input Contract
- **Sampling Rate:** 16,000 Hz (16 kHz).
- **Channels:** 1 (Mono).
- **Data Format:** Signed 16-bit PCM (`int16_t`).
- **Chunk Size:** Arbitrary (e.g., 256, 512, or 1024 samples). The internal acoustic frontend buffers samples into 30 ms windows (480 samples) stepped every 10 ms (160 samples), triggering inference every 3 slices (30 ms stride).

---

## 5. Quick Integration Example

### 1. Add Component
Add `augmatic_wake_engine` to your project's `components/` directory (or as a Git submodule).

In your `main/CMakeLists.txt`:
```cmake
idf_component_register(
    SRCS "app_main.c"
    INCLUDE_DIRS "."
    REQUIRES augmatic_wake_engine esp_timer esp_psram
)
```

### 2. Application Code
```c
#include "esp_log.h"
#include "awe.h"
#include "awe_config.h"

static const char *TAG = "APP";

/* Optional asynchronous detection callback */
static void on_wake_detected(const char *phrase, float score, void *user_ctx)
{
    ESP_LOGI(TAG, "Wake word triggered: phrase='%s', score=%.3f", phrase, score);
    // Execute application action (e.g., flash LED, wake display, trigger voice pipeline)
}

void app_main(void)
{
    // 1. Configure engine
    awe_config_t cfg = {
        .model_mode = AWE_MODEL_DUAL,       // AWE_MODEL_AUGTECH, AWE_MODEL_WITTELB, or AWE_MODEL_DUAL
        .detection_threshold = 0.92f,       // Probability cutoff [0.80 - 0.98]
        .sliding_window_len = 5,           // 5 frames = 50 ms temporal smoothing window
        .cooldown_ms = 1500,               // 1.5s debounce period
        .callback = on_wake_detected,      // Optional callback, can be NULL
        .user_ctx = NULL,
    };

    // 2. Initialize and start engine
    ESP_ERROR_CHECK(awe_init(&cfg));
    ESP_ERROR_CHECK(awe_start());

    // 3. Audio capture loop (e.g., reading from I2S PDM microphone)
    int16_t pcm_buffer[256];
    while (1) {
        size_t samples_read = read_mic_pcm(pcm_buffer, 256);
        if (samples_read > 0) {
            // Feed PCM into engine
            awe_process_audio(pcm_buffer, samples_read);

            // Alternatively, poll synchronously:
            const char *detected_phrase = NULL;
            if (awe_wake_detected(&detected_phrase)) {
                ESP_LOGI(TAG, "Polled wake detection: %s", detected_phrase);
            }
        }
    }
}
```

---

## 6. Public API Reference

| Function | Description |
| :--- | :--- |
| `esp_err_t awe_init(const awe_config_t *config)` | Pre-allocates arenas, initializes TFLM interpreters and frontend. |
| `esp_err_t awe_start(void)` | Starts listening state. |
| `esp_err_t awe_stop(void)` | Pauses listening state. |
| `void awe_reset(void)` | Resets frontend history, sliding windows, and cooldown timers. |
| `esp_err_t awe_process_audio(const int16_t *pcm, size_t sample_count)` | Ingests 16 kHz mono PCM and executes inference at 30 ms stride. Zero heap. |
| `bool awe_wake_detected(const char **out_detected_phrase)` | Synchronous polling check; returns `true` and clears trigger flag if detected. |
| `void awe_get_stats(awe_stats_t *stats)` | Retrieves real-time latency, raw/smoothed scores, and detection counts. |
| `void awe_reset_peaks(void)` | Resets peak score diagnostic tracking. |
| `esp_err_t awe_set_threshold(float threshold)` | Dynamically adjusts detection threshold at runtime. |
