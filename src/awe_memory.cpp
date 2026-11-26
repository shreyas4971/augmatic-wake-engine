#include "awe_config.h"
#include <stdint.h>
#include <stddef.h>
#include "esp_log.h"
#include "esp_heap_caps.h"

static const char *TAG = "AWE_MEM";

// Fixed arena sizes per model engine:
// 36 KB Tensor Arena + 2 KB Variable Arena per active streaming model instance
constexpr size_t AWE_TENSOR_ARENA_SIZE   = 36 * 1024; // 36 KB
constexpr size_t AWE_VARIABLE_ARENA_SIZE = 2 * 1024;  // 2 KB

namespace awe {
namespace memory {

// Slot 0 (e.g. Augtech or primary)
static uint8_t *s_tensor_arena_0 = nullptr;
static uint8_t *s_variable_arena_0 = nullptr;

// Slot 1 (e.g. WittelB for Dual mode)
static uint8_t *s_tensor_arena_1 = nullptr;
static uint8_t *s_variable_arena_1 = nullptr;

static bool s_allocated = false;

esp_err_t allocate_arenas(void)
{
    if (s_allocated) {
        return ESP_OK;
    }

    ESP_LOGI(TAG, "Allocating deterministic fixed memory arenas (Strict Zero Runtime Heap Policy)...");

    // Slot 0: Tensor Arena (36 KB) in PSRAM
    s_tensor_arena_0 = (uint8_t *)heap_caps_malloc(AWE_TENSOR_ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_tensor_arena_0) {
        ESP_LOGE(TAG, "Failed to allocate Slot 0 Tensor Arena in PSRAM");
        return ESP_ERR_NO_MEM;
    }

    // Slot 0: Variable Arena (2 KB) in PSRAM / Internal
    s_variable_arena_0 = (uint8_t *)heap_caps_malloc(AWE_VARIABLE_ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_variable_arena_0) {
        s_variable_arena_0 = (uint8_t *)heap_caps_malloc(AWE_VARIABLE_ARENA_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (!s_variable_arena_0) {
        ESP_LOGE(TAG, "Failed to allocate Slot 0 Variable Arena");
        return ESP_ERR_NO_MEM;
    }

    // Slot 1: Tensor Arena (36 KB) in PSRAM for Dual Mode
    s_tensor_arena_1 = (uint8_t *)heap_caps_malloc(AWE_TENSOR_ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_tensor_arena_1) {
        ESP_LOGE(TAG, "Failed to allocate Slot 1 Tensor Arena in PSRAM");
        return ESP_ERR_NO_MEM;
    }

    // Slot 1: Variable Arena (2 KB) in PSRAM / Internal
    s_variable_arena_1 = (uint8_t *)heap_caps_malloc(AWE_VARIABLE_ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!s_variable_arena_1) {
        s_variable_arena_1 = (uint8_t *)heap_caps_malloc(AWE_VARIABLE_ARENA_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    }
    if (!s_variable_arena_1) {
        ESP_LOGE(TAG, "Failed to allocate Slot 1 Variable Arena");
        return ESP_ERR_NO_MEM;
    }

    s_allocated = true;
    ESP_LOGI(TAG, "All Arenas Pre-Allocated at Boot (Dual Capability Ready):");
    ESP_LOGI(TAG, "  Slot 0: TensorArena=%p (36 KB), VarArena=%p (2 KB)", s_tensor_arena_0, s_variable_arena_0);
    ESP_LOGI(TAG, "  Slot 1: TensorArena=%p (36 KB), VarArena=%p (2 KB)", s_tensor_arena_1, s_variable_arena_1);
    ESP_LOGI(TAG, "  Total Static Footprint in PSRAM: ~76 KB");

    return ESP_OK;
}

uint8_t *get_tensor_arena(int slot, size_t *out_size)
{
    if (out_size) *out_size = AWE_TENSOR_ARENA_SIZE;
    return (slot == 1) ? s_tensor_arena_1 : s_tensor_arena_0;
}

uint8_t *get_variable_arena(int slot, size_t *out_size)
{
    if (out_size) *out_size = AWE_VARIABLE_ARENA_SIZE;
    return (slot == 1) ? s_variable_arena_1 : s_variable_arena_0;
}

} // namespace memory
} // namespace awe
