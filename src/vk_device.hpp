#pragma once
// Vulkan device choice shared by the motion denoiser and the text encoder.
// Laptops often list the integrated GPU first (e.g. "0 = Intel(R) Graphics, 1 = NVIDIA GeForce RTX 5060 Laptop GPU"),
// so always taking device 0 ran Kimodo on the iGPU. Order: KIMODO_VK_DEVICE=<index> if set and valid, else the first
// dedicated GPU, else device 0.
#include <cstdio>
#include <cstdlib>
#include "ggml-backend.h"
#include "ggml-vulkan.h"

namespace kimodo::detail {
inline int pick_vulkan_device() {
    static const int chosen = [] {
        const int count = ggml_backend_vk_get_device_count();
        int pick = 0;
        const char *forced = std::getenv("KIMODO_VK_DEVICE");
        if (forced && *forced) {
            const int index = std::atoi(forced);
            if (index >= 0 && index < count) pick = index;
            else std::fprintf(stderr, "kimodo: KIMODO_VK_DEVICE=%s is out of range (0..%d), using auto\n", forced, count - 1), forced = nullptr;
        }
        ggml_backend_reg_t reg = ggml_backend_vk_reg();
        if (!(forced && *forced) && reg) {
            for (size_t i = 0; i < ggml_backend_reg_dev_count(reg) && static_cast<int>(i) < count; ++i) {
                if (ggml_backend_dev_type(ggml_backend_reg_dev_get(reg, i)) == GGML_BACKEND_DEVICE_TYPE_GPU) { pick = static_cast<int>(i); break; }
            }
        }
        if (reg && pick < static_cast<int>(ggml_backend_reg_dev_count(reg)))
            std::fprintf(stderr, "kimodo: using Vulkan device %d (%s)\n", pick, ggml_backend_dev_description(ggml_backend_reg_dev_get(reg, pick)));
        return pick;
    }();
    return chosen;
}
}  // namespace kimodo::detail
