#pragma once
#include "graphics_internal.hpp"

namespace upload {
struct Texture {
    VkImage image{};
    VmaAllocation memory{};
    VkImageView view{};
};

bool geometry(const void* data, VkDeviceSize size, VkBufferUsageFlagBits usage,
              VkBuffer& buffer, VmaAllocation& memory);
bool texture(const char* path, VkFormat format, Texture& result);
void destroy(Texture& texture);
}
