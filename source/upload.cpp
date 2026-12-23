#include "upload.hpp"
#include "lodepng.h"
#include <cstdio>
#include <cstring>

namespace upload {
using graphics::internal::context;

namespace {
// Один временный буфер и одна короткая запись команд на загрузку ресурса.
struct Transfer {
    VkBuffer staging{};
    VmaAllocation memory{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};

    bool begin(const void* data, VkDeviceSize size) {
        VkBufferCreateInfo buffer{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer.size = size;
        buffer.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VmaAllocationCreateInfo host{};
        host.usage = VMA_MEMORY_USAGE_AUTO;
        host.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                     VMA_ALLOCATION_CREATE_MAPPED_BIT;
        VmaAllocationInfo allocation{};
        if (vmaCreateBuffer(context.allocator, &buffer, &host, &staging, &memory,
                            &allocation) != VK_SUCCESS) return false;
        std::memcpy(allocation.pMappedData, data, size);
        if (vmaFlushAllocation(context.allocator, memory, 0, size) != VK_SUCCESS) return false;

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = context.graphics_queue_index;
        if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        info.commandPool = pool;
        info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        info.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(context.device, &info, &cmd) != VK_SUCCESS) return false;
        VkCommandBufferBeginInfo beginInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS;
    }

    bool finish() {
        if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return false;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        if (vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) != VK_SUCCESS) return false;
        return vkQueueWaitIdle(context.graphics_queue) == VK_SUCCESS;
    }

    ~Transfer() {
        if (pool) vkDestroyCommandPool(context.device, pool, nullptr);
        if (staging) vmaDestroyBuffer(context.allocator, staging, memory);
    }
};
}

bool geometry(const void* data, VkDeviceSize size, VkBufferUsageFlagBits usage,
              VkBuffer& buffer, VmaAllocation& memory) {
    Transfer transfer;
    if (!transfer.begin(data, size)) return false;
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo gpu{};
    gpu.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    gpu.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateBuffer(context.allocator, &info, &gpu, &buffer, &memory, nullptr) != VK_SUCCESS) return false;

    const VkBufferCopy copy{0, 0, size};
    vkCmdCopyBuffer(transfer.cmd, transfer.staging, buffer, 1, &copy);
    VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = usage == VK_BUFFER_USAGE_VERTEX_BUFFER_BIT ?
        VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT : VK_ACCESS_INDEX_READ_BIT;
    vkCmdPipelineBarrier(transfer.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                         0, 1, &ready, 0, nullptr, 0, nullptr);
    return transfer.finish();
}

bool texture(const char* path, VkFormat format, Texture& result) {
    std::vector<unsigned char> pixels;
    unsigned width{}, height{};
    unsigned error = lodepng::decode(pixels, width, height, path);
    if (error) {
        std::fprintf(stderr, "%s: %s\n", path, lodepng_error_text(error));
        return false;
    }
    Transfer transfer;
    if (!transfer.begin(pixels.data(), pixels.size())) return false;
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = format;
    image.extent = {width, height, 1};
    image.mipLevels = image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VmaAllocationCreateInfo gpu{};
    gpu.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    gpu.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (vmaCreateImage(context.allocator, &image, &gpu, &result.image, &result.memory, nullptr) != VK_SUCCESS) return false;

    // Сначала разрешаем запись копированием. После копирования изображение читает шейдер.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = result.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(transfer.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = image.extent;
    vkCmdCopyBufferToImage(transfer.cmd, transfer.staging, result.image, barrier.newLayout, 1, &copy);

    barrier.oldLayout = barrier.newLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(transfer.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
    if (!transfer.finish()) return false;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = result.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = barrier.subresourceRange;
    return vkCreateImageView(context.device, &view, nullptr, &result.view) == VK_SUCCESS;
}

void destroy(Texture& texture) {
    if (texture.view) vkDestroyImageView(context.device, texture.view, nullptr);
    if (texture.image) vmaDestroyImage(context.allocator, texture.image, texture.memory);
}
}
