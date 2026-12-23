#include <type_traits>
#include "upload.hpp"
#include "application.hpp"
#include <imgui.h>
#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <cstdio>
#include <cstring>
#include <cmath>
#include <fstream>
#include <vector>

namespace {

struct Vec3 { float x, y, z; };

struct Mat4 {
    float m[16];

    static Mat4 identity() {
        Mat4 r{};
        r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
        return r;
    }

    static Mat4 translate(Vec3 v) {
        Mat4 r = identity();
        r.m[12] = v.x;
        r.m[13] = v.y;
        r.m[14] = v.z;
        return r;
    }

    static Mat4 scale(Vec3 v) {
        Mat4 r = identity();
        r.m[0] = v.x;
        r.m[5] = v.y;
        r.m[10] = v.z;
        return r;
    }

    static Mat4 rotateX(float a) {
        Mat4 r = identity();
        r.m[5] = cosf(a);
        r.m[6] = sinf(a);
        r.m[9] = -sinf(a);
        r.m[10] = cosf(a);
        return r;
    }

    static Mat4 rotateZ(float a) {
        Mat4 r = identity();
        r.m[0] = cosf(a);
        r.m[1] = sinf(a);
        r.m[4] = -sinf(a);
        r.m[5] = cosf(a);
        return r;
    }

    static Mat4 rotateY(float a) {
        Mat4 r = identity();
        r.m[0] = cosf(a);
        r.m[2] = -sinf(a);
        r.m[8] = sinf(a);
        r.m[10] = cosf(a);
        return r;
    }

    static Mat4 perspective(float fov, float aspect, float near, float far) {
        float tanHalf = tanf(fov * 0.5f);
        Mat4 r{};
        r.m[0] = 1.0f / (aspect * tanHalf);
        r.m[5] = 1.0f / tanHalf;
        r.m[10] = far / (far - near);
        r.m[11] = 1.0f;
        r.m[14] = -far * near / (far - near);
        return r;
    }

    static Mat4 orthographic(float left, float right, float bottom, float top, float near, float far) {
        Mat4 r{};
        r.m[0]  = 2.0f / (right - left);
        r.m[5]  = 2.0f / (top - bottom);
        r.m[10] = 1.0f / (far - near);
        r.m[12] = -(right + left) / (right - left);
        r.m[13] = -(top + bottom) / (top - bottom);
        r.m[14] = -near / (far - near);
        r.m[15] = 1.0f;
        return r;
    }

    static Mat4 inverseAffine(const Mat4& m) {
        Mat4 r{};
        r.m[0] = m.m[0];  r.m[4] = m.m[1];  r.m[8]  = m.m[2];
        r.m[1] = m.m[4];  r.m[5] = m.m[5];  r.m[9]  = m.m[6];
        r.m[2] = m.m[8];  r.m[6] = m.m[9];  r.m[10] = m.m[10];

        float tx = m.m[12], ty = m.m[13], tz = m.m[14];
        r.m[12] = -(r.m[0] * tx + r.m[4] * ty + r.m[8]  * tz);
        r.m[13] = -(r.m[1] * tx + r.m[5] * ty + r.m[9]  * tz);
        r.m[14] = -(r.m[2] * tx + r.m[6] * ty + r.m[10] * tz);

        r.m[3] = 0.0f; r.m[7] = 0.0f; r.m[11] = 0.0f;
        r.m[15] = 1.0f;
        return r;
    }
};

struct Vertex {
    float position[3];
    float normal[3];
    float uv[2];
};

struct SceneUniforms {
    float view_projection[4][4];
    float shadow_projection[4][4];
    float camera_position[4];
    float light_direction[4];
    float light_color[4];
    float ambient[4];
    int point_light_count;
    int spot_light_count;
    int _pad5;
    int _pad6;
};

struct ModelUniforms {
    float model[4][4];
    float albedo[3];
    float _pad1;
    float specular[3];
    float shininess;
};

constexpr int MAX_LIGHTS = 16;

struct PointLight {
    float position[4];
    float color[4];
};

struct SpotLight {
    float position[4];
    float color[4];
    float direction[4];
    float inner_angle;
    float outer_angle;
    float range;
    float _pad;
};

// Лекция 8. Солнце рисует глубину в одну квадратную текстуру.
constexpr uint32_t shadowSize = 4096;
struct ShadowMap {
    upload::Texture depth{};
    VkFormat format{};
    VkSampler sampler{};
    VkShaderModule vertexShader{};
    VkPipeline pipeline{};
    VkPipelineLayout pipelineLayout{};
    VkDescriptorSetLayout setLayout{};
    VkDescriptorSet sceneSet{};
    VkBuffer uniforms{};
    VmaAllocation allocation{};
    Mat4* mapped{};
} shadow;

enum ShadowView { LitScene, VisibilityMask, NoShadows };
int shadowView = LitScene;
bool demoBias = false;
bool showCoverage = false;
bool editingCoverage = false;
float coverage = 12.0f;
float depthBias = 1.25f;
float slopeBias = 1.0f;

VkPipeline vk_pipeline = VK_NULL_HANDLE;
VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;

VkBuffer vk_vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vk_vertex_buffer_allocation = VK_NULL_HANDLE;


VkBuffer vk_index_buffer = VK_NULL_HANDLE;
VmaAllocation vk_index_buffer_allocation = VK_NULL_HANDLE;

VkBuffer vk_uniform_buffer_scene = VK_NULL_HANDLE;
VmaAllocation vk_uniform_buffer_scene_allocation = VK_NULL_HANDLE;
SceneUniforms* vk_uniform_buffer_scene_memory = nullptr;

VkBuffer vk_uniform_buffer_model = VK_NULL_HANDLE;
VmaAllocation vk_uniform_buffer_model_allocation = VK_NULL_HANDLE;
unsigned char* vk_uniform_buffer_model_memory = nullptr;

VkBuffer vk_buffer_point_lights = VK_NULL_HANDLE;
VmaAllocation vk_buffer_point_lights_allocation = VK_NULL_HANDLE;
PointLight* vk_buffer_point_lights_memory = nullptr;

VkBuffer vk_buffer_spot_lights = VK_NULL_HANDLE;
VmaAllocation vk_buffer_spot_lights_allocation = VK_NULL_HANDLE;
SpotLight* vk_buffer_spot_lights_memory = nullptr;

VkDescriptorSetLayout vk_descriptor_set_layout_scene = VK_NULL_HANDLE;
VkDescriptorSetLayout vk_descriptor_set_layout_model = VK_NULL_HANDLE;
VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet vk_descriptor_set_scene = VK_NULL_HANDLE;
constexpr int octahedronCount = 2;
constexpr int floorIndex = octahedronCount;
constexpr int modelCount = octahedronCount + 1;
constexpr int materialCount = 6;
const char* materialNames[materialCount] = { "Oak", "Slate", "Iron", "Crystal", "Magma", "Pig" };
int selectedMaterial[modelCount] = { 0, 5, 2 };
VkDescriptorSet materialSets[materialCount]{};
VkDeviceSize modelStride{};
bool animatedTexture[modelCount]{};
float textureTime[modelCount]{};
struct SampleOptions {
    int enabled;
    float time;
    int drawCoverage;
    float amplitude;
    int shadowMode;
};
float waveAmplitude = 0.035f;
float textureSpeed = 1.0f;
static_assert(sizeof(SampleOptions) == 20);
static_assert(sizeof(ModelUniforms) == 96);

// В каждой строке материала три изображения: основной цвет, блик и свечение.
enum MapIndex { Oak, Slate, Iron, Crystal, Magma, Pig, IronSpec, CrystalSpec, CrystalGlow, MagmaGlow, Black, MapCount };
const MapIndex materialMaps[materialCount][3] = {
    {Oak, Black, Black}, {Slate, Black, Black}, {Iron, IronSpec, Black},
    {Crystal, CrystalSpec, CrystalGlow}, {Magma, Black, MagmaGlow}, {Pig, Black, Black}
};
upload::Texture maps[MapCount]{};
VkSampler textureSampler{};

bool loadMaterials() {
    const char* paths[MapCount] = {
        "textures/oak.png",
        "textures/slate.png",
        "textures/iron.png",
        "textures/crystal.png",
        "textures/magma.png",
        "textures/pig.png",
        "textures/iron-spec.png",
        "textures/crystal-spec.png",
        "textures/crystal-glow.png",
        "textures/magma-glow.png",
        "textures/black.png",
    };
    for (int i = 0; i < MapCount; ++i) {
        const VkFormat format = (i <= Pig || i == CrystalGlow || i == MagmaGlow) ?
            VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
        if (!upload::texture(paths[i], format, maps[i])) return false;
    }
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_NEAREST;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    return vkCreateSampler(graphics::internal::context.device, &info, nullptr, &textureSampler) == VK_SUCCESS;
}

VkShaderModule vk_vertex_shader = VK_NULL_HANDLE;
VkShaderModule vk_fragment_shader = VK_NULL_HANDLE;

constexpr uint32_t octahedronIndices = 24;

float pos_x = 0.0f, pos_y = 0.0f, pos_z = 0.0f;
float rot_x = 0.0f, rot_y = 0.0f, rot_z = 0.0f;
float scale_x = 1.0f, scale_y = 1.0f, scale_z = 1.0f;

bool use_perspective = true;
float fov_degrees = 45.0f;

float light_dir_x = 0.75f, light_dir_y = -1.0f, light_dir_z = 0.45f;
float light_color[3] = { 1.0f, 1.0f, 1.0f };
float light_intensity = 1.0f;
float ambient[3] = { 0.15f, 0.15f, 0.2f };

float albedo[3] = { 1.0f, 1.0f, 1.0f };
float specular[3] = { 1.0f, 1.0f, 1.0f };
float shininess = 32.0f;

PointLight point_lights[MAX_LIGHTS] = {};
int point_light_count = 0;

SpotLight spot_lights[MAX_LIGHTS] = {};
int spot_light_count = 0;

bool animating = false;
float anim_speed = 1.0f;
float anim_radius = 2.0f;
float anim_time = 0.0f;
double last_time = 0.0;
int anim_mode = 0;

float cam_x = -0.55f, cam_y = 3.2f, cam_z = -6.5f;
float cam_yaw = 0.0f;
float cam_pitch = 0.51f;

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k * 4 + row] * b.m[col * 4 + k];
            }
            r.m[col * 4 + row] = sum;
        }
    }
    return r;
}

static Vec3 normalized(Vec3 v) {
    const float length = sqrtf(v.x*v.x + v.y*v.y + v.z*v.z);
    if (length < 0.0001f) return {0, -1, 0};
    return {v.x / length, v.y / length, v.z / length};
}

static Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}

// Как и камера лабы 3, солнце смотрит вдоль локальной оси +Z.
static Mat4 lookAt(Vec3 eye, Vec3 target) {
    const Vec3 forward = normalized({target.x-eye.x, target.y-eye.y, target.z-eye.z});
    const Vec3 up = fabsf(forward.y) > 0.999f ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
    const Vec3 right = normalized(cross(up, forward));
    const Vec3 vertical = cross(forward, right);
    const Mat4 world = {{
        right.x, right.y, right.z, 0,
        vertical.x, vertical.y, vertical.z, 0,
        forward.x, forward.y, forward.z, 0,
        eye.x, eye.y, eye.z, 1
    }};
    return Mat4::inverseAffine(world);
}

bool generateGeometry() {
    Vec3 positions[6] = {
        { +1.0f,  0.0f,  0.0f },
        { -1.0f,  0.0f,  0.0f },
        {  0.0f, +1.0f,  0.0f },
        {  0.0f, -1.0f,  0.0f },
        {  0.0f,  0.0f, +1.0f },
        {  0.0f,  0.0f, -1.0f },
    };

    const int faces[8][3] = {
        {2, 0, 4}, {2, 4, 1}, {2, 1, 5}, {2, 5, 0},
        {3, 0, 5}, {3, 5, 1}, {3, 1, 4}, {3, 4, 0},
    };

    Vertex verts[octahedronIndices + 4]{};
    uint32_t indices[octahedronIndices + 6]{};

    for (int f = 0; f < 8; ++f) {
        Vec3 a = positions[faces[f][0]];
        Vec3 b = positions[faces[f][1]];
        Vec3 c = positions[faces[f][2]];

        float nx = a.x + b.x + c.x;
        float ny = a.y + b.y + c.y;
        float nz = a.z + b.z + c.z;
        float len = sqrtf(nx * nx + ny * ny + nz * nz);
        nx /= len; ny /= len; nz /= len;

        for (int k = 0; k < 3; ++k) {
            int idx = f * 3 + k;
            Vec3 p = positions[faces[f][k]];
            verts[idx].position[0] = p.x;
            verts[idx].position[1] = p.y;
            verts[idx].position[2] = p.z;
            verts[idx].normal[0] = nx;
            verts[idx].normal[1] = ny;
            verts[idx].normal[2] = nz;
            const float faceUV[3][2] = {{0.5f, 0}, {0, 1}, {1, 1}};
            memcpy(verts[idx].uv, faceUV[k], sizeof(verts[idx].uv));
            indices[idx] = idx;
        }
    }

    // Пол занимает последние четыре вершины и две тройки индексов.
    Vertex* floor = verts + octahedronIndices;
    floor[0] = {{-6, 0, -6}, {0, 1, 0}, {0, 0}};
    floor[1] = {{-6, 0,  6}, {0, 1, 0}, {0, 8}};
    floor[2] = {{ 6, 0,  6}, {0, 1, 0}, {8, 8}};
    floor[3] = {{ 6, 0, -6}, {0, 1, 0}, {8, 0}};
    const uint32_t floorIndices[] = {0, 1, 2, 0, 2, 3};
    for (int i = 0; i < 6; ++i)
        indices[octahedronIndices + i] = octahedronIndices + floorIndices[i];

    return upload::geometry(verts, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                            vk_vertex_buffer, vk_vertex_buffer_allocation) &&
           upload::geometry(indices, sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                            vk_index_buffer, vk_index_buffer_allocation);
}

VkShaderModule loadShaderModule(const char path[]) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() <= 0 || static_cast<size_t>(file.tellg()) % 4 != 0) return VK_NULL_HANDLE;
    const size_t size = file.tellg();
    std::vector<uint32_t> buffer(size / sizeof(uint32_t));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(buffer.data()), size);
    file.close();

    const VkShaderModuleCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = buffer.data(),
    };

    VkShaderModule result = VK_NULL_HANDLE;
    if (vkCreateShaderModule(graphics::internal::context.device,
                             &info, nullptr, &result) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return result;
}

bool createShadowMap() {
    auto& ctx = graphics::internal::context;
    const VkFormat candidates[] = {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM};
    const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (VkFormat format : candidates) {
        VkFormatProperties props{};
        vkGetPhysicalDeviceFormatProperties(ctx.physical_device, format, &props);
        if ((props.optimalTilingFeatures & required) == required) {
            shadow.format = format;
            break;
        }
    }
    if (shadow.format == VK_FORMAT_UNDEFINED) return false;

    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = shadow.format;
    image.extent = {shadowSize, shadowSize, 1};
    image.mipLevels = 1;
    image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(ctx.allocator, &image, &memory, &shadow.depth.image,
                       &shadow.depth.memory, nullptr) != VK_SUCCESS) return false;

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = shadow.depth.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = shadow.format;
    view.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    if (vkCreateImageView(ctx.device, &view, nullptr, &shadow.depth.view) != VK_SUCCESS) return false;

    VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
    sampler.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.addressModeU = sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    sampler.compareEnable = VK_TRUE;
    sampler.compareOp = VK_COMPARE_OP_LESS;
    return vkCreateSampler(ctx.device, &sampler, nullptr, &shadow.sampler) == VK_SUCCESS;
}

bool createPipelineLayout() {
    const VkDescriptorSetLayout shadowLayouts[] = {shadow.setLayout, vk_descriptor_set_layout_model};
    VkPipelineLayoutCreateInfo depthInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    depthInfo.setLayoutCount = 2;
    depthInfo.pSetLayouts = shadowLayouts;
    if (vkCreatePipelineLayout(graphics::internal::context.device, &depthInfo, nullptr,
                               &shadow.pipelineLayout) != VK_SUCCESS) return false;

    const VkDescriptorSetLayout layouts[] = {
        vk_descriptor_set_layout_scene,
        vk_descriptor_set_layout_model,
    };
    const VkPushConstantRange effectRange{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(SampleOptions)};
    const VkPipelineLayoutCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 2,
        .pSetLayouts = layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &effectRange,
    };
    if (vkCreatePipelineLayout(graphics::internal::context.device,
                               &info, nullptr,
                               &vk_pipeline_layout) != VK_SUCCESS) {
        fprintf(stderr, "Failed to create pipeline layout\n");
        return false;
    }
    return true;
}

bool createDescriptorSetLayouts() {
    const VkDescriptorSetLayoutBinding sun{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                                           VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo depthInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    depthInfo.bindingCount = 1;
    depthInfo.pBindings = &sun;
    if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &depthInfo,
                                    nullptr, &shadow.setLayout) != VK_SUCCESS) return false;

    {
        const VkDescriptorSetLayoutBinding bindings[] = {
            {
                .binding = 0,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            },
            {
                .binding = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            },
            {
                .binding = 2,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .descriptorCount = 1,
                .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
            },
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        };
        const VkDescriptorSetLayoutCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 4,
            .pBindings = bindings,
        };
        if (vkCreateDescriptorSetLayout(graphics::internal::context.device,
                                        &info, nullptr,
                                        &vk_descriptor_set_layout_scene) != VK_SUCCESS) {
            fprintf(stderr, "Failed to create scene descriptor set layout\n");
            return false;
        }
    }

    {
        VkDescriptorSetLayoutBinding bindings[4]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
                       VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        for (uint32_t slot = 1; slot <= 3; ++slot) {
            bindings[slot] = {slot, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                              VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
        }
        const VkDescriptorSetLayoutCreateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 4,
            .pBindings = bindings,
        };
        if (vkCreateDescriptorSetLayout(graphics::internal::context.device,
                                        &info, nullptr,
                                        &vk_descriptor_set_layout_model) != VK_SUCCESS) {
            fprintf(stderr, "Failed to create model descriptor set layout\n");
            return false;
        }
    }

    return true;
}

bool createPipelines() {
    shadow.vertexShader = loadShaderModule("shaders/shadowmapping.vert.spv");
    vk_vertex_shader = loadShaderModule("shaders/octahedron.vert.spv");
    vk_fragment_shader = loadShaderModule("shaders/octahedron.frag.spv");
    if (!shadow.vertexShader || vk_vertex_shader == VK_NULL_HANDLE || vk_fragment_shader == VK_NULL_HANDLE) {
        fprintf(stderr, "Failed to load shaders\n");
        return false;
    }

    VkPipelineShaderStageCreateInfo shader_stages[] = {
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vk_vertex_shader,
            .pName = "main",
        },
        {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = vk_fragment_shader,
            .pName = "main",
        },
    };

    const VkVertexInputBindingDescription vertex_bindings[] = {
        {
            .binding = 0,
            .stride = sizeof(Vertex),
            .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
        },
    };

    const VkVertexInputAttributeDescription vertex_attributes[] = {
        {
            .location = 0,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, position),
        },
        {
            .location = 1,
            .binding = 0,
            .format = VK_FORMAT_R32G32B32_SFLOAT,
            .offset = offsetof(Vertex, normal),
        },
        {
            .location = 2,
            .binding = 0,
            .format = VK_FORMAT_R32G32_SFLOAT,
            .offset = offsetof(Vertex, uv),
        },
    };

    VkPipelineVertexInputStateCreateInfo vertex_input_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = vertex_bindings,
        .vertexAttributeDescriptionCount = 3,
        .pVertexAttributeDescriptions = vertex_attributes,
    };

    const VkPipelineInputAssemblyStateCreateInfo input_assembly_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };

    const VkPipelineViewportStateCreateInfo viewport_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1,
        .scissorCount = 1,
    };

    VkPipelineRasterizationStateCreateInfo rasterization_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };

    const VkPipelineMultisampleStateCreateInfo multisample_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };

    const VkPipelineDepthStencilStateCreateInfo depth_stencil_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
    };

    const VkPipelineColorBlendAttachmentState color_blend_attachment = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };

    VkPipelineColorBlendStateCreateInfo color_blend_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &color_blend_attachment,
    };

    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS,
    };

    VkPipelineDynamicStateCreateInfo dynamic_state = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = 2,
        .pDynamicStates = dynamic_states,
    };

    VkGraphicsPipelineCreateInfo pipeline_info = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = shader_stages,
        .pVertexInputState = &vertex_input_state,
        .pInputAssemblyState = &input_assembly_state,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization_state,
        .pMultisampleState = &multisample_state,
        .pDepthStencilState = &depth_stencil_state,
        .pColorBlendState = &color_blend_state,
        .pDynamicState = &dynamic_state,
        .layout = vk_pipeline_layout,
        .renderPass = graphics::internal::context.render_pass,
        .subpass = 0,
    };

    if (vkCreateGraphicsPipelines(graphics::internal::context.device,
                                  VK_NULL_HANDLE,
                                  1, &pipeline_info,
                                  nullptr, &vk_pipeline) != VK_SUCCESS) {
        fprintf(stderr, "Failed to create graphics pipeline\n");
        return false;
    }

    // Второй конвейер читает только позицию. Цвет и фрагментный шейдер ему не нужны.
    VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    rendering.depthAttachmentFormat = shadow.format;
    pipeline_info.pNext = &rendering;
    pipeline_info.renderPass = VK_NULL_HANDLE;
    pipeline_info.layout = shadow.pipelineLayout;
    pipeline_info.stageCount = 1;
    shader_stages[0].module = shadow.vertexShader;
    vertex_input_state.vertexAttributeDescriptionCount = 1;
    rasterization_state.depthBiasEnable = VK_TRUE;
    dynamic_state.dynamicStateCount = 3;
    color_blend_state.attachmentCount = 0;
    color_blend_state.pAttachments = nullptr;
    return vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE,
                                     1, &pipeline_info, nullptr, &shadow.pipeline) == VK_SUCCESS;
}

bool createUniformBuffersAndSets() {
    auto& context = graphics::internal::context;
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context.physical_device, &properties);
    const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
    modelStride = ((sizeof(ModelUniforms) + alignment - 1) / alignment) * alignment;

    auto mappedBuffer = [&](VkDeviceSize bytes, VkBufferUsageFlags usage, VkBuffer& buffer,
                            VmaAllocation& memory, auto& pointer) {
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = usage;
        VmaAllocationCreateInfo host{};
        host.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        host.usage = VMA_MEMORY_USAGE_AUTO;
        VmaAllocationInfo result{};
        if (vmaCreateBuffer(context.allocator, &info, &host, &buffer, &memory, &result) != VK_SUCCESS) return false;
        using Pointer = std::remove_reference_t<decltype(pointer)>;
        pointer = static_cast<Pointer>(result.pMappedData);
        return true;
    };
    if (!mappedBuffer(sizeof(Mat4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, shadow.uniforms,
                      shadow.allocation, shadow.mapped) ||
        !mappedBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, vk_uniform_buffer_scene,
                      vk_uniform_buffer_scene_allocation, vk_uniform_buffer_scene_memory) ||
        !mappedBuffer(modelStride * modelCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, vk_uniform_buffer_model,
                      vk_uniform_buffer_model_allocation, vk_uniform_buffer_model_memory) ||
        !mappedBuffer(sizeof(PointLight) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk_buffer_point_lights,
                      vk_buffer_point_lights_allocation, vk_buffer_point_lights_memory) ||
        !mappedBuffer(sizeof(SpotLight) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, vk_buffer_spot_lights,
                      vk_buffer_spot_lights_allocation, vk_buffer_spot_lights_memory)) return false;

    const VkDescriptorPoolSize sizes[] = {
        { .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .descriptorCount = 2 },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2 },
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, materialCount},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * materialCount + 1},
    };
    const VkDescriptorPoolCreateInfo pool_info = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2 + materialCount,
        .poolSizeCount = 4,
        .pPoolSizes = sizes,
    };
    if (vkCreateDescriptorPool(graphics::internal::context.device,
                               &pool_info, nullptr,
                               &vk_descriptor_pool) != VK_SUCCESS) {
        fprintf(stderr, "Failed to create descriptor pool\n");
        return false;
    }

    {
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = vk_descriptor_pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &shadow.setLayout;
        if (vkAllocateDescriptorSets(context.device, &alloc, &shadow.sceneSet) != VK_SUCCESS) return false;
        const VkDescriptorBufferInfo matrix{shadow.uniforms, 0, sizeof(Mat4)};
        VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        write.dstSet = shadow.sceneSet;
        write.dstBinding = 0;
        write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        write.descriptorCount = 1;
        write.pBufferInfo = &matrix;
        vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
    }

    {
        const VkDescriptorSetAllocateInfo info = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = vk_descriptor_pool,
            .descriptorSetCount = 1,
            .pSetLayouts = &vk_descriptor_set_layout_scene,
        };
        if (vkAllocateDescriptorSets(graphics::internal::context.device,
                                     &info, &vk_descriptor_set_scene) != VK_SUCCESS) {
            fprintf(stderr, "Failed to allocate scene set\n");
            return false;
        }
        const VkDescriptorBufferInfo scene_info = {
            .buffer = vk_uniform_buffer_scene,
            .offset = 0,
            .range = sizeof(SceneUniforms),
        };
        const VkDescriptorBufferInfo point_info = {
            .buffer = vk_buffer_point_lights,
            .offset = 0,
            .range = sizeof(PointLight) * MAX_LIGHTS,
        };
        const VkDescriptorBufferInfo spot_info = {
            .buffer = vk_buffer_spot_lights,
            .offset = 0,
            .range = sizeof(SpotLight) * MAX_LIGHTS,
        };
        const VkDescriptorImageInfo depth{shadow.sampler, shadow.depth.view,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        const VkWriteDescriptorSet writes[] = {
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_descriptor_set_scene,
                .dstBinding = 0,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                .pBufferInfo = &scene_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_descriptor_set_scene,
                .dstBinding = 1,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &point_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_descriptor_set_scene,
                .dstBinding = 2,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                .pBufferInfo = &spot_info,
            },
            {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstSet = vk_descriptor_set_scene,
                .dstBinding = 3,
                .descriptorCount = 1,
                .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                .pImageInfo = &depth,
            },
        };
        vkUpdateDescriptorSets(graphics::internal::context.device, 4, writes, 0, nullptr);
    }

    for (int mat = 0; mat < materialCount; ++mat) {
        VkDescriptorSetAllocateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        info.descriptorPool = vk_descriptor_pool;
        info.descriptorSetCount = 1;
        info.pSetLayouts = &vk_descriptor_set_layout_model;
        if (vkAllocateDescriptorSets(context.device, &info, &materialSets[mat]) != VK_SUCCESS) return false;
        const VkDescriptorBufferInfo models{vk_uniform_buffer_model, 0, sizeof(ModelUniforms)};
        VkWriteDescriptorSet writes[4]{};
        VkDescriptorImageInfo images[3]{};
        for (uint32_t slot = 0; slot < 4; ++slot) {
            auto& write = writes[slot];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = materialSets[mat];
            write.dstBinding = slot;
            write.descriptorCount = 1;
            if (slot == 0) {
                write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
                write.pBufferInfo = &models;
            } else {
                auto& image = images[slot - 1];
                image = {textureSampler, maps[materialMaps[mat][slot - 1]].view,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                write.pImageInfo = &image;
            }
        }
        vkUpdateDescriptorSets(context.device, 4, writes, 0, nullptr);
    }

    return true;
}

// В обоих проходах совпадают геометрия и смещения динамического буфера моделей.
void drawScene(VkCommandBuffer cb, bool depthOnly) {
    const VkPipeline pipeline = depthOnly ? shadow.pipeline : vk_pipeline;
    const VkPipelineLayout layout = depthOnly ? shadow.pipelineLayout : vk_pipeline_layout;
    const VkDescriptorSet sceneSet = depthOnly ? shadow.sceneSet : vk_descriptor_set_scene;
    const VkDeviceSize vertex_buffer_offset = 0;
    vkCmdBindVertexBuffers(cb, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
    vkCmdBindIndexBuffer(cb, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                            0, 1, &sceneSet, 0, nullptr);
    for (int i = 0; i < modelCount; ++i) {
        const uint32_t offset = static_cast<uint32_t>(i * modelStride);
        VkDescriptorSet material = materialSets[selectedMaterial[i]];
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout,
                                1, 1, &material, 1, &offset);
        if (!depthOnly) {
            const bool grid = i == floorIndex && (showCoverage || editingCoverage);
            const SampleOptions effect{animatedTexture[i], textureTime[i], grid, waveAmplitude, shadowView};
            vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(effect), &effect);
        }
        if (i == floorIndex)
            vkCmdDrawIndexed(cb, 6, 1, octahedronIndices, 0, 0);
        else
            vkCmdDrawIndexed(cb, octahedronIndices, 1, 0, 0, 0);
    }
}

void renderShadowMap(VkCommandBuffer cb) {
    const VkPipelineStageFlags depthStages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    // Старая глубина больше не нужна, в начале прохода очистим всю карту.
    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.image = shadow.depth.image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, depthStages,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);

    VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    depth.imageView = shadow.depth.view;
    depth.imageLayout = barrier.newLayout;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = {shadowSize, shadowSize};
    rendering.layerCount = 1;
    rendering.pDepthAttachment = &depth;
    vkCmdBeginRendering(cb, &rendering);
    const VkViewport viewport{0, 0, float(shadowSize), float(shadowSize), 0, 1};
    vkCmdSetViewport(cb, 0, 1, &viewport);
    vkCmdSetScissor(cb, 0, 1, &rendering.renderArea);
    vkCmdSetDepthBias(cb, depthBias, 0.0f, slopeBias);
    drawScene(cb, true);
    vkCmdEndRendering(cb);

    // Теперь карту читает основной фрагментный шейдер.
    barrier.oldLayout = barrier.newLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb, depthStages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} // namespace

namespace application {

bool initialize() {
    if (!generateGeometry() || !loadMaterials() || !createShadowMap()) return false;
    if (!createDescriptorSetLayouts()) return false;
    if (!createPipelineLayout()) return false;
    if (!createUniformBuffersAndSets()) return false;
    if (!createPipelines()) return false;
    return true;
}

void shutdown() {
    auto& context = graphics::internal::context;
    vkQueueWaitIdle(context.graphics_queue);

    if (shadow.pipeline) vkDestroyPipeline(context.device, shadow.pipeline, nullptr);
    if (shadow.pipelineLayout) vkDestroyPipelineLayout(context.device, shadow.pipelineLayout, nullptr);
    if (shadow.vertexShader) vkDestroyShaderModule(context.device, shadow.vertexShader, nullptr);
    if (vk_pipeline) vkDestroyPipeline(context.device, vk_pipeline, nullptr);
    if (vk_pipeline_layout) vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);
    if (vk_descriptor_pool) vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
    if (vk_descriptor_set_layout_scene) vkDestroyDescriptorSetLayout(context.device, vk_descriptor_set_layout_scene, nullptr);
    if (vk_descriptor_set_layout_model) vkDestroyDescriptorSetLayout(context.device, vk_descriptor_set_layout_model, nullptr);
    if (vk_vertex_shader) vkDestroyShaderModule(context.device, vk_vertex_shader, nullptr);
    if (vk_fragment_shader) vkDestroyShaderModule(context.device, vk_fragment_shader, nullptr);

    if (shadow.setLayout) vkDestroyDescriptorSetLayout(context.device, shadow.setLayout, nullptr);
    if (shadow.sampler) vkDestroySampler(context.device, shadow.sampler, nullptr);
    upload::destroy(shadow.depth);
    if (shadow.uniforms) vmaDestroyBuffer(context.allocator, shadow.uniforms, shadow.allocation);
    if (textureSampler) vkDestroySampler(context.device, textureSampler, nullptr);
    for (auto& map : maps) upload::destroy(map);
    if (vk_vertex_buffer) vmaDestroyBuffer(context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);
    if (vk_index_buffer) vmaDestroyBuffer(context.allocator, vk_index_buffer, vk_index_buffer_allocation);
    if (vk_uniform_buffer_scene) vmaDestroyBuffer(context.allocator, vk_uniform_buffer_scene, vk_uniform_buffer_scene_allocation);
    if (vk_uniform_buffer_model) vmaDestroyBuffer(context.allocator, vk_uniform_buffer_model, vk_uniform_buffer_model_allocation);
    if (vk_buffer_point_lights) vmaDestroyBuffer(context.allocator, vk_buffer_point_lights, vk_buffer_point_lights_allocation);
    if (vk_buffer_spot_lights) vmaDestroyBuffer(context.allocator, vk_buffer_spot_lights, vk_buffer_spot_lights_allocation);
}

void update(double time) {
    const float dt = (float)(time - last_time);
    last_time = time;

    ImGui::SetNextWindowPos(ImVec2(8, 8), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(325, 650), ImGuiCond_Once);
    ImGui::Begin("Controls", nullptr, ImGuiWindowFlags_AlwaysVerticalScrollbar);

    ImGui::Text("Lab 4 V3  |  Depth: %u x %u", shadowSize, shadowSize);
    const char* views[] = {"Lit scene", "Visibility mask", "No shadows"};
    ImGui::Combo("Shadow map", &shadowView, views, 3);
    ImGui::SliderFloat("Ortho width", &coverage, 1.0f, 24.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
    editingCoverage = ImGui::IsItemActive();
    ImGui::Text("Area: %.1f x %.1f = %.1f", coverage, coverage, coverage * coverage);
    ImGui::Checkbox("Show coverage on floor", &showCoverage);

    // Для демонстрации отрыва тени нужен более широкий диапазон.
    ImGui::BeginDisabled(shadowView == NoShadows);
    if (ImGui::Checkbox("Wide bias range (demo)", &demoBias) && !demoBias) {
        depthBias = 1.25f;
        slopeBias = 1.0f;
    }
    const float demoMax = shadow.format == VK_FORMAT_D32_SFLOAT ? 1000000.0f : 2000.0f;
    ImGui::SliderFloat("Depth bias", &depthBias, 0.0f, demoBias ? demoMax : 12.0f,
                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::SliderFloat("Slope bias", &slopeBias, 0.0f, demoBias ? 160.0f : 5.0f,
                       "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::Button("Zero bias")) {
        depthBias = slopeBias = 0.0f;
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    if (ImGui::Button("Reset shadow settings")) {
        coverage = 12.0f;
        depthBias = 1.25f;
        slopeBias = 1.0f;
        shadowView = LitScene;
        demoBias = false;
        showCoverage = false;
    }
    ImGui::Separator();
    ImGui::Text("Sun");
    ImGui::SliderFloat("Light Dir X", &light_dir_x, -1.0f, 1.0f);
    ImGui::SliderFloat("Light Dir Y", &light_dir_y, -1.0f, -0.1f);
    ImGui::SliderFloat("Light Dir Z", &light_dir_z, -1.0f, 1.0f);
    ImGui::SliderFloat("Intensity", &light_intensity, 0.0f, 5.0f);
    ImGui::ColorEdit3("Ambient", ambient);
    ImGui::Separator();

    ImGui::Combo("Floor", &selectedMaterial[floorIndex], materialNames, materialCount);
    ImGui::Combo("Left material", &selectedMaterial[0], materialNames, materialCount);
    ImGui::Combo("Right material", &selectedMaterial[1], materialNames, materialCount);
    ImGui::Checkbox("Animate left texture", &animatedTexture[0]);
    ImGui::Checkbox("Animate right texture", &animatedTexture[1]);
    if (animatedTexture[0] || animatedTexture[1]) {
        ImGui::SliderFloat("Texture speed", &textureSpeed, 0.0f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Wave strength", &waveAmplitude, 0.0f, 0.08f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    }
    for (int i = 0; i < octahedronCount; ++i) {
        if (animatedTexture[i]) textureTime[i] += dt * textureSpeed;
    }
    ImGui::Separator();
    ImGui::Checkbox("Perspective", &use_perspective);
    if (use_perspective) ImGui::SliderFloat("FOV", &fov_degrees, 20.0f, 120.0f);
    ImGui::Separator();

    ImGui::BeginDisabled(animating);
    ImGui::SliderFloat("Pos X", &pos_x, -3.0f, 3.0f);
    ImGui::SliderFloat("Pos Y", &pos_y, -3.0f, 3.0f);
    ImGui::SliderFloat("Pos Z", &pos_z, -3.0f, 3.0f);
    ImGui::EndDisabled();
    ImGui::SliderFloat("Rot X", &rot_x, -3.14f, 3.14f);
    ImGui::SliderFloat("Rot Y", &rot_y, -3.14f, 3.14f);
    ImGui::SliderFloat("Rot Z", &rot_z, -3.14f, 3.14f);
    ImGui::SliderFloat("Scale X", &scale_x, 0.1f, 3.0f);
    ImGui::SliderFloat("Scale Y", &scale_y, 0.1f, 3.0f);
    ImGui::SliderFloat("Scale Z", &scale_z, 0.1f, 3.0f);
    ImGui::Separator();

    ImGui::Text("Point Lights (%d)", point_light_count);
    if (ImGui::Button("+ Add Point Light") && point_light_count < MAX_LIGHTS) {
        PointLight& pl = point_lights[point_light_count];
        pl.position[0] = 0.8f;
        pl.position[1] = 0.8f;
        pl.position[2] = 0.8f;
        pl.position[3] = 0.0f;
        pl.color[0] = 15.0f;
        pl.color[1] = 8.0f;
        pl.color[2] = 8.0f;
        pl.color[3] = 0.0f;
        point_light_count++;
    }
    ImGui::SameLine();
    if (ImGui::Button("- Remove Point Light") && point_light_count > 0) {
        point_light_count--;
    }
    for (int i = 0; i < point_light_count; ++i) {
        ImGui::PushID(i);
        ImGui::Text("Point %d", i);
        ImGui::SliderFloat("Pos X", &point_lights[i].position[0], -10.0f, 10.0f);
        ImGui::SliderFloat("Pos Y", &point_lights[i].position[1], -10.0f, 10.0f);
        ImGui::SliderFloat("Pos Z", &point_lights[i].position[2], -10.0f, 10.0f);
        ImGui::ColorEdit3("Color", point_lights[i].color);
        ImGui::Separator();
        ImGui::PopID();
    }

    ImGui::Text("Spot Lights (%d)", spot_light_count);
    if (ImGui::Button("+ Add Spot Light") && spot_light_count < MAX_LIGHTS) {
        SpotLight& sl = spot_lights[spot_light_count];
        sl.position[0] = 0.0f;
        sl.position[1] = 1.5f;
        sl.position[2] = 0.0f;
        sl.position[3] = 0.0f;
        sl.color[0] = 10.0f;
        sl.color[1] = 10.0f;
        sl.color[2] = 20.0f;
        sl.color[3] = 0.0f;
        sl.direction[0] = 0.0f;
        sl.direction[1] = -1.0f;
        sl.direction[2] = 0.0f;
        sl.direction[3] = 0.0f;
        sl.inner_angle = 0.85f;
        sl.outer_angle = 0.3f;
        sl.range = 20.0f;
        sl._pad = 0.0f;
        spot_light_count++;
    }
    ImGui::SameLine();
    if (ImGui::Button("- Remove Spot Light") && spot_light_count > 0) {
        spot_light_count--;
    }
    for (int i = 0; i < spot_light_count; ++i) {
        ImGui::PushID(1000 + i);
        ImGui::Text("Spot %d", i);
        ImGui::SliderFloat("Pos X", &spot_lights[i].position[0], -10.0f, 10.0f);
        ImGui::SliderFloat("Pos Y", &spot_lights[i].position[1], -10.0f, 10.0f);
        ImGui::SliderFloat("Pos Z", &spot_lights[i].position[2], -10.0f, 10.0f);
        ImGui::SliderFloat("Dir X", &spot_lights[i].direction[0], -1.0f, 1.0f);
        ImGui::SliderFloat("Dir Y", &spot_lights[i].direction[1], -1.0f, 1.0f);
        ImGui::SliderFloat("Dir Z", &spot_lights[i].direction[2], -1.0f, 1.0f);
        ImGui::ColorEdit3("Color", spot_lights[i].color);
        auto& spot = spot_lights[i];
        ImGui::SliderFloat("Inner (cos)", &spot.inner_angle, spot.outer_angle + 0.01f, 1.0f,
                           "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Outer (cos)", &spot.outer_angle, 0.0f, spot.inner_angle - 0.01f,
                           "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SliderFloat("Range", &spot.range, 0.1f, 20.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::Separator();
        ImGui::PopID();
    }

    ImGui::Text("Material");
    ImGui::ColorEdit3("Texture tint", albedo);
    bool hasSpecular = false;
    for (int material : selectedMaterial)
        if (materialMaps[material][1] != Black) hasSpecular = true;
    if (hasSpecular) {
        ImGui::ColorEdit3("Specular", specular);
        ImGui::SliderFloat("Shininess", &shininess, 1.0f, 256.0f);
    } else {
        ImGui::TextDisabled("Highlights: choose Iron or Crystal");
    }
    ImGui::Separator();

    ImGui::Text("Camera");
    ImGui::SliderFloat("Cam X", &cam_x, -10.0f, 10.0f);
    ImGui::SliderFloat("Cam Y", &cam_y, -10.0f, 10.0f);
    ImGui::SliderFloat("Cam Z", &cam_z, -10.0f, 10.0f);
    ImGui::SliderFloat("Yaw", &cam_yaw, -3.14f, 3.14f);
    ImGui::SliderFloat("Pitch", &cam_pitch, -1.4f, 1.4f);
    ImGui::Separator();

    ImGui::Checkbox("Animate", &animating);
    ImGui::BeginDisabled(!animating);
    ImGui::Text("Trajectory:");
    ImGui::RadioButton("Circle", &anim_mode, 0); ImGui::SameLine();
    ImGui::RadioButton("Lissajous", &anim_mode, 1);
    ImGui::SliderFloat("Speed", &anim_speed, 0.0f, 5.0f);
    ImGui::SliderFloat("Radius", &anim_radius, 0.0f, 5.0f);
    ImGui::EndDisabled();
    ImGui::End();

    if (animating) {
        anim_time += dt * anim_speed;

        if (anim_mode == 0) {
            pos_x = cosf(anim_time) * anim_radius;
            pos_y = 0.0f;
            pos_z = sinf(anim_time) * anim_radius;
        } else {
            pos_x = sinf(2.0f * anim_time) * anim_radius;
            pos_y = sinf(3.0f * anim_time) * anim_radius * 0.3f;
            pos_z = sinf(1.0f * anim_time) * anim_radius;
        }

        rot_x = remainderf(rot_x + dt * anim_speed * 0.7f, 6.2831853f);
        rot_y = remainderf(rot_y + dt * anim_speed * 1.3f, 6.2831853f);
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
    VkCommandBuffer cb = fd.command_buffer;

    vkResetCommandBuffer(cb, 0);

    const VkCommandBufferBeginInfo command_buffer_begin = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cb, &command_buffer_begin);

    Mat4 model = Mat4::identity();
    model = multiply(model, Mat4::translate({ pos_x, pos_y, pos_z }));
    model = multiply(model, Mat4::rotateX(rot_x));
    model = multiply(model, Mat4::rotateY(rot_y));
    model = multiply(model, Mat4::rotateZ(rot_z));
    model = multiply(model, Mat4::scale({ scale_x, scale_y, scale_z }));

    Mat4 cam_world = multiply(
        Mat4::translate({ cam_x, cam_y, cam_z }),
        multiply(Mat4::rotateY(cam_yaw), Mat4::rotateX(cam_pitch))
    );
    Mat4 view = Mat4::inverseAffine(cam_world);

    const float aspect = (float)context.swapchain_extent.width /
                         (float)context.swapchain_extent.height;
    Mat4 proj;
    if (use_perspective) {
        proj = Mat4::perspective(fov_degrees * 3.14159265f / 180.0f, aspect, 0.1f, 100.0f);
    } else {
        float s = 3.2f;
        proj = Mat4::orthographic(-s * aspect, s * aspect, -s, s, 0.1f, 100.0f);
    }

    // При положительной высоте viewport верх экрана соответствует Y = -1.
    proj.m[5] *= -1.0f;
    const Mat4 viewProjection = multiply(proj, view);

    memcpy(vk_uniform_buffer_scene_memory->view_projection, viewProjection.m, sizeof(viewProjection.m));

    vk_uniform_buffer_scene_memory->camera_position[0] = cam_x;
    vk_uniform_buffer_scene_memory->camera_position[1] = cam_y;
    vk_uniform_buffer_scene_memory->camera_position[2] = cam_z;
    vk_uniform_buffer_scene_memory->camera_position[3] = 0.0f;

    const Vec3 sun = normalized({light_dir_x, light_dir_y, light_dir_z});
    const Mat4 sunView = lookAt({-20 * sun.x, -20 * sun.y, -20 * sun.z}, {0, 0, 0});
    const float halfWidth = coverage * 0.5f;
    const Mat4 sunProjection = Mat4::orthographic(-halfWidth, halfWidth, -halfWidth, halfWidth,
                                                  0.1f, 40.0f);
    // Одна и та же матрица нужна и при записи глубины, и при её проверке.
    const Mat4 shadowProjection = multiply(sunProjection, sunView);
    memcpy(shadow.mapped, &shadowProjection, sizeof(Mat4));
    memcpy(vk_uniform_buffer_scene_memory->shadow_projection, shadowProjection.m, sizeof(Mat4));
    vk_uniform_buffer_scene_memory->light_direction[0] = sun.x;
    vk_uniform_buffer_scene_memory->light_direction[1] = sun.y;
    vk_uniform_buffer_scene_memory->light_direction[2] = sun.z;
    vk_uniform_buffer_scene_memory->light_direction[3] = 0.0f;

    for (int i = 0; i < 3; ++i) {
        vk_uniform_buffer_scene_memory->light_color[i] = light_color[i] * light_intensity;
        vk_uniform_buffer_scene_memory->ambient[i] = ambient[i];
    }
    vk_uniform_buffer_scene_memory->light_color[3] = 0.0f;
    vk_uniform_buffer_scene_memory->ambient[3] = 0.0f;

    vk_uniform_buffer_scene_memory->point_light_count = point_light_count;
    vk_uniform_buffer_scene_memory->spot_light_count = spot_light_count;

    if (point_light_count > 0) {
        memcpy(vk_buffer_point_lights_memory, point_lights,
               sizeof(PointLight) * point_light_count);
    }

    if (spot_light_count > 0) {
        memcpy(vk_buffer_spot_lights_memory, spot_lights,
               sizeof(SpotLight) * spot_light_count);
    }

    for (int i = 0; i < modelCount; ++i) {
        const float x = i == 0 ? -0.95f : 1.55f;
        const Mat4 world = i == floorIndex ? Mat4::translate({0, -1.45f, 0})
                                           : multiply(Mat4::translate({x, 0, 0}), model);
        ModelUniforms properties{};
        memcpy(properties.model, world.m, sizeof(world.m));
        memcpy(properties.albedo, albedo, sizeof(albedo));
        memcpy(properties.specular, specular, sizeof(specular));
        properties.shininess = shininess;
        memcpy(vk_uniform_buffer_model_memory + i * modelStride, &properties, sizeof(properties));
    }
    const VmaAllocation updated[] = {shadow.allocation, vk_uniform_buffer_scene_allocation, vk_uniform_buffer_model_allocation,
                                     vk_buffer_point_lights_allocation, vk_buffer_spot_lights_allocation};
    vmaFlushAllocations(context.allocator, 5, updated, nullptr, nullptr);

    renderShadowMap(cb);

    const VkClearValue clear_values[] = {
        { .color = { .float32 = { 0.05f, 0.05f, 0.1f, 1.0f } } },
        { .depthStencil = { 1.0f, 0 } },
    };
    const VkRenderPassBeginInfo render_pass_begin = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = context.render_pass,
        .framebuffer = fd.framebuffer,
        .renderArea = { .extent = context.swapchain_extent },
        .clearValueCount = 2,
        .pClearValues = clear_values,
    };
    vkCmdBeginRenderPass(cb, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

    const VkViewport viewport = {
        .x = 0.0f,
        .y = 0.0f,
        .width = (float)context.swapchain_extent.width,
        .height = (float)context.swapchain_extent.height,
        .minDepth = 0.0f,
        .maxDepth = 1.0f,
    };
    vkCmdSetViewport(cb, 0, 1, &viewport);

    const VkRect2D scissor = { .extent = context.swapchain_extent };
    vkCmdSetScissor(cb, 0, 1, &scissor);

    drawScene(cb, false);
    vkCmdEndRenderPass(cb);
    vkEndCommandBuffer(cb);
}

} // namespace application