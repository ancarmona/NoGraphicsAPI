#include <NoGraphicsAPI/NoGraphicsAPI.hpp>
#include "shader_package.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define VK_USE_PLATFORM_WIN32_KHR
#include <windows.h>
#endif

#include <vulkan/vulkan.h>

#include <NoGraphicsAPI/bit.hpp>
#include "BufferAddressMap.hpp"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#include <wchar.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <stdarg.h>
#endif

// Keep assert expressions type-checked in release without evaluating them.
#if defined(NDEBUG)
#undef assert
#define assert(expression) ((void)sizeof(static_cast<bool>(expression)))
#endif

namespace gpu
{

namespace
{

thread_local ErrorCallback error_callback = nullptr;
// set_device_lost_callback's: any thread may lose the device, so it is not thread-local; called once
DeviceLostCallback device_lost_callback = nullptr;
bool device_lost_called = false;

constexpr uint32 max_device_extensions = 512;
constexpr uint32 max_instance_extensions = 256;
constexpr uint32 max_instance_layers = 64;
constexpr uint32 max_physical_devices = 32;
constexpr uint32 max_queue_families = 64;
constexpr uint32 queue_type_count = 3; // General, compute-only, copy-only.
constexpr uint32 max_color_attachments = 8;
constexpr uint32 max_swapchain_images = 8;
constexpr uint32 max_present_modes = 16;
constexpr uint32 gpu_allocation_alignment = 16;
constexpr uint32 max_surface_formats = 64;
constexpr uint32 max_extra_extensions = 8; // DeviceDesc::extra_instance_extensions and extra_device_extensions, each
constexpr uint32 format_count = static_cast<uint32>(Format::undefined);
constexpr VkShaderStageFlags descriptor_stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TASK_BIT_EXT |
    VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

enum class DescriptorHeapType : uint8
{
    texture,
    sampler,
};

void report_vk_failure(VkResult result, const char* operation, bool fatal, uint64 byte_count = 0) noexcept
{
    if (!error_callback) return;
    const char* reason = "graphics driver error";
    switch (result)
    {
    case VK_ERROR_INITIALIZATION_FAILED: reason = "VK_ERROR_INITIALIZATION_FAILED (graphics initialization failed)"; break;
    case VK_ERROR_OUT_OF_HOST_MEMORY: reason = "VK_ERROR_OUT_OF_HOST_MEMORY (not enough system memory)"; break;
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: reason = "VK_ERROR_OUT_OF_DEVICE_MEMORY (not enough GPU memory or CPU-visible GPU memory)"; break;
    case VK_ERROR_TOO_MANY_OBJECTS: reason = "VK_ERROR_TOO_MANY_OBJECTS (graphics resource limit reached)"; break;
    case VK_ERROR_DEVICE_LOST: reason = "VK_ERROR_DEVICE_LOST (graphics device lost)"; break;
    case VK_ERROR_MEMORY_MAP_FAILED: reason = "VK_ERROR_MEMORY_MAP_FAILED (GPU memory could not be mapped for CPU access)"; break;
    case VK_ERROR_LAYER_NOT_PRESENT: reason = "VK_ERROR_LAYER_NOT_PRESENT (required Vulkan layer unavailable)"; break;
    case VK_ERROR_EXTENSION_NOT_PRESENT: reason = "VK_ERROR_EXTENSION_NOT_PRESENT (required Vulkan extension unavailable)"; break;
    case VK_ERROR_FEATURE_NOT_PRESENT: reason = "VK_ERROR_FEATURE_NOT_PRESENT (required graphics feature unavailable)"; break;
    case VK_ERROR_INCOMPATIBLE_DRIVER: reason = "VK_ERROR_INCOMPATIBLE_DRIVER (incompatible graphics driver)"; break;
    case VK_ERROR_FORMAT_NOT_SUPPORTED: reason = "VK_ERROR_FORMAT_NOT_SUPPORTED (required texture or display format unsupported)"; break;
    case VK_ERROR_INVALID_SHADER_NV: reason = "VK_ERROR_INVALID_SHADER_NV (the graphics driver rejected the shader)"; break;
    case VK_ERROR_UNKNOWN: reason = "VK_ERROR_UNKNOWN (unspecified graphics driver error)"; break;
    default: break;
    }
    char message[512];
    if (byte_count)
        snprintf(message, sizeof(message), "%s failed: %s (Vulkan result %d, %.2f MiB requested).",
            operation, reason, int(result), double(byte_count) / (1024.0 * 1024.0));
    else
        snprintf(message, sizeof(message), "%s failed: %s (Vulkan result %d).", operation, reason, int(result));
    error_callback(message, fatal);
}

[[noreturn]] void abort_vk_failure(VkResult result, const char* operation, uint64 byte_count = 0) noexcept
{
    report_vk_failure(result, operation, true, byte_count);
    // The application's wait for its GPU crash dump (set_device_lost_callback), once, before the abort
    if (result == VK_ERROR_DEVICE_LOST && device_lost_callback)
    {
#if defined(_MSC_VER) && !defined(__clang__)
        if (!_InterlockedExchange8(reinterpret_cast<volatile char*>(&device_lost_called), 1)) device_lost_callback();
#else
        if (!__atomic_exchange_n(&device_lost_called, true, __ATOMIC_SEQ_CST)) device_lost_callback();
#endif
    }
    assert(result == VK_SUCCESS && "unexpected Vulkan failure");
    abort();
}

[[nodiscard]] Error error_from_vk(VkResult result, const char* operation, uint64 byte_count = 0) noexcept
{
    if (result != VK_SUCCESS) report_vk_failure(result, operation, false, byte_count);
    switch (result)
    {
    case VK_SUCCESS: return Error::none;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_TOO_MANY_OBJECTS: return Error::out_of_memory;
    case VK_ERROR_DEVICE_LOST: return Error::device_lost;
    case VK_ERROR_LAYER_NOT_PRESENT:
    case VK_ERROR_EXTENSION_NOT_PRESENT:
    case VK_ERROR_FEATURE_NOT_PRESENT:
    case VK_ERROR_INCOMPATIBLE_DRIVER:
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return Error::unsupported;
    default: return Error::driver_error;
    }
}

void require_vk(VkResult result, const char* operation, uint64 byte_count = 0) noexcept
{
    if (result != VK_SUCCESS)
        abort_vk_failure(result, operation, byte_count);
}

void assert_vk(VkResult result) noexcept
{
    assert(result == VK_SUCCESS && "unexpected Vulkan failure");
    (void)result;
}

void require_error(Error error, const char* operation) noexcept
{
    if (error != Error::none)
    {
        if (error_callback)
        {
            char message[256];
            snprintf(message, sizeof(message), "%s failed (graphics error %u).", operation, uint32(error));
            error_callback(message, true);
        }
        assert(false && "unexpected graphics API failure");
        abort();
    }
}

template<typename T>
T load_instance_proc(VkInstance instance, const char* name) noexcept
{
    const PFN_vkVoidFunction proc = vkGetInstanceProcAddr(instance, name);
    return reinterpret_cast<T>(proc);
}

template<typename T>
T load_device_proc(VkDevice device, const char* name) noexcept
{
    const PFN_vkVoidFunction proc = vkGetDeviceProcAddr(device, name);
    return reinterpret_cast<T>(proc);
}

template<typename T>
T align_up(T value, T alignment)
{
    assert(alignment != 0);
    return ((value + alignment - 1) / alignment) * alignment;
}

template<typename T>
constexpr bool has_flag(T value, T flag)
{
    using U = __underlying_type(T);
    return (static_cast<U>(value) & static_cast<U>(flag)) != 0;
}

bool has_name(Span<const VkExtensionProperties> values, const char* name, uint32 minimum_revision = 1)
{
    for (size_t index = 0; index < values.size; ++index)
    {
        if (strcmp(values.data[index].extensionName, name) == 0 && values.data[index].specVersion >= minimum_revision)
            return true;
    }
    return false;
}

// An extension already in a list being built (DeviceDesc's extra extensions are enabled once)
bool has_string(Span<const char* const> values, const char* name)
{
    for (size_t index = 0; index < values.size; ++index)
    {
        if (strcmp(values.data[index], name) == 0)
            return true;
    }
    return false;
}

#if !defined(NDEBUG)
bool has_name(Span<const VkLayerProperties> values, const char* name)
{
    for (size_t index = 0; index < values.size; ++index)
    {
        if (strcmp(values.data[index].layerName, name) == 0)
            return true;
    }
    return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* callback_data, void*)
{
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT && callback_data && callback_data->pMessage)
    {
        // Keep the library callback dependency-free. Applications can still install
        // their own messenger; this one makes validation failures debugger-visible.
        fputs("NoGraphicsAPI validation: ", stderr);
        fputs(callback_data->pMessage, stderr);
        fputc('\n', stderr);
    }
    return VK_FALSE;
}
#endif

VkFormat to_vk(Format format)
{
    switch (format)
    {
    case Format::r8_srgb: return VK_FORMAT_R8_SRGB;
    case Format::rg8_srgb: return VK_FORMAT_R8G8_SRGB;
    case Format::rgba8_srgb: return VK_FORMAT_R8G8B8A8_SRGB;
    case Format::bgra8_srgb: return VK_FORMAT_B8G8R8A8_SRGB;
    case Format::rgba4_unorm: return VK_FORMAT_R4G4B4A4_UNORM_PACK16;
    case Format::r5g5b5a1_unorm: return VK_FORMAT_R5G5B5A1_UNORM_PACK16;
    case Format::r5g6b5_unorm: return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case Format::r8_unorm: return VK_FORMAT_R8_UNORM;
    case Format::rg8_unorm: return VK_FORMAT_R8G8_UNORM;
    case Format::rgba8_unorm: return VK_FORMAT_R8G8B8A8_UNORM;
    case Format::bgra8_unorm: return VK_FORMAT_B8G8R8A8_UNORM;
    case Format::r16_unorm: return VK_FORMAT_R16_UNORM;
    case Format::rg16_unorm: return VK_FORMAT_R16G16_UNORM;
    case Format::rgba16_unorm: return VK_FORMAT_R16G16B16A16_UNORM;
    case Format::r8_uint: return VK_FORMAT_R8_UINT;
    case Format::rg8_uint: return VK_FORMAT_R8G8_UINT;
    case Format::rgba8_uint: return VK_FORMAT_R8G8B8A8_UINT;
    case Format::bgra8_uint: return VK_FORMAT_B8G8R8A8_UINT;
    case Format::r16_uint: return VK_FORMAT_R16_UINT;
    case Format::rg16_uint: return VK_FORMAT_R16G16_UINT;
    case Format::rgba16_uint: return VK_FORMAT_R16G16B16A16_UINT;
    case Format::r32_uint: return VK_FORMAT_R32_UINT;
    case Format::rg32_uint: return VK_FORMAT_R32G32_UINT;
    case Format::rgba32_uint: return VK_FORMAT_R32G32B32A32_UINT;
    case Format::r16_float: return VK_FORMAT_R16_SFLOAT;
    case Format::rg16_float: return VK_FORMAT_R16G16_SFLOAT;
    case Format::rgba16_float: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case Format::r32_float: return VK_FORMAT_R32_SFLOAT;
    case Format::rg32_float: return VK_FORMAT_R32G32_SFLOAT;
    case Format::rgba32_float: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case Format::rgb10a2_unorm: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case Format::rg11b10_float: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case Format::d16_unorm: return VK_FORMAT_D16_UNORM;
    case Format::d24_unorm_s8_uint: return VK_FORMAT_D24_UNORM_S8_UINT;
    case Format::d32_float: return VK_FORMAT_D32_SFLOAT;
    case Format::s8_uint: return VK_FORMAT_S8_UINT;
    case Format::d32_float_s8_uint: return VK_FORMAT_D32_SFLOAT_S8_UINT;
    case Format::eac_rg: return VK_FORMAT_EAC_R11G11_UNORM_BLOCK;
    case Format::astc_4x4_srgb: return VK_FORMAT_ASTC_4x4_SRGB_BLOCK;
    case Format::astc_4x4_unorm: return VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
    case Format::bc3_srgb: return VK_FORMAT_BC3_SRGB_BLOCK;
    case Format::bc3_unorm: return VK_FORMAT_BC3_UNORM_BLOCK;
    case Format::bc1_srgb: return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    case Format::bc4_r: return VK_FORMAT_BC4_UNORM_BLOCK;
    case Format::bc5_rg: return VK_FORMAT_BC5_UNORM_BLOCK;
    case Format::bc6h_ufloat: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case Format::bc6h_sfloat: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case Format::bc7_srgb: return VK_FORMAT_BC7_SRGB_BLOCK;
    case Format::bc7_unorm: return VK_FORMAT_BC7_UNORM_BLOCK;
    case Format::undefined: return VK_FORMAT_UNDEFINED;
    }
    return {};
}

uint64 divide_up(uint64 value, uint64 divisor) noexcept
{
    assert(divisor != 0);
    return value / divisor + (value % divisor != 0 ? 1u : 0u);
}

constexpr bool compatible_view_formats(Format image_format, Format view_format) noexcept
{
    if (image_format == view_format) return true;
    const TextureFormatInfo image = get_texture_format_info(image_format);
    const TextureFormatInfo view = get_texture_format_info(view_format);
    if (image.depth || image.stencil || view.depth || view.stencil) return false;
    if (image.block_extent.x == 1 && view.block_extent.x == 1)
        return image.bytes_per_block != 0 && image.bytes_per_block == view.bytes_per_block;
    return (image_format == Format::astc_4x4_unorm && view_format == Format::astc_4x4_srgb) ||
           (image_format == Format::astc_4x4_srgb && view_format == Format::astc_4x4_unorm) ||
           (image_format == Format::bc3_unorm && view_format == Format::bc3_srgb) ||
           (image_format == Format::bc3_srgb && view_format == Format::bc3_unorm) ||
           (image_format == Format::bc6h_ufloat && view_format == Format::bc6h_sfloat) ||
           (image_format == Format::bc6h_sfloat && view_format == Format::bc6h_ufloat) ||
           (image_format == Format::bc7_unorm && view_format == Format::bc7_srgb) ||
           (image_format == Format::bc7_srgb && view_format == Format::bc7_unorm);
}

bool has_depth_aspect(Format format) noexcept
{
    return get_texture_format_info(format).depth;
}

bool has_stencil_aspect(Format format) noexcept
{
    return get_texture_format_info(format).stencil;
}

VkImageAspectFlags image_aspects(Format format) noexcept
{
    VkImageAspectFlags result = 0;
    if (has_depth_aspect(format)) result |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (has_stencil_aspect(format)) result |= VK_IMAGE_ASPECT_STENCIL_BIT;
    if (result == 0) result = VK_IMAGE_ASPECT_COLOR_BIT;
    return result;
}

// The one aspect of a descriptor's or a native view (automatic: color, or depth before stencil)
VkImageAspectFlags view_aspect(Format format, TextureAspect aspect) noexcept
{
    switch (aspect)
    {
    case TextureAspect::automatic: break;
    case TextureAspect::color: return VK_IMAGE_ASPECT_COLOR_BIT;
    case TextureAspect::depth: return VK_IMAGE_ASPECT_DEPTH_BIT;
    case TextureAspect::stencil: return VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return has_depth_aspect(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : has_stencil_aspect(format) ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

VkImageType to_vk(TextureType type) noexcept
{
    switch (type)
    {
    case TextureType::one_d: return VK_IMAGE_TYPE_1D;
    case TextureType::three_d: return VK_IMAGE_TYPE_3D;
    case TextureType::two_d:
    case TextureType::cube:
    case TextureType::two_d_array:
    case TextureType::cube_array: return VK_IMAGE_TYPE_2D;
    }
    return VK_IMAGE_TYPE_MAX_ENUM;
}

VkImageViewType to_vk_view(TextureType type) noexcept
{
    switch (type)
    {
    case TextureType::one_d: return VK_IMAGE_VIEW_TYPE_1D;
    case TextureType::two_d: return VK_IMAGE_VIEW_TYPE_2D;
    case TextureType::three_d: return VK_IMAGE_VIEW_TYPE_3D;
    case TextureType::cube: return VK_IMAGE_VIEW_TYPE_CUBE;
    case TextureType::two_d_array: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    case TextureType::cube_array: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    }
    return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
}

VkFormatFeatureFlags2 required_format_features(TextureUsage usage)
{
    VkFormatFeatureFlags2 result = 0;
    if (has_flag(usage, TextureUsage::sampled))
        result |= VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT;
    if (has_flag(usage, TextureUsage::storage))
        result |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                  VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
    if (has_flag(usage, TextureUsage::color_attachment))
        result |= VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT;
    if (has_flag(usage, TextureUsage::depth_stencil_attachment))
        result |= VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (has_flag(usage, TextureUsage::transfer_source))
        result |= VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT;
    if (has_flag(usage, TextureUsage::transfer_destination))
        result |= VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;
    return result;
}

constexpr uint32 known_texture_usage_bits =
    static_cast<uint32>(TextureUsage::sampled) |
    static_cast<uint32>(TextureUsage::storage) |
    static_cast<uint32>(TextureUsage::color_attachment) |
    static_cast<uint32>(TextureUsage::depth_stencil_attachment) |
    static_cast<uint32>(TextureUsage::transfer_source) |
    static_cast<uint32>(TextureUsage::transfer_destination);

bool has_valid_texture_usage_bits(TextureUsage usage) noexcept
{
    const uint32 bits = static_cast<uint32>(usage);
    return bits != 0 && (bits & ~known_texture_usage_bits) == 0;
}

enum class TextureCompression : uint8
{
    none,
    etc2,
    astc,
    bc,
};

TextureCompression texture_compression(Format format) noexcept
{
    switch (format)
    {
    case Format::bc3_srgb:
    case Format::bc3_unorm:
    case Format::bc1_srgb:
    case Format::bc4_r:
    case Format::bc5_rg:
    case Format::bc6h_ufloat:
    case Format::bc6h_sfloat:
    case Format::bc7_srgb:
    case Format::bc7_unorm: return TextureCompression::bc;
    case Format::astc_4x4_srgb:
    case Format::astc_4x4_unorm: return TextureCompression::astc;
    case Format::eac_rg: return TextureCompression::etc2;
    default: return TextureCompression::none;
    }
}

VkFormatFeatureFlags2 optimal_format_features(VkPhysicalDevice physical_device, Format format)
{
    VkFormatProperties3 properties3{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3,
    };
    VkFormatProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &properties3,
    };
    vkGetPhysicalDeviceFormatProperties2(physical_device, to_vk(format), &properties2);
    return properties3.optimalTilingFeatures;
}

VkBlendFactor to_vk(BlendFactor factor)
{
    switch (factor)
    {
    case BlendFactor::zero: return VK_BLEND_FACTOR_ZERO;
    case BlendFactor::one: return VK_BLEND_FACTOR_ONE;
    case BlendFactor::source_color: return VK_BLEND_FACTOR_SRC_COLOR;
    case BlendFactor::one_minus_source_color: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case BlendFactor::destination_color: return VK_BLEND_FACTOR_DST_COLOR;
    case BlendFactor::one_minus_destination_color: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case BlendFactor::source_alpha: return VK_BLEND_FACTOR_SRC_ALPHA;
    case BlendFactor::one_minus_source_alpha: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case BlendFactor::destination_alpha: return VK_BLEND_FACTOR_DST_ALPHA;
    case BlendFactor::one_minus_destination_alpha: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case BlendFactor::source_alpha_saturate: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    }
    return VK_BLEND_FACTOR_MAX_ENUM;
}

constexpr VkPipelineStageFlags2 to_vk(Stage stages)
{
    VkPipelineStageFlags2 result = 0;
    if (has_flag(stages, Stage::indirect)) result |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    if (has_flag(stages, Stage::index_input)) result |= VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT;
    if (has_flag(stages, Stage::vertex)) result |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    if (has_flag(stages, Stage::task)) result |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
    if (has_flag(stages, Stage::mesh)) result |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
    if (has_flag(stages, Stage::depth_stencil_tests)) result |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    if (has_flag(stages, Stage::fragment)) result |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
    if (has_flag(stages, Stage::color_output)) result |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (has_flag(stages, Stage::compute)) result |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    if (has_flag(stages, Stage::transfer)) result |= VK_PIPELINE_STAGE_2_COPY_BIT;
    if (has_flag(stages, Stage::host)) result |= VK_PIPELINE_STAGE_2_HOST_BIT;
    if (has_flag(stages, Stage::all_commands)) result |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    if (has_flag(stages, Stage::acceleration_structure_build)) result |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    return result;
}

static_assert(to_vk(Stage::all_commands) == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
static_assert(to_vk(Stage::task) == VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT);
static_assert(to_vk(Stage::all_commands | Stage::host) ==
              (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT));

VkAccessFlags2 to_vk(Access accesses, bool descriptor_heap)
{
    VkAccessFlags2 result = 0;
    if (has_flag(accesses, Access::transfer_read)) result |= VK_ACCESS_2_TRANSFER_READ_BIT;
    if (has_flag(accesses, Access::transfer_write)) result |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // SHADER_READ too: an acceleration structure build reads its geometry inputs (AABBs, vertices, instances) as SHADER_READ at
    // ACCELERATION_STRUCTURE_BUILD, where the storage / sampled / uniform read bits do not apply (sync validation, SDK 1.4.363)
    if (has_flag(accesses, Access::shader_read))
        result |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                  VK_ACCESS_2_UNIFORM_READ_BIT;
    if (has_flag(accesses, Access::shader_write)) result |= VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (has_flag(accesses, Access::color_read)) result |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
    if (has_flag(accesses, Access::color_write)) result |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    if (has_flag(accesses, Access::depth_stencil_read)) result |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    if (has_flag(accesses, Access::depth_stencil_write)) result |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if (has_flag(accesses, Access::indirect_read)) result |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    if (has_flag(accesses, Access::index_read)) result |= VK_ACCESS_2_INDEX_READ_BIT;
    if (has_flag(accesses, Access::host_read)) result |= VK_ACCESS_2_HOST_READ_BIT;
    if (has_flag(accesses, Access::host_write)) result |= VK_ACCESS_2_HOST_WRITE_BIT;
    if (has_flag(accesses, Access::descriptor_read)) result |= descriptor_heap
        ? VK_ACCESS_2_SAMPLER_HEAP_READ_BIT_EXT | VK_ACCESS_2_RESOURCE_HEAP_READ_BIT_EXT : VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT;
    if (has_flag(accesses, Access::acceleration_structure_read)) result |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    if (has_flag(accesses, Access::acceleration_structure_write)) result |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    return result;
}

constexpr VkBufferUsageFlags universal_buffer_usage =
    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
// Including uniform-buffer usage guarantees that the base device address can host a native heap root at offset zero.
constexpr VkBufferUsageFlags native_root_buffer_usage = universal_buffer_usage | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;

// A ray_query device's GPU heaps also hold acceleration structure build inputs and build scratch (scratch needs storage usage)
constexpr VkBufferUsageFlags ray_query_buffer_usage =
    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

constexpr VkMemoryPropertyFlags cpu_visible_memory_properties =
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

constexpr VkMemoryPropertyFlags forbidden_memory_properties =
    VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT |
    VK_MEMORY_PROPERTY_PROTECTED_BIT |
    VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD |
    VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;

bool is_usable_memory_type(const VkPhysicalDeviceMemoryProperties& properties, uint32 index)
{
    const VkMemoryType& type = properties.memoryTypes[index];
    if ((type.propertyFlags & forbidden_memory_properties) != 0)
        return false;
    return (properties.memoryHeaps[type.heapIndex].flags & VK_MEMORY_HEAP_TILE_MEMORY_BIT_QCOM) == 0;
}

constexpr VkAddressCommandFlagsKHR address_flags =
    VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR;
// A ray_query device's heaps have storage buffer usage (acceleration structure scratch): its address commands say so
constexpr VkAddressCommandFlagsKHR ray_query_address_flags = address_flags | VK_ADDRESS_COMMAND_STORAGE_BUFFER_USAGE_BIT_KHR;
} // namespace

namespace detail
{

struct DeviceFunctions
{
    PFN_vkGetDescriptorEXT get_descriptor = nullptr;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT get_descriptor_offset = nullptr;
    PFN_vkCmdBindDescriptorBuffersEXT cmd_bind_descriptor_buffers = nullptr;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT cmd_set_descriptor_offsets = nullptr;
    PFN_vkWriteSamplerDescriptorsEXT write_sampler_descriptors = nullptr;
    PFN_vkWriteResourceDescriptorsEXT write_resource_descriptors = nullptr;
    PFN_vkCmdBindSamplerHeapEXT cmd_bind_sampler_heap = nullptr;
    PFN_vkCmdBindResourceHeapEXT cmd_bind_texture_heap = nullptr;
    PFN_vkCmdPushDataEXT cmd_push_data = nullptr;
    PFN_vkCmdBindIndexBuffer3KHR cmd_bind_index_buffer = nullptr;
    PFN_vkCmdDrawIndirect2KHR cmd_draw_indirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect2KHR cmd_draw_indexed_indirect = nullptr;
    PFN_vkCmdDispatchIndirect2KHR cmd_dispatch_indirect = nullptr;
    PFN_vkCmdDrawMeshTasksEXT cmd_draw_mesh_tasks = nullptr;
    PFN_vkCmdDrawMeshTasksIndirect2EXT cmd_draw_mesh_tasks_indirect = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectEXT cmd_draw_mesh_tasks_indirect_buffer = nullptr;
    PFN_vkCmdCopyMemoryKHR cmd_copy_memory = nullptr;
    PFN_vkCmdCopyMemoryToImageKHR cmd_copy_memory_to_image = nullptr;
    PFN_vkCmdCopyImageToMemoryKHR cmd_copy_image_to_memory = nullptr;
    // DeviceCaps::ray_query
    PFN_vkGetAccelerationStructureBuildSizesKHR get_acceleration_structure_build_sizes = nullptr;
    PFN_vkCreateAccelerationStructureKHR create_acceleration_structure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroy_acceleration_structure = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR get_acceleration_structure_address = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_acceleration_structures = nullptr;
    // DeviceDesc::pipeline_executable_statistics (Vulkan, debug): VK_KHR_pipeline_executable_properties
    PFN_vkGetPipelineExecutablePropertiesKHR get_pipeline_executable_properties = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR get_pipeline_executable_statistics = nullptr;
};

struct BackingBuffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceAddress address = 0;
};

struct PresentContext;

struct DeferredSwapchainImage
{
    uint64 retire_value = 0;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

struct SwapchainDeleteQueue
{
    void push(uint64 retire_value, VkSwapchainKHR swapchain, VkImageView view) noexcept
    {
        assert(swapchain && view);
        if (count == capacity)
        {
            const size_t old_size = capacity;
            capacity = old_size == 0 ? 1 : old_size * 2;
            entries = static_cast<DeferredSwapchainImage*>(realloc(entries, capacity * sizeof(DeferredSwapchainImage)));
            for (size_t index = 0; index < first; ++index)
            {
                entries[old_size + index] = entries[index];
                entries[index] = {};
            }
        }
        if (count != 0)
        {
            const size_t back = (first + count - 1) % capacity;
            assert(entries[back].retire_value <= retire_value &&
                   "swapchain deletion retire values must be monotonic");
        }
        entries[(first + count) % capacity] = {
            .retire_value = retire_value,
            .swapchain = swapchain,
            .view = view,
        };
        ++count;
    }

    void collect(VkDevice device, uint64 completed_value) noexcept
    {
        while (count != 0 && entries[first].retire_value <= completed_value)
        {
            const DeferredSwapchainImage& entry = entries[first];
            const bool final_image = count == 1 || entries[(first + 1) % capacity].swapchain != entry.swapchain;
            vkDestroyImageView(device, entry.view, nullptr);
            if (final_image)
                vkDestroySwapchainKHR(device, entry.swapchain, nullptr);
            entries[first] = {};
            first = (first + 1) % capacity;
            --count;
        }
        if (count == 0) first = 0;
    }

    DeferredSwapchainImage* entries = nullptr;
    size_t capacity = 0;
    size_t first = 0;
    size_t count = 0;
};

struct RetiredSwapchain
{
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkImageView views[max_swapchain_images]{};
    uint32 view_count = 0;
};

} // namespace detail

struct Swapchain;

struct GpuHeapOwner
{
    Device* state = nullptr;
    detail::BackingBuffer backing;
    detail::BufferRecord* record = nullptr;
};

struct DescriptorObject
{
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32 references = 1;
};

struct TextureDescriptorHeap
{
    Device* state = nullptr;
    GpuHeap storage = {};
    byte* descriptors = nullptr;
    uint32 capacity = 0;
    DescriptorObject** objects = nullptr;
    VkDeviceSize storage_offset = 0;
};

struct SamplerDescriptorHeap
{
    Device* state = nullptr;
    GpuHeap storage = {};
    byte* descriptors = nullptr;
    uint32 capacity = 0;
    DescriptorObject** objects = nullptr;
};

struct TextureHeapOwner
{
    Device* state = nullptr;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

struct TimelineSemaphore
{
    Device* state = nullptr;
    VkSemaphore semaphore = VK_NULL_HANDLE;
};

struct CommandBuffer
{
    Device* state = nullptr;
    CommandBuffer* next = nullptr;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkCommandBuffer epilogue = VK_NULL_HANDLE;
    VkQueryPool timestamp_pool = VK_NULL_HANDLE;
    uint64** timestamp_destinations = nullptr;
    uint64* timestamp_results = nullptr;
    uint32 timestamp_count = 0;
    VkQueryPool statistics_pool = VK_NULL_HANDLE;
    PipelineStatistics** statistics_destinations = nullptr;
    uint64* statistics_results = nullptr;
    uint32 statistics_count = 0;
    bool statistics_active = false;
    VkMemoryBarrier2 pending_barrier{};
    VkImageMemoryBarrier2 acquire_barrier{};
    VkImageMemoryBarrier2 pending_initializations[8]{};
    uint32 pending_initialization_count = 0;
    Swapchain* swapchain = nullptr;
    bool submitted = false;
    bool has_epilogue = false;
    TextureDescriptorHeap* texture_descriptors = nullptr;
    SamplerDescriptorHeap* sampler_descriptors = nullptr;
    VkQueueFlags queue_flags = 0;
};

struct CommandPool
{
    Device* state = nullptr;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    CommandBuffer* first = nullptr;
    CommandBuffer* last = nullptr;
    CommandBuffer* next_buffer = nullptr;
    bool timestamps = false;
    VkQueueFlags queue_flags = 0;
};

namespace detail
{

struct Queue
{
    VkQueue queue = VK_NULL_HANDLE;
    uint32 family_index = 0;
    bool timestamps = false;
    VkQueueFlags flags = 0;
    VkCommandBufferSubmitInfo* command_submit_infos = nullptr;
    size_t command_submit_capacity = 0;
    VkSemaphoreSubmitInfo* wait_submit_infos = nullptr;
    size_t wait_submit_capacity = 0;
};

struct PresentContext
{
    VkSemaphore acquired = VK_NULL_HANDLE;
    VkSemaphore rendered = VK_NULL_HANDLE;
    VkFence presented = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    bool present_pending = false;
};

} // namespace detail

struct Device
{
    // DeviceDesc::pipeline_executable_statistics: each pipeline is created with CAPTURE_STATISTICS and its executables' statistics go
    // to stderr
    bool pipeline_statistics = false;
    // Driver workaround (docs/repro-queue-device-lost.md): with several queue families, queue submissions and presents take this lock
    bool serialize_submissions = false;
    uint32 submission_lock = 0;
    // get_pipeline_stats: the PSOs created and the driver's creation nanoseconds (atomic adds: creation may be concurrent)
    uint64 pipelines_created = 0;
    uint64 pipeline_create_ns = 0;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger = VK_NULL_HANDLE;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_debug_messenger = nullptr;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    detail::Queue* queues = nullptr;
    uint32 queue_count = 0;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    uint32 queue_families[queue_type_count]{};
    uint32 queue_family_count = 0;
    uint32 timestamp_query_count = 0;
    uint32 statistics_query_count = 0; // Zero: pipeline statistics disabled or unsupported
    VkPhysicalDeviceMemoryProperties memory_properties{};
    VkPhysicalDeviceProperties physical_properties{};
    VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceDescriptorBufferPropertiesEXT descriptor_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
    VkDescriptorSetLayout descriptor_layouts[4]{};
    VkDeviceSize descriptor_offsets[3]{};
    uint32 descriptor_counts[3]{};
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    // begin_native_commands on a descriptor heap device: an empty classic descriptor set it binds, so a native library starts in the
    // classic model (made at the first native commands)
    VkDescriptorSetLayout native_set_layout = VK_NULL_HANDLE;
    VkPipelineLayout native_pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool native_pool = VK_NULL_HANDLE;
    VkDescriptorSet native_set = VK_NULL_HANDLE;
    bool descriptor_heap = false;
    bool swapchain_maintenance = false;
    PFN_vkGetSwapchainTimeDomainPropertiesEXT get_time_domains = nullptr;
    uint64 present_interval_ns = 0;
    uint64 max_timeline_value_difference = 0;
    uint64 texture_heap_alignment = 16;
    uint32 texture_memory_type = VK_MAX_MEMORY_TYPES;
    detail::DeviceFunctions fn;
    detail::BufferAddressMap* buffer_map = nullptr;
    VkBufferUsageFlags gpu_heap_usage = universal_buffer_usage; // | ray_query_buffer_usage on a ray_query device
    VkDeviceSize scratch_alignment = 0; // minAccelerationStructureScratchOffsetAlignment
    VkAddressCommandFlagsKHR address_flags = gpu::address_flags; // ray_query_address_flags on a ray_query device
    // VK_KHR_calibrated_timestamps (or the EXT): the GPU timestamp and a host clock read together
    PFN_vkGetCalibratedTimestampsKHR get_calibrated_timestamps = nullptr;
    VkTimeDomainKHR host_time_domain = VK_TIME_DOMAIN_DEVICE_KHR;
    // VK_EXT_debug_utils command labels, for tools (Nsight, RenderDoc); null without the extension
    PFN_vkCmdBeginDebugUtilsLabelEXT cmd_begin_label = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT cmd_end_label = nullptr;
    // VK_NV_device_diagnostic_checkpoints (DeviceDesc::gpu_checkpoints): each debug label's begin also sets a checkpoint whose marker
    // is its name's index here plus one; on a lost device the last checkpoints each queue reached are reported (the pass the GPU hung in)
    PFN_vkCmdSetCheckpointNV cmd_set_checkpoint = nullptr;
    PFN_vkGetQueueCheckpointDataNV get_checkpoint_data = nullptr;
    PFN_vkCmdSetComputeOccupancyPriorityNV cmd_set_compute_occupancy_priority = nullptr;
    static constexpr uint32 checkpoint_name_capacity = 256;
    static constexpr uint32 checkpoint_name_bytes = 64;
    // Pools record concurrently: the names below checkpoint_name_count (published with a release store) are whole; a new name is
    // written under checkpoint_name_lock (begin_debug_label)
    char checkpoint_names[checkpoint_name_capacity][checkpoint_name_bytes]{};
    uint32 checkpoint_name_count = 0;
    uint32 checkpoint_name_lock = 0;
    DeviceCaps caps;
    VkFormatFeatureFlags2 format_features[format_count]{};
    bool texture_compression_etc2 = false;
    bool swapchain_color_space_enabled = false;
    VkSemaphore presentation_retirement = VK_NULL_HANDLE;
    uint64 presentation_retirement_value = 0;
    uint64 completed_presentation_retirement = 0;
    detail::SwapchainDeleteQueue swapchain_delete_queue;
    detail::PresentContext present_contexts[max_swapchain_images]{};
    detail::RetiredSwapchain retired_swapchains[max_swapchain_images]{};
    Swapchain* swapchain = nullptr;
    Swapchain* acquired_swapchain = nullptr;
    uint32 present_context_count = 0;
    uint32 next_present_context = 0;

    ~Device();

    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] bool find_memory_type(uint32 bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkDeviceSize minimum_heap_size,
                                        uint32& output, VkMemoryPropertyFlags avoided = 0) const noexcept
    {
        bool has_best = false;
        bool best_is_avoided = false;
        uint32 best = 0;
        uint32 best_score = 0;
        VkDeviceSize best_heap_size = 0;
        for (uint32 i = 0; i < memory_properties.memoryTypeCount; ++i)
        {
            if ((bits & (1u << i)) == 0)
                continue;
            const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
            if ((flags & required) != required)
                continue;
            if (!is_usable_memory_type(memory_properties, i))
                continue;
            const VkMemoryHeap& heap = memory_properties.memoryHeaps[memory_properties.memoryTypes[i].heapIndex];
            if (heap.size < minimum_heap_size)
            {
                continue;
            }
            const bool is_avoided = (flags & avoided) != 0;
            const uint32 score = static_cast<uint32>(detail::popcount(flags & preferred));
            if (!has_best || (best_is_avoided && !is_avoided) ||
                (best_is_avoided == is_avoided &&
                 (score > best_score || (score == best_score && heap.size > best_heap_size))))
            {
                best = i;
                has_best = true;
                best_is_avoided = is_avoided;
                best_score = score;
                best_heap_size = heap.size;
            }
        }
        if (!has_best)
            return false;
        output = best;
        return true;
    }

    bool create_backing_buffer(detail::BackingBuffer& output, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required,
                               VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided = 0) const noexcept
    {
        output = {};
        detail::BackingBuffer result{};
        const VkBufferCreateInfo buffer_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = size,
            .usage = usage,
            .sharingMode = queue_family_count > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = queue_family_count,
            .pQueueFamilyIndices = queue_families,
        };
        if (error_from_vk(vkCreateBuffer(device, &buffer_info, nullptr, &result.buffer), "vkCreateBuffer", size) != Error::none) return false;

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, result.buffer, &requirements);
        uint32 memory_type = 0;
        const bool has_memory_type = find_memory_type(
            requirements.memoryTypeBits, required, preferred,
            requirements.size, memory_type, avoided);
        if (!has_memory_type)
        {
            if (error_callback)
            {
                char message[256];
                snprintf(message, sizeof(message), "No compatible %s GPU memory heap can hold %.2f MiB.",
                    (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? "CPU-visible" : "device-local",
                    double(requirements.size) / (1024.0 * 1024.0));
                error_callback(message, false);
            }
            vkDestroyBuffer(device, result.buffer, nullptr);
            return false;
        }

        const VkMemoryAllocateFlagsInfo flags_info{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const VkMemoryAllocateInfo allocate_info{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &flags_info,
            .allocationSize = requirements.size,
            .memoryTypeIndex = memory_type,
        };
        const char* operation = (required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            ? "vkAllocateMemory (CPU-visible GPU heap)" : "vkAllocateMemory (GPU-only heap)";
        if (error_from_vk(vkAllocateMemory(device, &allocate_info, nullptr, &result.memory), operation, requirements.size) != Error::none)
        {
            vkDestroyBuffer(device, result.buffer, nullptr);
            return false;
        }
        if (error_from_vk(vkBindBufferMemory(device, result.buffer, result.memory, 0), "vkBindBufferMemory", requirements.size) != Error::none)
        {
            vkDestroyBuffer(device, result.buffer, nullptr);
            vkFreeMemory(device, result.memory, nullptr);
            return false;
        }

        if ((required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0)
        {
            if (error_from_vk(vkMapMemory(device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory", requirements.size) != Error::none)
            {
                vkDestroyBuffer(device, result.buffer, nullptr);
                vkFreeMemory(device, result.memory, nullptr);
                return false;
            }
        }

        const VkBufferDeviceAddressInfo address_info{
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = result.buffer,
        };
        result.address = vkGetBufferDeviceAddress(device, &address_info);
        output = result;
        return true;
    }

    [[nodiscard]] GpuHeap allocate_gpu_heap(VkDeviceSize size, MemoryType memory) noexcept;
    [[nodiscard]] GpuHeap allocate_descriptor_heap(VkDeviceSize size, DescriptorHeapType type) noexcept;
    [[nodiscard]] uint64 next_presentation_retirement() noexcept;
    void poll_presentation_retirement() noexcept;
    void wait_presentation_retirement(uint64 value) noexcept;
    [[nodiscard]] Error create_present_context(detail::PresentContext& context) noexcept;
    void destroy_present_context(detail::PresentContext& context) noexcept;
    void finish_present_context(detail::PresentContext& context) noexcept;
    void wait_present_context(detail::PresentContext& context) noexcept;
    void poll_present_contexts() noexcept;
    void queue_retired_swapchain(detail::RetiredSwapchain& retired) noexcept;
    void drain_contexts() noexcept;

};

namespace
{

VkMemoryRequirements buffer_memory_requirements(Device& device, VkBufferUsageFlags usage) noexcept
{
    const VkBufferCreateInfo buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = 1,
        .usage = usage,
        .sharingMode = device.queue_family_count > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = device.queue_family_count,
        .pQueueFamilyIndices = device.queue_families,
    };
    const VkDeviceBufferMemoryRequirements requirements_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS,
        .pCreateInfo = &buffer_info,
    };
    VkMemoryRequirements2 requirements{
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    };
    vkGetDeviceBufferMemoryRequirements(device.device, &requirements_info, &requirements);
    return requirements.memoryRequirements;
}

bool supports_gpu_heap_memory(Device& device) noexcept
{
    const VkMemoryRequirements ordinary = buffer_memory_requirements(device, device.descriptor_heap ? native_root_buffer_usage : universal_buffer_usage);
    uint32 memory_type = 0;
    if (!device.find_memory_type(ordinary.memoryTypeBits, cpu_visible_memory_properties, 0, ordinary.size, memory_type) ||
        !device.find_memory_type(ordinary.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, ordinary.size, memory_type,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
    {
        return false;
    }
    if (device.descriptor_heap)
    {
        const VkMemoryRequirements descriptor = buffer_memory_requirements(device, universal_buffer_usage | VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT);
        return device.find_memory_type(descriptor.memoryTypeBits, cpu_visible_memory_properties, 0, descriptor.size, memory_type);
    }
    for (VkBufferUsageFlags usage : {VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT, VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT})
    {
        const VkMemoryRequirements descriptor = buffer_memory_requirements(device, VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | usage);
        if (!device.find_memory_type(descriptor.memoryTypeBits, cpu_visible_memory_properties, 0, descriptor.size, memory_type)) return false;
    }
    return true;
}

bool fits_image_format_properties(const VkImageCreateInfo& image_info, const VkImageFormatProperties& properties) noexcept
{
    return image_info.extent.width <= properties.maxExtent.width &&
           image_info.extent.height <= properties.maxExtent.height &&
           image_info.extent.depth <= properties.maxExtent.depth &&
           image_info.mipLevels <= properties.maxMipLevels &&
           image_info.arrayLayers <= properties.maxArrayLayers &&
           (properties.sampleCounts & image_info.samples) != 0;
}

bool supports_image_create_info(Device& device, const VkImageCreateInfo& image_info, VkImageFormatProperties* output = nullptr) noexcept
{
    const VkPhysicalDeviceImageFormatInfo2 format_info{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .format = image_info.format,
        .type = image_info.imageType,
        .tiling = image_info.tiling,
        .usage = image_info.usage,
        .flags = image_info.flags,
    };
    VkImageFormatProperties2 properties{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
    };
    const VkResult result = vkGetPhysicalDeviceImageFormatProperties2(device.physical_device, &format_info, &properties);
    if (result == VK_ERROR_FORMAT_NOT_SUPPORTED)
        return false;
    if (error_from_vk(result, "vkGetPhysicalDeviceImageFormatProperties2") != Error::none) return false;
    if (output)
        *output = properties.imageFormatProperties;
    return fits_image_format_properties(image_info, properties.imageFormatProperties);
}

VkMemoryRequirements image_memory_requirements(Device& device, const VkImageCreateInfo& image_info) noexcept
{
    const VkDeviceImageMemoryRequirements requirements_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
        .pCreateInfo = &image_info,
    };
    VkMemoryRequirements2 requirements{
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    };
    vkGetDeviceImageMemoryRequirements(device.device, &requirements_info, &requirements);
    return requirements.memoryRequirements;
}

void include_texture_heap_alignment(Device& device, const VkMemoryRequirements& requirements) noexcept
{
    if (requirements.alignment > device.texture_heap_alignment)
        device.texture_heap_alignment = requirements.alignment;
}

bool select_texture_memory_type(Device& device) noexcept
{
    const VkFormatFeatureFlags2 color_features = device.format_features[static_cast<uint32>(Format::rgba8_unorm)];
    if ((color_features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) == 0)
        return false;
    // Probes cover DCC-capable color, broad 3D, and sampled depth layouts.
    // Resource Memory Association makes the color mask common to ordinary optimal-tiled images. Intersect every public depth/stencil format below.
    const uint32 probe_2d_size = device.physical_properties.limits.maxImageDimension2D < 2048
                                       ? device.physical_properties.limits.maxImageDimension2D
                                       : 2048;
    VkImageUsageFlags color_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    if ((color_features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) != 0)
        color_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = {.width = probe_2d_size, .height = probe_2d_size, .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = color_usage,
        .sharingMode = device.queue_family_count > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = device.queue_family_count,
        .pQueueFamilyIndices = device.queue_families,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (!supports_image_create_info(device, image_info))
    {
        image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        if (!supports_image_create_info(device, image_info))
            return false;
    }
    const VkMemoryRequirements color_requirements = image_memory_requirements(device, image_info);
    uint32 memory_type_bits = color_requirements.memoryTypeBits;
    include_texture_heap_alignment(device, color_requirements);

    // Multisample probes at the highest supported count; their placements can need a larger alignment.
    const VkPhysicalDeviceLimits& limits = device.physical_properties.limits;
    const VkSampleCountFlags color_samples = limits.framebufferColorSampleCounts & limits.sampledImageColorSampleCounts & 15u;
    const VkSampleCountFlags depth_samples = limits.framebufferDepthSampleCounts & limits.sampledImageDepthSampleCounts & 15u;
    const VkImageCreateInfo multisample_probes[]{
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {.width = probe_2d_size, .height = probe_2d_size, .depth = 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = static_cast<VkSampleCountFlagBits>(1u << (31u - detail::count_leading_zeros(color_samples))),
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .sharingMode = image_info.sharingMode,
            .queueFamilyIndexCount = image_info.queueFamilyIndexCount,
            .pQueueFamilyIndices = image_info.pQueueFamilyIndices,
        },
        {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_D32_SFLOAT,
            .extent = {.width = probe_2d_size, .height = probe_2d_size, .depth = 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = static_cast<VkSampleCountFlagBits>(1u << (31u - detail::count_leading_zeros(depth_samples))),
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            .sharingMode = image_info.sharingMode,
            .queueFamilyIndexCount = image_info.queueFamilyIndexCount,
            .pQueueFamilyIndices = image_info.pQueueFamilyIndices,
        },
    };
    for (const VkImageCreateInfo& probe : multisample_probes)
    {
        if (probe.samples == VK_SAMPLE_COUNT_1_BIT || !supports_image_create_info(device, probe))
            continue;
        const VkMemoryRequirements requirements = image_memory_requirements(device, probe);
        memory_type_bits &= requirements.memoryTypeBits;
        include_texture_heap_alignment(device, requirements);
    }

    constexpr TextureUsage broad_texture_usage = TextureUsage::sampled | TextureUsage::storage | TextureUsage::transfer_destination;
    const VkFormatFeatureFlags2 broad_features = device.format_features[static_cast<uint32>(Format::rgba32_float)];
    const VkFormatFeatureFlags2 broad_required_features = required_format_features(broad_texture_usage);
    if ((broad_features & broad_required_features) == broad_required_features)
    {
        const uint32 probe_3d_size = device.physical_properties.limits.maxImageDimension3D < 2048
                                           ? device.physical_properties.limits.maxImageDimension3D
                                           : 2048;
        image_info.imageType = VK_IMAGE_TYPE_3D;
        image_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        image_info.extent = {.width = probe_3d_size, .height = probe_3d_size, .depth = probe_3d_size < 4 ? probe_3d_size : 4};
        image_info.mipLevels = (32u - detail::count_leading_zeros(probe_3d_size));
        image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (supports_image_create_info(device, image_info))
            include_texture_heap_alignment(device, image_memory_requirements(device, image_info));
    }

    constexpr Format depth_stencil_formats[]{
        Format::d16_unorm,
        Format::d24_unorm_s8_uint,
        Format::d32_float,
        Format::s8_uint,
        Format::d32_float_s8_uint,
    };
    const VkFormatFeatureFlags2 storage_features = required_format_features(TextureUsage::storage);
    for (Format format : depth_stencil_formats)
    {
        const VkFormatFeatureFlags2 features = device.format_features[static_cast<uint32>(format)];
        const bool combined = has_depth_aspect(format) && has_stencil_aspect(format);
        VkImageUsageFlags compatibility_usage = 0;
        if ((features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) != 0) compatibility_usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        else if ((features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) != 0) compatibility_usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        else if ((features & storage_features) == storage_features) compatibility_usage = VK_IMAGE_USAGE_STORAGE_BIT;
        else if (!combined && (features & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT) != 0) compatibility_usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        else if (!combined && (features & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT) != 0) compatibility_usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (compatibility_usage != 0)
        {
            image_info.imageType = VK_IMAGE_TYPE_2D;
            image_info.format = to_vk(format);
            image_info.extent = {.width = 1, .height = 1, .depth = 1};
            image_info.mipLevels = 1;
            image_info.usage = compatibility_usage;
            VkImageFormatProperties compatibility_properties{};
            if (supports_image_create_info(device, image_info, &compatibility_properties))
            {
                image_info.extent = {.width = 512, .height = 512, .depth = 1};
                if ((features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT) != 0 && (features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) != 0)
                    image_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;

                bool supported = image_info.usage == compatibility_usage
                                     ? fits_image_format_properties(image_info, compatibility_properties)
                                     : supports_image_create_info(device, image_info);
                if (!supported && image_info.usage != compatibility_usage)
                {
                    image_info.usage = compatibility_usage;
                    supported = fits_image_format_properties(image_info, compatibility_properties);
                }
                if (!supported)
                {
                    image_info.extent = {.width = 1, .height = 1, .depth = 1};
                    image_info.usage = compatibility_usage;
                }

                const VkMemoryRequirements requirements = image_memory_requirements(device, image_info);
                memory_type_bits &= requirements.memoryTypeBits;
                include_texture_heap_alignment(device, requirements);
            }
        }
    }
    return device.find_memory_type(memory_type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 1, device.texture_memory_type,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
}

void destroy_owned_swapchain(Device& device) noexcept;

} // namespace

Device::~Device()
{
    assert(!acquired_swapchain && "device destroyed while a swapchain image is acquired");
    if (device)
    {
        drain_contexts();
        destroy_owned_swapchain(*this);
        swapchain_delete_queue.collect(device, completed_presentation_retirement);
        assert(swapchain_delete_queue.count == 0);
    }
    if (device && presentation_retirement) vkDestroySemaphore(device, presentation_retirement, nullptr);
    for (uint32 index = 0; index < queue_count; ++index)
    {
        free(queues[index].command_submit_infos);
        free(queues[index].wait_submit_infos);
    }
    delete[] queues;
    delete buffer_map;
    free(swapchain_delete_queue.entries);
    for (uint32 index = 0; index < present_context_count; ++index)
    {
        destroy_present_context(present_contexts[index]);
    }
    if (device && pipeline_layout) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
    if (device && native_pool) vkDestroyDescriptorPool(device, native_pool, nullptr);
    if (device && native_pipeline_layout) vkDestroyPipelineLayout(device, native_pipeline_layout, nullptr);
    if (device && native_set_layout) vkDestroyDescriptorSetLayout(device, native_set_layout, nullptr);
    for (VkDescriptorSetLayout layout : descriptor_layouts)
        if (device && layout) vkDestroyDescriptorSetLayout(device, layout, nullptr);
    if (device) vkDestroyDevice(device, nullptr);
    if (instance && surface) vkDestroySurfaceKHR(instance, surface, nullptr);
    if (instance && debug_messenger && destroy_debug_messenger) destroy_debug_messenger(instance, debug_messenger, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
}

namespace
{

const char* checkpoint_stage_name(VkPipelineStageFlagBits stage) noexcept
{
    switch (stage)
    {
    case VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: return "started (top of pipe)";
    case VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: return "finished before it (bottom of pipe)";
    default: return "another stage";
    }
}

// The checkpoint names published so far (acquire: each name below the count is whole)
uint32 published_checkpoint_names(const Device* device) noexcept
{
#if defined(_MSC_VER) && !defined(__clang__)
    return static_cast<uint32>(_InterlockedOr(reinterpret_cast<volatile long*>(const_cast<uint32*>(&device->checkpoint_name_count)), 0));
#else
    return __atomic_load_n(&device->checkpoint_name_count, __ATOMIC_ACQUIRE);
#endif
}

// A lost device, in every build (assert_vk is silent in release builds): the last checkpoints each queue reached (the debug labels'
// begins, VK_NV_device_diagnostic_checkpoints), then the fatal report and abort; other failures keep assert_vk's behavior. Every
// submission, present and wait of the backend checks its result here
void check_device_result(Device* device, VkResult result, const char* operation) noexcept
{
    if (result != VK_ERROR_DEVICE_LOST)
    {
        assert_vk(result);
        return;
    }
    if (error_callback && device->get_checkpoint_data)
    {
        for (uint32 queue_index = 0; queue_index < device->queue_count; ++queue_index)
        {
            VkCheckpointDataNV checkpoints[16];
            for (VkCheckpointDataNV& checkpoint : checkpoints) checkpoint = {.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV};
            uint32 count = 16;
            device->get_checkpoint_data(device->queues[queue_index].queue, &count, checkpoints);
            for (uint32 index = 0; index < count; ++index)
            {
                const uintptr marker = reinterpret_cast<uintptr>(checkpoints[index].pCheckpointMarker);
                const char* name = marker >= 1 && marker <= published_checkpoint_names(device) ? device->checkpoint_names[marker - 1] : "(none)";
                char message[256];
                snprintf(message, sizeof(message), "lost device, queue %u: the last checkpoint %s: %s", queue_index,
                         checkpoint_stage_name(checkpoints[index].stage), name);
                error_callback(message, false);
            }
            if (count == 0)
            {
                char message[128];
                snprintf(message, sizeof(message), "lost device, queue %u: no checkpoint data", queue_index);
                error_callback(message, false);
            }
        }
    }
    abort_vk_failure(result, operation);
}

uint64 query_timeline_value(const TimelineSemaphore& semaphore) noexcept
{
    uint64 value = 0;
    check_device_result(semaphore.state, vkGetSemaphoreCounterValue(semaphore.state->device, semaphore.semaphore, &value),
                        "vkGetSemaphoreCounterValue");
    return value;
}

} // namespace

void Device::poll_presentation_retirement() noexcept
{
    if (!presentation_retirement || completed_presentation_retirement == presentation_retirement_value)
        return;
    uint64 completed = 0;
    check_device_result(this, vkGetSemaphoreCounterValue(device, presentation_retirement, &completed), "vkGetSemaphoreCounterValue");
    assert(completed >= completed_presentation_retirement && completed <= presentation_retirement_value);
    if (completed == completed_presentation_retirement)
        return;
    completed_presentation_retirement = completed;
    swapchain_delete_queue.collect(device, completed_presentation_retirement);
}

void Device::wait_presentation_retirement(uint64 value) noexcept
{
    assert(value <= presentation_retirement_value);
    if (value <= completed_presentation_retirement)
    {
        swapchain_delete_queue.collect(device, completed_presentation_retirement);
        return;
    }
    const VkSemaphoreWaitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &presentation_retirement,
        .pValues = &value,
    };
    check_device_result(this, vkWaitSemaphores(device, &wait_info, ~uint64{0}), "vkWaitSemaphores (presentation retirement)");
    completed_presentation_retirement = value;
    swapchain_delete_queue.collect(device, completed_presentation_retirement);
}

uint64 Device::next_presentation_retirement() noexcept
{
    const uint64 next = presentation_retirement_value + 1;
    if (next - completed_presentation_retirement > max_timeline_value_difference)
    {
        poll_presentation_retirement();
        if (next - completed_presentation_retirement > max_timeline_value_difference)
            wait_presentation_retirement(next - max_timeline_value_difference);
        assert(next - completed_presentation_retirement <= max_timeline_value_difference);
    }
    presentation_retirement_value = next;
    return next;
}

Error Device::create_present_context(detail::PresentContext& context) noexcept
{
    assert(!context.acquired && !context.rendered && !context.presented && !context.swapchain && !context.present_pending);
    const VkSemaphoreCreateInfo semaphore_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };
    Error error = error_from_vk(vkCreateSemaphore(device, &semaphore_info, nullptr, &context.acquired), "vkCreateSemaphore (acquire)");
    if (error != Error::none)
        return error;
    error = error_from_vk(vkCreateSemaphore(device, &semaphore_info, nullptr, &context.rendered), "vkCreateSemaphore (render)");
    if (error != Error::none)
    {
        destroy_present_context(context);
        return error;
    }
    const VkFenceCreateInfo fence_info{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    error = error_from_vk(vkCreateFence(device, &fence_info, nullptr, &context.presented), "vkCreateFence");
    if (error != Error::none) destroy_present_context(context);
    return error;
}

void Device::destroy_present_context(detail::PresentContext& context) noexcept
{
    assert(!context.present_pending);
    if (device && context.acquired) vkDestroySemaphore(device, context.acquired, nullptr);
    if (device && context.rendered) vkDestroySemaphore(device, context.rendered, nullptr);
    if (device && context.presented) vkDestroyFence(device, context.presented, nullptr);
    context = {};
}

void Device::finish_present_context(detail::PresentContext& context) noexcept
{
    assert(!context.present_pending && context.swapchain);
    const VkSwapchainKHR completed_swapchain = context.swapchain;
    context.swapchain = VK_NULL_HANDLE;
    for (detail::RetiredSwapchain& retired : retired_swapchains)
    {
        if (retired.handle != completed_swapchain)
            continue;
        for (const detail::PresentContext& pending : present_contexts)
        {
            if (pending.present_pending && pending.swapchain == completed_swapchain)
                return;
        }
        queue_retired_swapchain(retired);
        return;
    }
}

void Device::wait_present_context(detail::PresentContext& context) noexcept
{
    if (!context.present_pending)
        return;
    check_device_result(this, vkWaitForFences(device, 1, &context.presented, VK_TRUE, ~uint64{0}), "vkWaitForFences (present)");
    context.present_pending = false;
    finish_present_context(context);
}

void Device::poll_present_contexts() noexcept
{
    for (uint32 index = 0; index < present_context_count; ++index)
    {
        detail::PresentContext& context = present_contexts[index];
        if (!context.present_pending)
            continue;
        const VkResult result = vkGetFenceStatus(device, context.presented);
        if (result == VK_NOT_READY)
            continue;
        check_device_result(this, result, "vkGetFenceStatus (present)");
        context.present_pending = false;
        finish_present_context(context);
    }
}

void Device::queue_retired_swapchain(detail::RetiredSwapchain& retired) noexcept
{
    assert(retired.handle && retired.view_count != 0);
    for (uint32 index = 0; index < retired.view_count; ++index)
    {
        const VkImageView view = retired.views[index];
        assert(view);
        swapchain_delete_queue.push(presentation_retirement_value, retired.handle, view);
    }
    retired = {};
    swapchain_delete_queue.collect(device, completed_presentation_retirement);
}

void Device::drain_contexts() noexcept
{
    wait_presentation_retirement(presentation_retirement_value);
    for (uint32 index = 0; index < present_context_count; ++index)
    {
        wait_present_context(present_contexts[index]);
    }
    for (const detail::RetiredSwapchain& retired : retired_swapchains)
    {
        assert(!retired.handle);
    }
    swapchain_delete_queue.collect(device, completed_presentation_retirement);
}

GpuHeap Device::allocate_gpu_heap(VkDeviceSize size, MemoryType memory) noexcept
{
    VkMemoryPropertyFlags required = 0;
    VkMemoryPropertyFlags preferred = 0;
    VkMemoryPropertyFlags avoided = 0;
    switch (memory)
    {
    case MemoryType::cpu_visible:
        required = cpu_visible_memory_properties;
        break;
    case MemoryType::gpu_only:
        required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        avoided = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        break;
    case MemoryType::readback:
        required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        break;
    default:
        assert(false && "create_gpu_heap received an invalid memory type");
        return {};
    }

    GpuHeapOwner* heap = new GpuHeapOwner{.state = this};
    // gpu_heap_usage adds the acceleration structure build inputs on a ray-query device
    const VkBufferUsageFlags usage = (descriptor_heap ? native_root_buffer_usage : universal_buffer_usage) | gpu_heap_usage;
    if (!create_backing_buffer(heap->backing, size, usage, required, preferred, avoided))
    {
        delete heap;
        return {};
    }
    if (buffer_map) heap->record = buffer_map->insert(heap->backing.address, size, reinterpret_cast<uintptr>(heap->backing.buffer));
    return {
        .range = {
            .cpu = static_cast<byte*>(heap->backing.mapped),
            .gpu = reinterpret_cast<byte*>(static_cast<uintptr>(heap->backing.address)),
            .size = size,
        },
        .owner = heap,
    };
}

GpuHeap Device::allocate_descriptor_heap(VkDeviceSize size, DescriptorHeapType type) noexcept
{
    if (!descriptor_heap)
    {
        GpuHeapOwner* heap = new GpuHeapOwner{.state = this};
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | (type == DescriptorHeapType::texture
            ? VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT : VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT);
        const VkDeviceSize alignment = descriptor_properties.descriptorBufferOffsetAlignment;
        if (!create_backing_buffer(heap->backing, size + alignment - 1, usage, cpu_visible_memory_properties, 0))
        {
            delete heap;
            return {};
        }
        const VkDeviceAddress address = align_up(heap->backing.address, alignment);
        return {.range = {.cpu = static_cast<byte*>(heap->backing.mapped) + address - heap->backing.address,
                          .gpu = reinterpret_cast<byte*>(static_cast<uintptr>(address)), .size = size}, .owner = heap};
    }
    const VkDeviceSize resource_alignment = heap_properties.imageDescriptorAlignment > heap_properties.bufferDescriptorAlignment
                                                ? heap_properties.imageDescriptorAlignment
                                                : heap_properties.bufferDescriptorAlignment;
    const VkDeviceSize reserved_alignment = type == DescriptorHeapType::texture ? resource_alignment : heap_properties.samplerDescriptorAlignment;
    const VkDeviceSize heap_alignment = type == DescriptorHeapType::texture ? heap_properties.resourceHeapAlignment : heap_properties.samplerHeapAlignment;
    const VkDeviceSize reserved_size = type == DescriptorHeapType::texture
        ? heap_properties.minResourceHeapReservedRange : heap_properties.minSamplerHeapReservedRange;

    const VkDeviceSize reserved_offset = align_up(size, reserved_alignment);
    const VkDeviceSize bind_size = reserved_offset + reserved_size;
    const VkDeviceSize allocation_alignment = heap_alignment > gpu_allocation_alignment ? heap_alignment : gpu_allocation_alignment;
    const VkDeviceSize alignment_padding = allocation_alignment - 1;
    const VkDeviceSize backing_size = bind_size + alignment_padding;

    GpuHeapOwner* heap = new GpuHeapOwner{.state = this};
    if (!create_backing_buffer(heap->backing, backing_size, universal_buffer_usage | VK_BUFFER_USAGE_DESCRIPTOR_HEAP_BIT_EXT, cpu_visible_memory_properties, 0))
    {
        delete heap;
        return {};
    }

    const VkDeviceAddress gpu_address = align_up(heap->backing.address, allocation_alignment);
    const VkDeviceSize allocation_offset = gpu_address - heap->backing.address;
    return {
        .range = {
            .cpu = static_cast<byte*>(heap->backing.mapped) + allocation_offset,
            .gpu = reinterpret_cast<byte*>(static_cast<uintptr>(gpu_address)),
            .size = size,
        },
        .owner = heap,
    };
}

struct Texture
{
    Device* state = nullptr;
    VkImage image = VK_NULL_HANDLE;
    uint32 width = 0;
    uint32 height = 0;
    uint32 depth = 0;
    uint32 layer_count = 0;
    uint32 sample_count = 1;
    TextureType type = TextureType::two_d;
    Format format = Format::rgba8_unorm;
    bool mutable_format = false;
    bool srgb_views = false;
    bool external = false; // create_external_texture: the image belongs to someone else

    ~Texture()
    {
        if (!external) vkDestroyImage(state->device, image, nullptr);
    }
};

struct RenderView
{
    Device* state = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    uint32 width = 0;
    uint32 height = 0;
    bool swapchain_view = false;
};

struct Swapchain
{
    Device* state = nullptr;
    VkSwapchainKHR handle = VK_NULL_HANDLE;
    VkImage images[max_swapchain_images]{};
    VkSemaphore rendered[max_swapchain_images]{};
    RenderView render_views[max_swapchain_images]{};
    bool initialized[max_swapchain_images]{};
    uint32 image_count = 0;
    uint32 image_index = 0;
    uint32 width = 0;
    uint32 height = 0;
    Format format = Format::bgra8_srgb;
    VkColorSpaceKHR color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    bool relative_present = false;
    uint64 time_domain_id = 0;
    VkSurfaceTransformFlagBitsKHR transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkCompositeAlphaFlagBitsKHR composite_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    detail::PresentContext* present_context = nullptr;
    CommandBuffer* transition_commands = nullptr;
    bool acquired = false;
    bool recreate_required = false;

    Swapchain() = default;
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;
};

struct PSO
{
    Device* state = nullptr;
    VkPipeline pso = VK_NULL_HANDLE;
    VkPipelineBindPoint bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS;

    ~PSO()
    {
        if (state && pso) vkDestroyPipeline(state->device, pso, nullptr);
    }
};

namespace
{

void record_image_barriers(VkCommandBuffer command_buffer, Span<const VkImageMemoryBarrier2> barriers) noexcept
{
    assert(command_buffer && barriers.data && barriers.size != 0);
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .imageMemoryBarrierCount = static_cast<uint32>(barriers.size),
        .pImageMemoryBarriers = barriers.data,
    };
    vkCmdPipelineBarrier2(command_buffer, &dependency);
}

void flush_barriers(CommandBuffer* commands) noexcept
{
    VkImageMemoryBarrier2 images[9];
    uint32 image_count = 0;
    if (commands->acquire_barrier.image) images[image_count++] = commands->acquire_barrier;
    for (uint32 i = 0; i < commands->pending_initialization_count; ++i) images[image_count++] = commands->pending_initializations[i];
    if (!commands->pending_barrier.sType && image_count == 0) return;
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = commands->pending_barrier.sType ? 1u : 0u,
        .pMemoryBarriers = &commands->pending_barrier,
        .imageMemoryBarrierCount = image_count,
        .pImageMemoryBarriers = images,
    };
    vkCmdPipelineBarrier2(commands->command_buffer, &dependency);
    commands->pending_barrier = {};
    commands->acquire_barrier = {};
    commands->pending_initialization_count = 0;
}

void make_heap_bind_info(GpuRange heap, VkDeviceSize reserved_alignment, VkDeviceSize reserved_size, VkBindHeapInfoEXT& output) noexcept
{
    const VkDeviceSize reserved_offset = align_up<VkDeviceSize>(heap.size, reserved_alignment);
    output = {
        .sType = VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT,
        .heapRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(heap.gpu)),
            .size = reserved_offset + reserved_size,
        },
        .reservedRangeOffset = reserved_offset,
        .reservedRangeSize = reserved_size,
    };
}

Error enumerate_device_extensions(VkPhysicalDevice physical_device, Span<VkExtensionProperties> values, uint32& count) noexcept
{
    count = static_cast<uint32>(values.size);
    const VkResult result = vkEnumerateDeviceExtensionProperties(physical_device, nullptr, &count, values.data);
    return result == VK_INCOMPLETE ? Error::unsupported : error_from_vk(result, "vkEnumerateDeviceExtensionProperties");
}

Error enumerate_instance_extensions(Span<VkExtensionProperties> values, uint32& count) noexcept
{
    count = static_cast<uint32>(values.size);
    const VkResult result = vkEnumerateInstanceExtensionProperties(nullptr, &count, values.data);
    return result == VK_INCOMPLETE ? Error::unsupported : error_from_vk(result, "vkEnumerateInstanceExtensionProperties");
}

#if !defined(NDEBUG)
Error enumerate_instance_layers(Span<VkLayerProperties> values, uint32& count) noexcept
{
    count = static_cast<uint32>(values.size);
    const VkResult result = vkEnumerateInstanceLayerProperties(&count, values.data);
    return result == VK_INCOMPLETE ? Error::unsupported : error_from_vk(result, "vkEnumerateInstanceLayerProperties");
}
#endif

struct QueriedFeatures
{
    VkPhysicalDeviceFeatures2 core{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features vulkan11{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features vulkan12{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features vulkan13{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan14Features vulkan14{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
    VkPhysicalDeviceDescriptorHeapFeaturesEXT descriptor_heap{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT};
    VkPhysicalDeviceDescriptorBufferFeaturesEXT descriptor_buffer{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT};
    VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR address_commands{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR};
    VkPhysicalDeviceShaderUntypedPointersFeaturesKHR untyped_pointers{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_UNTYPED_POINTERS_FEATURES_KHR};
    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unified_image_layouts{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR};
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh_shader{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR swapchain_maintenance1{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR};
    VkPhysicalDevicePresentTimingFeaturesEXT present_timing{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT};
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration_structure{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR ray_query{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    VkPhysicalDeviceComputeOccupancyPriorityFeaturesNV compute_occupancy_priority{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_OCCUPANCY_PRIORITY_FEATURES_NV};

    explicit QueriedFeatures(bool presentation, bool include_unified_image_layouts, bool include_address_commands, bool native_heap, bool relative_present,
                             bool include_ray_query = false, bool include_compute_occupancy_priority = false)
    {
        core.pNext = &vulkan11;
        vulkan11.pNext = &vulkan12;
        vulkan12.pNext = &vulkan13;
        vulkan13.pNext = &vulkan14;
        vulkan14.pNext = native_heap ? static_cast<void*>(&descriptor_heap) : static_cast<void*>(&descriptor_buffer);
        descriptor_heap.pNext = &untyped_pointers;
        untyped_pointers.pNext = &descriptor_buffer;
        descriptor_buffer.pNext = include_address_commands ? static_cast<void*>(&address_commands) : static_cast<void*>(&unified_image_layouts);
        address_commands.pNext = &unified_image_layouts;
        unified_image_layouts.pNext = &mesh_shader;
        if (!include_unified_image_layouts)
        {
            descriptor_buffer.pNext = include_address_commands ? static_cast<void*>(&address_commands) : static_cast<void*>(&mesh_shader);
            address_commands.pNext = &mesh_shader;
        }
        if (native_heap) untyped_pointers.pNext = descriptor_buffer.pNext;
        mesh_shader.pNext = presentation ? &swapchain_maintenance1 : nullptr;
        if (relative_present)
        {
            present_timing.pNext = mesh_shader.pNext;
            mesh_shader.pNext = &present_timing;
        }
        if (include_ray_query)
        {
            ray_query.pNext = mesh_shader.pNext;
            acceleration_structure.pNext = &ray_query;
            mesh_shader.pNext = &acceleration_structure;
        }
        if (include_compute_occupancy_priority)
        {
            compute_occupancy_priority.pNext = mesh_shader.pNext;
            mesh_shader.pNext = &compute_occupancy_priority;
        }
    }
};

struct Candidate
{
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    uint32 queue_families[queue_type_count]{};
    uint32 queue_counts[queue_type_count]{};
    VkQueueFlags queue_flags[queue_type_count]{};
    bool timestamps[queue_type_count]{};
    uint32x3 copy_texture_granularity = {.x = 1, .y = 1, .z = 1};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    bool unified_image_layouts = false;
    bool address_commands = false;
    bool image_cube_array = false;
    bool texture_compression_bc = false;
    bool texture_compression_astc = false;
    bool texture_compression_etc2 = false;
    bool storage_input_output16 = false;
    bool storage_push_constant16 = false;
    bool multiview_mesh_shader = false;
    bool khr_swapchain_maintenance1 = false;
    bool swapchain_maintenance = false;
    bool relative_present = false;
    bool descriptor_heap = false;
    bool buffer_int64_atomics = false; // 64-bit integer atomics on storage buffers (Vulkan 1.2 shaderBufferInt64Atomics)
    bool pipeline_statistics = false; // pipelineStatisticsQuery
    bool sample_rate_shading = false; // Per-sample fragment shading (sampleRateShading), for shaders that read the sample index
    bool ray_query = false; // VK_KHR_acceleration_structure, VK_KHR_ray_query and VK_KHR_deferred_host_operations, with their features
    bool compute_occupancy_priority = false; // VK_NV_compute_occupancy_priority
    VkPhysicalDeviceDescriptorHeapPropertiesEXT heap_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT};
    VkPhysicalDeviceDescriptorBufferPropertiesEXT descriptor_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
    VkPhysicalDeviceVulkan11Properties vulkan11_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceVulkan12Properties vulkan12_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES};
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_properties{ .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
    const char* missing_extensions[5]{};
    uint32 missing_extension_count = 0;
    char rejection_reason[1536]{};
};

void append_capability_diagnostic(Span<char> message, const char* subject, Span<const char* const> missing_extensions,
                                  const char* reason = "missing required Vulkan extensions:") noexcept
{
    size_t length = strlen(message.data);
    snprintf(message.data + length, message.size - length, "\n%s: %s", subject, reason);
    for (size_t index = 0; index < missing_extensions.size; ++index)
    {
        length = strlen(message.data);
        snprintf(message.data + length, message.size - length, "\n  %s", missing_extensions.data[index]);
    }
}

Error inspect_candidate(VkPhysicalDevice physical_device, VkSurfaceKHR surface, bool khr_surface_maintenance1, bool ext_surface_maintenance1,
                        const DeviceDesc& desc, Candidate& output) noexcept
{
    VkExtensionProperties extensions[max_device_extensions]{};
    uint32 extension_count = 0;
    const Error extension_error = enumerate_device_extensions(physical_device, {extensions, max_device_extensions}, extension_count);
    if (extension_error != Error::none)
    {
        snprintf(output.rejection_reason, sizeof(output.rejection_reason), "device extension enumeration exceeds backend capacity.");
        return extension_error;
    }
    const bool unified_image_layouts_extension = has_name(
        {extensions, extension_count},
        VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
    const bool heap_extension = has_name({extensions, extension_count}, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
    const bool untyped_extension = has_name({extensions, extension_count}, VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME);
    bool native_heap = heap_extension && untyped_extension && !desc.test_descriptor_buffer;
#if defined(NOGRAPHICSAPI_TEST_DESCRIPTOR_BUFFER)
    native_heap = false;
#endif
    if (!native_heap && !has_name({extensions, extension_count}, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME))
        output.missing_extensions[output.missing_extension_count++] = heap_extension
            ? (untyped_extension ? "VK_EXT_descriptor_buffer" : "VK_KHR_shader_untyped_pointers or VK_EXT_descriptor_buffer")
            : (untyped_extension ? "VK_EXT_descriptor_heap or VK_EXT_descriptor_buffer"
                                 : "VK_EXT_descriptor_heap + VK_KHR_shader_untyped_pointers, or VK_EXT_descriptor_buffer");
    constexpr const char* required_extensions[]{
        VK_EXT_MESH_SHADER_EXTENSION_NAME,
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
    };
    for (uint32 index = 0; index < (surface ? 2u : 1u); ++index)
    {
        if (!has_name({extensions, extension_count}, required_extensions[index]))
            output.missing_extensions[output.missing_extension_count++] = required_extensions[index];
    }
    if (!has_name({extensions, extension_count}, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        output.missing_extensions[output.missing_extension_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    const bool khr_swapchain_maintenance1 = khr_surface_maintenance1 &&
                                            has_name({extensions, extension_count}, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
    const bool ext_swapchain_maintenance1 = ext_surface_maintenance1 &&
                                            has_name({extensions, extension_count}, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
    if (output.missing_extension_count) return Error::unsupported;

    Candidate result{
        .physical_device = physical_device,
    };
    result.heap_properties.pNext = &result.vulkan11_properties;
    result.descriptor_properties.pNext = &result.vulkan11_properties;
    result.vulkan11_properties.pNext = &result.vulkan12_properties;
    result.vulkan12_properties.pNext = &result.mesh_properties;
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = native_heap ? static_cast<void*>(&result.heap_properties) : static_cast<void*>(&result.descriptor_properties),
    };
    vkGetPhysicalDeviceProperties2(physical_device, &properties2);
    result.properties = properties2.properties;
    result.heap_properties.pNext = nullptr;
    result.descriptor_properties.pNext = nullptr;
    result.vulkan11_properties.pNext = nullptr;
    result.vulkan12_properties.pNext = nullptr;
    result.mesh_properties.pNext = nullptr;
    if (result.properties.apiVersion < VK_API_VERSION_1_4)
    {
        snprintf(output.rejection_reason, sizeof(output.rejection_reason), "Vulkan %u.%u.%u reported; Vulkan 1.4 is required.",
            VK_API_VERSION_MAJOR(result.properties.apiVersion), VK_API_VERSION_MINOR(result.properties.apiVersion),
            VK_API_VERSION_PATCH(result.properties.apiVersion));
        return Error::unsupported;
    }

    vkGetPhysicalDeviceMemoryProperties(physical_device, &result.memory_properties);
    bool cpu_visible_memory = false;
    for (uint32 index = 0; index < result.memory_properties.memoryTypeCount; ++index)
    {
        if (is_usable_memory_type(result.memory_properties, index) &&
            (result.memory_properties.memoryTypes[index].propertyFlags & cpu_visible_memory_properties) == cpu_visible_memory_properties)
        {
            cpu_visible_memory = true;
            break;
        }
    }
    if (!cpu_visible_memory)
    {
        snprintf(output.rejection_reason, sizeof(output.rejection_reason), "no device-local, host-visible, host-coherent memory type is available.");
        return Error::unsupported;
    }

    const bool address_commands_extension = has_name({extensions, extension_count}, VK_KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME);
    const bool timing_extensions = surface && has_name({extensions, extension_count}, VK_EXT_PRESENT_TIMING_EXTENSION_NAME, 3)
        && has_name({extensions, extension_count}, VK_KHR_PRESENT_ID_2_EXTENSION_NAME)
        && has_name({extensions, extension_count}, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    const bool ray_query_extensions = has_name({extensions, extension_count}, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                                      has_name({extensions, extension_count}, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                                      has_name({extensions, extension_count}, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    const bool compute_occupancy_priority_extension = has_name({extensions, extension_count}, VK_NV_COMPUTE_OCCUPANCY_PRIORITY_EXTENSION_NAME);
    QueriedFeatures features(surface && (khr_swapchain_maintenance1 || ext_swapchain_maintenance1),
                             unified_image_layouts_extension, address_commands_extension, native_heap, timing_extensions, ray_query_extensions,
                             compute_occupancy_priority_extension);
    vkGetPhysicalDeviceFeatures2(physical_device, &features.core);
    struct RequiredFeature { VkBool32 available; const char* name; };
    const RequiredFeature required_features[]{
        {.available = features.core.features.shaderInt16, .name = "shaderInt16"},
        {.available = features.core.features.samplerAnisotropy, .name = "samplerAnisotropy"},
        {.available = features.core.features.depthBiasClamp, .name = "depthBiasClamp"},
        {.available = features.core.features.independentBlend, .name = "independentBlend"},
        {.available = features.core.features.fragmentStoresAndAtomics, .name = "fragmentStoresAndAtomics"},
        {.available = features.core.features.vertexPipelineStoresAndAtomics, .name = "vertexPipelineStoresAndAtomics"},
        {.available = features.core.features.multiDrawIndirect, .name = "multiDrawIndirect"},
        {.available = features.core.features.drawIndirectFirstInstance, .name = "drawIndirectFirstInstance"},
        {.available = features.vulkan11.storageBuffer16BitAccess, .name = "storageBuffer16BitAccess"},
        {.available = features.vulkan11.shaderDrawParameters, .name = "shaderDrawParameters"},
        {.available = features.vulkan11.multiview, .name = "multiview"},
        {.available = features.vulkan12.shaderFloat16, .name = "shaderFloat16"},
        {.available = features.vulkan12.scalarBlockLayout, .name = "scalarBlockLayout"},
        {.available = features.vulkan12.bufferDeviceAddress, .name = "bufferDeviceAddress"},
        {.available = features.vulkan12.timelineSemaphore, .name = "timelineSemaphore"},
        {.available = features.vulkan13.synchronization2, .name = "synchronization2"},
        {.available = features.vulkan13.dynamicRendering, .name = "dynamicRendering"},
        {.available = features.vulkan13.maintenance4, .name = "maintenance4"},
        {.available = features.vulkan14.maintenance5, .name = "maintenance5"},
        {.available = native_heap ? features.descriptor_heap.descriptorHeap : VK_TRUE, .name = "descriptorHeap"},
        {.available = native_heap ? features.untyped_pointers.shaderUntypedPointers : VK_TRUE, .name = "shaderUntypedPointers"},
        {.available = native_heap ? VK_TRUE : features.descriptor_buffer.descriptorBuffer, .name = "descriptorBuffer"},
        {.available = native_heap ? VK_TRUE : features.vulkan12.descriptorBindingVariableDescriptorCount, .name = "descriptorBindingVariableDescriptorCount"},
        {.available = native_heap ? VK_TRUE : features.vulkan12.runtimeDescriptorArray, .name = "runtimeDescriptorArray"},
        {.available = native_heap ? VK_TRUE : features.vulkan12.shaderSampledImageArrayNonUniformIndexing, .name = "shaderSampledImageArrayNonUniformIndexing"},
        {.available = native_heap ? VK_TRUE : features.vulkan12.shaderStorageImageArrayNonUniformIndexing, .name = "shaderStorageImageArrayNonUniformIndexing"},
        {.available = features.mesh_shader.meshShader, .name = "meshShader"},
        {.available = features.mesh_shader.taskShader, .name = "taskShader"},
    };
    for (const RequiredFeature& feature : required_features)
    {
        if (feature.available == VK_TRUE) continue;
        if (!output.rejection_reason[0])
            snprintf(output.rejection_reason, sizeof(output.rejection_reason), "missing required Vulkan features:");
        const size_t length = strlen(output.rejection_reason);
        snprintf(output.rejection_reason + length, sizeof(output.rejection_reason) - length, "\n  %s", feature.name);
    }
    if (output.rejection_reason[0]) return Error::unsupported;
    result.unified_image_layouts = unified_image_layouts_extension && features.unified_image_layouts.unifiedImageLayouts == VK_TRUE;
#if !defined(NOGRAPHICSAPI_TEST_BUFFER_COMMANDS)
    result.address_commands = address_commands_extension && features.address_commands.deviceAddressCommands == VK_TRUE;
#endif
    result.image_cube_array = features.core.features.imageCubeArray == VK_TRUE;
    result.texture_compression_bc = features.core.features.textureCompressionBC == VK_TRUE;
    result.texture_compression_astc = features.core.features.textureCompressionASTC_LDR == VK_TRUE;
    result.texture_compression_etc2 = features.core.features.textureCompressionETC2 == VK_TRUE;
    result.storage_input_output16 = features.vulkan11.storageInputOutput16 == VK_TRUE;
    result.storage_push_constant16 = features.vulkan11.storagePushConstant16 == VK_TRUE;
    result.multiview_mesh_shader = features.mesh_shader.multiviewMeshShader == VK_TRUE;
    result.khr_swapchain_maintenance1 = khr_swapchain_maintenance1;
    result.relative_present = features.present_timing.presentAtRelativeTime == VK_TRUE;
    result.swapchain_maintenance = surface && features.swapchain_maintenance1.swapchainMaintenance1 == VK_TRUE;
#if defined(NOGRAPHICSAPI_TEST_LEGACY_PRESENTATION)
    result.swapchain_maintenance = false;
#endif
    result.descriptor_heap = native_heap;
    result.buffer_int64_atomics = features.vulkan12.shaderBufferInt64Atomics == VK_TRUE && features.core.features.shaderInt64 == VK_TRUE;
    result.pipeline_statistics = features.core.features.pipelineStatisticsQuery == VK_TRUE;
    result.sample_rate_shading = features.core.features.sampleRateShading == VK_TRUE;
    // The shaders convert a 64-bit address into the structure (OpConvertUToAccelerationStructureKHR): 64-bit integers come with it
    result.ray_query = ray_query_extensions && features.acceleration_structure.accelerationStructure == VK_TRUE &&
                       features.ray_query.rayQuery == VK_TRUE && features.core.features.shaderInt64 == VK_TRUE;
    result.compute_occupancy_priority = compute_occupancy_priority_extension &&
                                        features.compute_occupancy_priority.computeOccupancyPriority == VK_TRUE;

    uint32 available_queue_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &available_queue_count, nullptr);
    if (available_queue_count > max_queue_families)
    {
        snprintf(output.rejection_reason, sizeof(output.rejection_reason), "queue family count %u exceeds backend capacity %u.",
            available_queue_count, max_queue_families);
        return Error::unsupported;
    }
    VkQueueFamilyProperties queues[max_queue_families]{};
    uint32 queue_count = available_queue_count;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device, &queue_count, queues);
    for (uint32 index = 0; index < queue_count; ++index)
    {
        if (queues[index].queueCount == 0)
            continue;
        const VkQueueFlags flags = queues[index].queueFlags;
        uint32 type = 0;
        if (flags & VK_QUEUE_GRAPHICS_BIT)
        {
            if (!(flags & VK_QUEUE_COMPUTE_BIT)) continue;
        }
        else if (flags & VK_QUEUE_COMPUTE_BIT)
        {
            type = 1;
        }
        else if ((flags & VK_QUEUE_TRANSFER_BIT) &&
                 !(flags & ~(VK_QUEUE_TRANSFER_BIT | VK_QUEUE_SPARSE_BINDING_BIT | VK_QUEUE_PROTECTED_BIT)))
        {
            type = 2;
        }
        else
        {
            continue;
        }
        if (result.queue_counts[type] != 0) continue;
        VkBool32 presentation_supported = VK_TRUE;
        if (surface && type == 0)
        {
            const Error presentation_error = error_from_vk(vkGetPhysicalDeviceSurfaceSupportKHR(physical_device, index, surface, &presentation_supported),
                "vkGetPhysicalDeviceSurfaceSupportKHR");
            if (presentation_error != Error::none)
                return presentation_error;
        }
        if (presentation_supported == VK_TRUE)
        {
            result.queue_families[type] = index;
            result.queue_counts[type] = queues[index].queueCount;
            result.queue_flags[type] = queues[index].queueFlags;
            result.timestamps[type] = desc.timestamp_query_count != 0 && queues[index].timestampValidBits == 64 && features.vulkan12.hostQueryReset;
            if (type == 2)
            {
                result.copy_texture_granularity = {
                    .x = queues[index].minImageTransferGranularity.width,
                    .y = queues[index].minImageTransferGranularity.height,
                    .z = queues[index].minImageTransferGranularity.depth,
                };
            }
        }
    }
    if (result.queue_counts[0] == 0 || (desc.desired_compute_queue_count && result.queue_counts[1] == 0) ||
        (desc.desired_copy_queue_count && result.queue_counts[2] == 0))
    {
        snprintf(output.rejection_reason, sizeof(output.rejection_reason), "required queue families unavailable:%s%s%s",
            result.queue_counts[0] ? "" : (surface ? " graphics + compute + presentation" : " graphics + compute"),
            desc.desired_compute_queue_count && !result.queue_counts[1] ? " dedicated compute" : "",
            desc.desired_copy_queue_count && !result.queue_counts[2] ? " dedicated copy" : "");
        return Error::unsupported;
    }

    output = result;
    return Error::none;
}

Error create_descriptor_bindings(Device& device) noexcept
{
    if (device.descriptor_heap) return Error::none;

    const VkPhysicalDeviceLimits& limits = device.physical_properties.limits;
    const VkPhysicalDeviceDescriptorBufferPropertiesEXT& properties = device.descriptor_properties;
    if (properties.maxDescriptorBufferBindings < 2 || !properties.maxResourceDescriptorBufferBindings ||
        !properties.maxSamplerDescriptorBufferBindings || limits.maxBoundDescriptorSets < 4) return Error::unsupported;
    constexpr VkDescriptorType types[]{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER};
    const uint32 set_limits[]{limits.maxDescriptorSetSampledImages, limits.maxDescriptorSetStorageImages, limits.maxDescriptorSetSamplers};
    const uint32 stage_limits[]{limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorStorageImages, limits.maxPerStageDescriptorSamplers};
    const VkDescriptorBindingFlags binding_flags = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    const VkDescriptorSetLayoutBindingFlagsCreateInfo flags_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &binding_flags,
    };
    VkDescriptorSetLayoutCreateInfo layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
    };
    Error error = error_from_vk(vkCreateDescriptorSetLayout(device.device, &layout_info, nullptr, &device.descriptor_layouts[0]),
                                "vkCreateDescriptorSetLayout (empty)");
    if (error != Error::none) return error;
    // Each image namespace gets half the remaining per-stage resource budget.
    uint32 sampler_limit = set_limits[2] < stage_limits[2] ? set_limits[2] : stage_limits[2];
    if (sampler_limit > limits.maxPerStageResources / 3) sampler_limit = limits.maxPerStageResources / 3;
    const uint32 image_limit = limits.maxPerStageResources > sampler_limit ? (limits.maxPerStageResources - sampler_limit) / 2 : 0;
    for (uint32 index = 0; index < 3; ++index)
    {
        uint32 count = set_limits[index] < stage_limits[index] ? set_limits[index] : stage_limits[index];
        const uint32 budget = index == 2 ? sampler_limit : image_limit;
        if (count > budget) count = budget;
        if (!count) return Error::unsupported;
        VkDescriptorSetLayoutBinding binding{.binding = 0, .descriptorType = types[index], .descriptorCount = 1, .stageFlags = descriptor_stages};
        layout_info.pNext = &flags_info;
        layout_info.bindingCount = 1;
        layout_info.pBindings = &binding;
        VkDescriptorSetVariableDescriptorCountLayoutSupport variable_support{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT,
        };
        VkDescriptorSetLayoutSupport support{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT, .pNext = &variable_support};
        vkGetDescriptorSetLayoutSupport(device.device, &layout_info, &support);
        if (!support.supported || !variable_support.maxVariableDescriptorCount) return Error::unsupported;
        binding.descriptorCount = count < variable_support.maxVariableDescriptorCount ? count : variable_support.maxVariableDescriptorCount;
        vkGetDescriptorSetLayoutSupport(device.device, &layout_info, &support);
        if (!support.supported) return Error::unsupported;
        error = error_from_vk(vkCreateDescriptorSetLayout(device.device, &layout_info, nullptr, &device.descriptor_layouts[index + 1]),
                              "vkCreateDescriptorSetLayout (descriptor buffer)");
        if (error != Error::none) return error;
        device.descriptor_counts[index] = binding.descriptorCount;
        device.fn.get_descriptor_offset(device.device, device.descriptor_layouts[index + 1], 0, &device.descriptor_offsets[index]);
    }
    const VkPushConstantRange push_range{.stageFlags = descriptor_stages, .size = sizeof(void*)};
    const VkPipelineLayoutCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 4,
        .pSetLayouts = device.descriptor_layouts,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range,
    };
    device.heap_properties.imageDescriptorSize = uint32(properties.sampledImageDescriptorSize + properties.storageImageDescriptorSize);
    device.heap_properties.samplerDescriptorSize = uint32(properties.samplerDescriptorSize);
    return error_from_vk(vkCreatePipelineLayout(device.device, &pipeline_info, nullptr, &device.pipeline_layout), "vkCreatePipelineLayout");
}

Error enumerate_physical_devices(VkInstance instance, Span<VkPhysicalDevice> values, uint32& count) noexcept
{
    count = static_cast<uint32>(values.size);
    const VkResult result = vkEnumeratePhysicalDevices(instance, &count, values.data);
    return result == VK_INCOMPLETE ? Error::unsupported : error_from_vk(result, "vkEnumeratePhysicalDevices");
}

DeviceInit fail_device_creation(Device* device, Error error, const char* message = nullptr) noexcept
{
    if (error_callback && (message || error == Error::unsupported))
        error_callback(message ? message : "Required Vulkan device, memory, or display capabilities are unavailable.", false);
    delete device;
    return {
        .error = error,
    };
}

Error recreate_swapchain(Swapchain& swapchain) noexcept;

} // namespace

void set_error_callback(ErrorCallback callback) noexcept
{
    error_callback = callback;
}

void set_device_lost_callback(DeviceLostCallback callback) noexcept
{
    device_lost_callback = callback;
}

DeviceInit create_device(const DeviceDesc& desc) noexcept
{
    assert(desc.desired_queue_count != 0 && "create_device requires at least one queue");
    const bool presentation = desc.window != nullptr;
    assert(desc.desired_swapchain_image_count != 0 && desc.desired_swapchain_image_count <= max_swapchain_images &&
           "swapchain image count must fit the wrapper's presentation context array");
#if !defined(_WIN32)
    if (presentation)
        return {.error = Error::unsupported};
#endif

    uint32 loader_version = VK_API_VERSION_1_0;
    Error error = error_from_vk(vkEnumerateInstanceVersion(&loader_version), "vkEnumerateInstanceVersion");
    if (error != Error::none)
        return { .error = error };
    if (loader_version < VK_API_VERSION_1_4)
    {
        if (error_callback) error_callback("Vulkan 1.4 or newer is required. Update the graphics driver.", false);
        return { .error = Error::unsupported };
    }

    Device* state = new Device;
    state->timestamp_query_count = desc.timestamp_query_count;
    state->present_context_count = presentation ? desc.desired_swapchain_image_count : 0;
    VkExtensionProperties instance_extensions[max_instance_extensions]{};
    uint32 instance_extension_count = 0;
    error = enumerate_instance_extensions({instance_extensions, max_instance_extensions}, instance_extension_count);
    if (error != Error::none)
        return fail_device_creation(state, error);
#if defined(_WIN32)
    state->swapchain_color_space_enabled = presentation &&
        has_name({instance_extensions, instance_extension_count}, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
#if defined(NOGRAPHICSAPI_TEST_LEGACY_PRESENTATION)
    constexpr bool khr_surface_maintenance1 = false;
    constexpr bool ext_surface_maintenance1 = false;
#else
    const bool khr_surface_maintenance1 = presentation && has_name(
        {instance_extensions, instance_extension_count},
        VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
    const bool ext_surface_maintenance1 = presentation && has_name(
        {instance_extensions, instance_extension_count},
        VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
#endif
    if (presentation)
    {
        const char* missing_extensions[5]{};
        uint32 missing_extension_count = 0;
        constexpr const char* required_extensions[]{
            VK_KHR_SURFACE_EXTENSION_NAME,
            VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
            VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME,
        };
        for (const char* name : required_extensions)
        {
            if (!has_name({instance_extensions, instance_extension_count}, name))
                missing_extensions[missing_extension_count++] = name;
        }
        if (desc.swapchain_color_space != ColorSpace::srgb && !state->swapchain_color_space_enabled)
            missing_extensions[missing_extension_count++] = VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME;
        if (missing_extension_count)
        {
            char message[1024] = "Cannot initialize Vulkan presentation.";
            append_capability_diagnostic(message, "Vulkan instance", {missing_extensions, missing_extension_count});
            return fail_device_creation(state, Error::unsupported, message);
        }
    }
#else
    constexpr bool khr_surface_maintenance1 = false;
    constexpr bool ext_surface_maintenance1 = false;
#endif
    // Debug labels in every build when the loader has the extension; the validation messenger stays a debug build's
    const bool debug_labels_available = has_name({instance_extensions, instance_extension_count}, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
#if !defined(NDEBUG)
    VkLayerProperties layers[max_instance_layers]{};
    uint32 layer_count = 0;
    error = enumerate_instance_layers({layers, max_instance_layers}, layer_count);
    if (error != Error::none)
        return fail_device_creation(state, error);
    const bool debug_utils_available = has_name({instance_extensions, instance_extension_count}, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    const bool validation_available = has_name({layers, layer_count}, "VK_LAYER_KHRONOS_validation");
#endif

    const char* enabled_instance_extensions[7 + max_extra_extensions]{};
    uint32 enabled_instance_extension_count = 0;
    const char* enabled_layers[1]{};
    uint32 enabled_layer_count = 0;
    if (debug_labels_available) enabled_instance_extensions[enabled_instance_extension_count++] = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
#if !defined(NDEBUG)
    if (validation_available) enabled_layers[enabled_layer_count++] = "VK_LAYER_KHRONOS_validation";
#endif
#if defined(_WIN32)
    if (presentation)
    {
        if (state->swapchain_color_space_enabled)
            enabled_instance_extensions[enabled_instance_extension_count++] = VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME;
        enabled_instance_extensions[enabled_instance_extension_count++] = VK_KHR_SURFACE_EXTENSION_NAME;
        enabled_instance_extensions[enabled_instance_extension_count++] = VK_KHR_WIN32_SURFACE_EXTENSION_NAME;
        enabled_instance_extensions[enabled_instance_extension_count++] = VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
        if (khr_surface_maintenance1)
            enabled_instance_extensions[enabled_instance_extension_count++] = VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME;
        if (ext_surface_maintenance1)
            enabled_instance_extensions[enabled_instance_extension_count++] = VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME;
    }
#endif
    // DeviceDesc::extra_instance_extensions: a native library's (docs/native-commands.md)
    assert(desc.extra_instance_extensions.size <= max_extra_extensions);
    {
        const char* missing_extensions[max_extra_extensions]{};
        uint32 missing_extension_count = 0;
        for (size_t index = 0; index < desc.extra_instance_extensions.size; ++index)
        {
            const char* name = desc.extra_instance_extensions.data[index];
            if (!has_name({instance_extensions, instance_extension_count}, name))
                missing_extensions[missing_extension_count++] = name;
            else if (!has_string({enabled_instance_extensions, enabled_instance_extension_count}, name))
                enabled_instance_extensions[enabled_instance_extension_count++] = name;
        }
        if (missing_extension_count)
        {
            char message[1024] = "Cannot enable the native library's extensions.";
            append_capability_diagnostic(message, "Vulkan instance", {missing_extensions, missing_extension_count});
            return fail_device_creation(state, Error::unsupported, message);
        }
    }

    const VkApplicationInfo app_info{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "NoGraphicsAPI application",
        .applicationVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .pEngineName = "NoGraphicsAPI",
        .engineVersion = VK_MAKE_API_VERSION(0, 0, 1, 0),
        .apiVersion = VK_API_VERSION_1_4,
    };
    const VkInstanceCreateInfo instance_info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = enabled_layer_count,
        .ppEnabledLayerNames = enabled_layer_count ? enabled_layers : nullptr,
        .enabledExtensionCount = enabled_instance_extension_count,
        .ppEnabledExtensionNames = enabled_instance_extension_count ? enabled_instance_extensions : nullptr,
    };
    const VulkanCreateHooks* hooks = desc.vulkan_create_hooks;
    assert((!hooks || (hooks->create_instance && hooks->create_device)) && "VulkanCreateHooks needs create_instance and create_device");
    if (hooks)
        error = error_from_vk(static_cast<VkResult>(hooks->create_instance(hooks->user, &instance_info, &state->instance)),
                              "VulkanCreateHooks::create_instance");
    else
        error = error_from_vk(vkCreateInstance(&instance_info, nullptr, &state->instance), "vkCreateInstance");
    if (error != Error::none)
        return fail_device_creation(state, error);

#if !defined(NDEBUG)
    if (debug_utils_available)
    {
        const PFN_vkCreateDebugUtilsMessengerEXT create_debug =
            load_instance_proc<PFN_vkCreateDebugUtilsMessengerEXT>(state->instance, "vkCreateDebugUtilsMessengerEXT");
        state->destroy_debug_messenger = load_instance_proc<PFN_vkDestroyDebugUtilsMessengerEXT>(state->instance, "vkDestroyDebugUtilsMessengerEXT");
        if (!create_debug || !state->destroy_debug_messenger)
            return fail_device_creation(state, Error::driver_error);
        const VkDebugUtilsMessengerCreateInfoEXT debug_info{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debug_callback,
        };
        error = error_from_vk(create_debug(state->instance, &debug_info, nullptr, &state->debug_messenger), "vkCreateDebugUtilsMessengerEXT");
        if (error != Error::none)
            return fail_device_creation(state, error);
    }
#endif

#if defined(_WIN32)
    if (presentation)
    {
        const VkWin32SurfaceCreateInfoKHR surface_info{
            .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
            .hinstance = GetModuleHandleW(nullptr),
            .hwnd = static_cast<HWND>(desc.window),
        };
        error = error_from_vk(vkCreateWin32SurfaceKHR(state->instance, &surface_info, nullptr, &state->surface), "vkCreateWin32SurfaceKHR");
        if (error != Error::none)
            return fail_device_creation(state, error);
    }
#endif

    VkPhysicalDevice physical_devices[max_physical_devices]{};
    uint32 physical_device_count = 0;
    error = enumerate_physical_devices(state->instance, {physical_devices, max_physical_devices}, physical_device_count);
    if (error != Error::none)
        return fail_device_creation(state, error);

    Candidate selected{};
    bool has_selected = false;
    char candidate_diagnostics[2048] = "No compatible GPU found.";
    // A host that requires a GPU (OpenXR: the one driving the headset): that one alone
    const VkPhysicalDevice required_device = hooks && hooks->select_physical_device
        ? static_cast<VkPhysicalDevice>(hooks->select_physical_device(hooks->user, state->instance)) : VK_NULL_HANDLE;
    for (uint32 index = 0; index < physical_device_count; ++index)
    {
        const VkPhysicalDevice physical_device = physical_devices[index];
        if (required_device && physical_device != required_device)
            continue;
        Candidate candidate{};
        error = inspect_candidate(physical_device, state->surface, khr_surface_maintenance1, ext_surface_maintenance1, desc, candidate);
        if (error == Error::unsupported)
        {
            if (error_callback)
            {
                VkPhysicalDeviceProperties properties{};
                vkGetPhysicalDeviceProperties(physical_device, &properties);
                append_capability_diagnostic(candidate_diagnostics, properties.deviceName,
                    {candidate.missing_extensions, candidate.missing_extension_count},
                    candidate.missing_extension_count ? "missing required Vulkan extensions:" : candidate.rejection_reason);
            }
            continue;
        }
        if (error != Error::none)
            return fail_device_creation(state, error);
        if (!has_selected || candidate.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
        {
            selected = candidate;
            has_selected = true;
        }
        if (candidate.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
            break;
    }
    if (!has_selected)
        return fail_device_creation(state, Error::unsupported, candidate_diagnostics);

    state->physical_device = selected.physical_device;
    state->physical_properties = selected.properties;
    state->heap_properties = selected.heap_properties;
    state->descriptor_properties = selected.descriptor_properties;
    state->descriptor_heap = selected.descriptor_heap;
    state->swapchain_maintenance = selected.swapchain_maintenance;
    state->max_timeline_value_difference = selected.vulkan12_properties.maxTimelineSemaphoreValueDifference;
    state->heap_properties.pNext = nullptr;
    state->memory_properties = selected.memory_properties;
    for (uint32 value = 0; value < format_count; ++value)
    {
        state->format_features[value] = optimal_format_features(
            state->physical_device, static_cast<Format>(value));
    }

    QueriedFeatures enabled_features(state->swapchain_maintenance, selected.unified_image_layouts, selected.address_commands,
                                     state->descriptor_heap, selected.relative_present, selected.ray_query,
                                     selected.compute_occupancy_priority);
    enabled_features.present_timing.presentAtRelativeTime = selected.relative_present;
    enabled_features.acceleration_structure.accelerationStructure = VK_TRUE;
    enabled_features.ray_query.rayQuery = VK_TRUE;
    enabled_features.compute_occupancy_priority.computeOccupancyPriority = selected.compute_occupancy_priority ? VK_TRUE : VK_FALSE;
    if (selected.ray_query || selected.buffer_int64_atomics) enabled_features.core.features.shaderInt64 = VK_TRUE;
    enabled_features.core.features.sampleRateShading = selected.sample_rate_shading;
    enabled_features.core.features.pipelineStatisticsQuery = selected.pipeline_statistics && desc.pipeline_statistics_query_count != 0;
    state->statistics_query_count = selected.pipeline_statistics ? desc.pipeline_statistics_query_count : 0;
    state->texture_compression_etc2 = selected.texture_compression_etc2;
    enabled_features.core.features.imageCubeArray = selected.image_cube_array;
    enabled_features.core.features.samplerAnisotropy = VK_TRUE;
    enabled_features.core.features.shaderInt16 = VK_TRUE;
    enabled_features.core.features.depthBiasClamp = VK_TRUE;
    enabled_features.core.features.independentBlend = VK_TRUE;
    enabled_features.core.features.textureCompressionBC = selected.texture_compression_bc;
    enabled_features.core.features.textureCompressionASTC_LDR = selected.texture_compression_astc;
    enabled_features.core.features.textureCompressionETC2 = selected.texture_compression_etc2;
    enabled_features.core.features.fragmentStoresAndAtomics = VK_TRUE;
    enabled_features.core.features.vertexPipelineStoresAndAtomics = VK_TRUE;
    enabled_features.core.features.multiDrawIndirect = VK_TRUE;
    enabled_features.core.features.drawIndirectFirstInstance = VK_TRUE;
    enabled_features.vulkan11.storageBuffer16BitAccess = VK_TRUE;
    enabled_features.vulkan11.storageInputOutput16 = selected.storage_input_output16;
    enabled_features.vulkan11.storagePushConstant16 = selected.storage_push_constant16;
    enabled_features.vulkan11.shaderDrawParameters = VK_TRUE;
    enabled_features.vulkan11.multiview = VK_TRUE;
    enabled_features.vulkan12.shaderFloat16 = VK_TRUE;
    enabled_features.vulkan12.scalarBlockLayout = VK_TRUE;
    enabled_features.vulkan12.timelineSemaphore = VK_TRUE;
    enabled_features.vulkan12.hostQueryReset = selected.timestamps[0] || selected.timestamps[1] || selected.timestamps[2];
    enabled_features.vulkan12.bufferDeviceAddress = VK_TRUE;
    enabled_features.vulkan12.runtimeDescriptorArray = !selected.descriptor_heap;
    enabled_features.vulkan12.shaderSampledImageArrayNonUniformIndexing = !selected.descriptor_heap;
    enabled_features.vulkan12.shaderStorageImageArrayNonUniformIndexing = !selected.descriptor_heap;
    enabled_features.vulkan12.descriptorBindingVariableDescriptorCount = !state->descriptor_heap;
    enabled_features.vulkan12.shaderBufferInt64Atomics = selected.buffer_int64_atomics;
    enabled_features.vulkan13.synchronization2 = VK_TRUE;
    enabled_features.vulkan13.dynamicRendering = VK_TRUE;
    enabled_features.vulkan13.maintenance4 = VK_TRUE;
    enabled_features.vulkan14.maintenance5 = VK_TRUE;
    enabled_features.descriptor_heap.descriptorHeap = VK_TRUE;
    enabled_features.descriptor_buffer.descriptorBuffer = VK_TRUE;
    enabled_features.address_commands.deviceAddressCommands = selected.address_commands;
    enabled_features.untyped_pointers.shaderUntypedPointers = VK_TRUE;
    enabled_features.unified_image_layouts.unifiedImageLayouts = selected.unified_image_layouts ? VK_TRUE : VK_FALSE;
    enabled_features.mesh_shader.taskShader = VK_TRUE;
    enabled_features.mesh_shader.meshShader = VK_TRUE;
    enabled_features.mesh_shader.multiviewMeshShader = selected.multiview_mesh_shader;
    enabled_features.swapchain_maintenance1.swapchainMaintenance1 = VK_TRUE;

    const uint32 requested_counts[]{desc.desired_queue_count, desc.desired_compute_queue_count, desc.desired_copy_queue_count};
    uint32 queue_counts[queue_type_count]{};
    for (uint32 type = 0; type < queue_type_count; ++type)
    {
        queue_counts[type] = requested_counts[type] < selected.queue_counts[type] ? requested_counts[type] : selected.queue_counts[type];
        state->queue_count += queue_counts[type];
    }
    state->queues = new detail::Queue[state->queue_count];
    float* queue_priorities = new float[state->queue_count];
    for (uint32 index = 0; index < state->queue_count; ++index)
        queue_priorities[index] = 1.0f;
    VkDeviceQueueCreateInfo queue_infos[queue_type_count]{};
    uint32 first_queue = 0;
    for (uint32 type = 0; type < queue_type_count; ++type)
    {
        if (queue_counts[type] == 0) continue;
        state->queue_families[state->queue_family_count] = selected.queue_families[type];
        queue_infos[state->queue_family_count++] = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = selected.queue_families[type],
            .queueCount = queue_counts[type],
            .pQueuePriorities = queue_priorities + first_queue,
        };
        first_queue += queue_counts[type];
    }
    const char* enabled_device_extensions[24 + max_extra_extensions]{};
    uint32 enabled_device_extension_count = 0;
    // Calibrated timestamps, to put GPU timestamps on the CPU clock; optional
    const char* calibrated_extension = nullptr;
    bool checkpoints_extension = false;
    bool diagnostics_config_extension = false; // DeviceDesc::gpu_crash_dumps
    // DeviceDesc::extra_device_extensions: a native library's (docs/native-commands.md)
    assert(desc.extra_device_extensions.size <= max_extra_extensions);
    const char* missing_device_extensions[max_extra_extensions]{};
    uint32 missing_device_extension_count = 0;
    {
        uint32 count = 0;
        vkEnumerateDeviceExtensionProperties(state->physical_device, nullptr, &count, nullptr);
        VkExtensionProperties* properties = static_cast<VkExtensionProperties*>(malloc(sizeof(VkExtensionProperties) * (count ? count : 1)));
        if (properties && vkEnumerateDeviceExtensionProperties(state->physical_device, nullptr, &count, properties) == VK_SUCCESS)
        {
            for (size_t index = 0; index < desc.extra_device_extensions.size; ++index)
            {
                if (!has_name({properties, count}, desc.extra_device_extensions.data[index]))
                    missing_device_extensions[missing_device_extension_count++] = desc.extra_device_extensions.data[index];
            }
            checkpoints_extension = has_name({properties, count}, VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME);
            diagnostics_config_extension = desc.gpu_crash_dumps && has_name({properties, count}, VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME);
            if (has_name({properties, count}, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME))
                calibrated_extension = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
            else if (has_name({properties, count}, VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME))
                calibrated_extension = VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
        }
        free(properties);
    }
    if (calibrated_extension) enabled_device_extensions[enabled_device_extension_count++] = calibrated_extension;
    enabled_device_extensions[enabled_device_extension_count++] = state->descriptor_heap
        ? VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME : VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME;
    if (selected.address_commands) enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME;
    if (state->descriptor_heap) enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME;
    if (selected.unified_image_layouts)
    {
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME;
    }
    enabled_device_extensions[enabled_device_extension_count++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
    enabled_device_extensions[enabled_device_extension_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
    if (selected.ray_query)
    {
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_RAY_QUERY_EXTENSION_NAME;
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
    }
    if (selected.compute_occupancy_priority)
        enabled_device_extensions[enabled_device_extension_count++] = VK_NV_COMPUTE_OCCUPANCY_PRIORITY_EXTENSION_NAME;
#if defined(_WIN32)
    if (presentation)
    {
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        if (selected.relative_present)
        {
            enabled_device_extensions[enabled_device_extension_count++] = VK_EXT_PRESENT_TIMING_EXTENSION_NAME;
            enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_PRESENT_ID_2_EXTENSION_NAME;
            // Enabled once: the calibrated timestamps above may have enabled it already
            if (!calibrated_extension || strcmp(calibrated_extension, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) != 0)
                enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME;
        }
        if (state->swapchain_maintenance)
            enabled_device_extensions[enabled_device_extension_count++] = selected.khr_swapchain_maintenance1
                ? VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME : VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME;
    }
#endif
    // DeviceDesc::pipeline_executable_statistics: the driver's statistics per pipeline executable (registers, spills, instructions on
    // NVIDIA)
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executable_features{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
        .pNext = &enabled_features.core,
        .pipelineExecutableInfo = VK_TRUE,
    };
    state->pipeline_statistics = desc.pipeline_executable_statistics;
    // DeviceDesc::serialize_submissions off turns the driver workaround off, to retest the driver
    state->serialize_submissions = desc.serialize_submissions && state->queue_family_count > 1;
    if (state->pipeline_statistics)
        enabled_device_extensions[enabled_device_extension_count++] = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    checkpoints_extension = checkpoints_extension && desc.gpu_checkpoints;
    if (checkpoints_extension)
        enabled_device_extensions[enabled_device_extension_count++] = VK_NV_DEVICE_DIAGNOSTIC_CHECKPOINTS_EXTENSION_NAME;
    // GPU crash dumps (DeviceDesc::gpu_crash_dumps, the application's Aftermath on): the driver's data for them
    if (diagnostics_config_extension)
        enabled_device_extensions[enabled_device_extension_count++] = VK_NV_DEVICE_DIAGNOSTICS_CONFIG_EXTENSION_NAME;
    if (missing_device_extension_count)
    {
        delete[] queue_priorities;
        char message[1024] = "Cannot enable the native library's extensions.";
        append_capability_diagnostic(message, "Vulkan device", {missing_device_extensions, missing_device_extension_count});
        return fail_device_creation(state, Error::unsupported, message);
    }
    for (size_t index = 0; index < desc.extra_device_extensions.size; ++index)
    {
        const char* name = desc.extra_device_extensions.data[index];
        if (!has_string({enabled_device_extensions, enabled_device_extension_count}, name))
            enabled_device_extensions[enabled_device_extension_count++] = name;
        // Promoted to Vulkan 1.4: the extension needs its core feature on too (VUID-VkDeviceCreateInfo-ppEnabledExtensionNames-10858)
        if (strcmp(name, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME) == 0) enabled_features.vulkan14.pushDescriptor = VK_TRUE;
    }
    const VkDeviceDiagnosticsConfigCreateInfoNV diagnostics_config{
        .sType = VK_STRUCTURE_TYPE_DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV,
        .pNext = state->pipeline_statistics ? static_cast<const void*>(&executable_features) : static_cast<const void*>(&enabled_features.core),
        .flags = VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
                 VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV | VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV,
    };
    const VkDeviceCreateInfo device_info{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = diagnostics_config_extension ? static_cast<const void*>(&diagnostics_config)
            : state->pipeline_statistics ? static_cast<const void*>(&executable_features) : static_cast<const void*>(&enabled_features.core),
        .queueCreateInfoCount = state->queue_family_count,
        .pQueueCreateInfos = queue_infos,
        .enabledExtensionCount = enabled_device_extension_count,
        .ppEnabledExtensionNames = enabled_device_extensions,
    };
    if (hooks)
        error = error_from_vk(static_cast<VkResult>(hooks->create_device(hooks->user, state->physical_device, &device_info, &state->device)),
                              "VulkanCreateHooks::create_device");
    else
        error = error_from_vk(vkCreateDevice(state->physical_device, &device_info, nullptr, &state->device), "vkCreateDevice");
    delete[] queue_priorities;
    if (error != Error::none)
        return fail_device_creation(state, error);
    first_queue = 0;
    if (selected.relative_present)
        state->get_time_domains = load_device_proc<PFN_vkGetSwapchainTimeDomainPropertiesEXT>(state->device, "vkGetSwapchainTimeDomainPropertiesEXT");
    for (uint32 type = 0; type < queue_type_count; ++type)
    {
        for (uint32 index = 0; index < queue_counts[type]; ++index)
        {
            detail::Queue& queue = state->queues[first_queue++];
            queue.family_index = selected.queue_families[type];
            queue.timestamps = selected.timestamps[type];
            queue.flags = selected.queue_flags[type];
            vkGetDeviceQueue(state->device, queue.family_index, index, &queue.queue);
        }
    }
    if (!supports_gpu_heap_memory(*state) || !select_texture_memory_type(*state))
        return fail_device_creation(state, Error::unsupported);

    if (calibrated_extension)
    {
        const bool khr = strcmp(calibrated_extension, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) == 0;
        const PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR get_domains = load_instance_proc<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsKHR>(state->instance,
            khr ? "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR" : "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT");
        state->get_calibrated_timestamps = load_device_proc<PFN_vkGetCalibratedTimestampsKHR>(state->device,
            khr ? "vkGetCalibratedTimestampsKHR" : "vkGetCalibratedTimestampsEXT");
        VkTimeDomainKHR domains[8]{};
        uint32 domain_count = 8;
        bool device_domain = false;
        if (get_domains && get_domains(state->physical_device, &domain_count, domains) >= VK_SUCCESS)
        {
            for (uint32 index = 0; index < domain_count; ++index)
            {
                device_domain |= domains[index] == VK_TIME_DOMAIN_DEVICE_KHR;
                // The host clock of the platform's monotonic time: QueryPerformanceCounter, or CLOCK_MONOTONIC
                if (domains[index] == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR || domains[index] == VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR)
                    state->host_time_domain = domains[index];
            }
        }
        if (!device_domain || state->host_time_domain == VK_TIME_DOMAIN_DEVICE_KHR)
            state->get_calibrated_timestamps = nullptr;
    }
    if (checkpoints_extension)
    {
        state->cmd_set_checkpoint = load_device_proc<PFN_vkCmdSetCheckpointNV>(state->device, "vkCmdSetCheckpointNV");
        state->get_checkpoint_data = load_device_proc<PFN_vkGetQueueCheckpointDataNV>(state->device, "vkGetQueueCheckpointDataNV");
        if (!state->cmd_set_checkpoint || !state->get_checkpoint_data)
        {
            state->cmd_set_checkpoint = nullptr;
            state->get_checkpoint_data = nullptr;
        }
    }
    if (selected.compute_occupancy_priority)
        state->cmd_set_compute_occupancy_priority = load_device_proc<PFN_vkCmdSetComputeOccupancyPriorityNV>(state->device, "vkCmdSetComputeOccupancyPriorityNV");
    if (debug_labels_available)
    {
        state->cmd_begin_label = load_instance_proc<PFN_vkCmdBeginDebugUtilsLabelEXT>(state->instance, "vkCmdBeginDebugUtilsLabelEXT");
        state->cmd_end_label = load_instance_proc<PFN_vkCmdEndDebugUtilsLabelEXT>(state->instance, "vkCmdEndDebugUtilsLabelEXT");
        if (!state->cmd_begin_label || !state->cmd_end_label)
        {
            state->cmd_begin_label = nullptr;
            state->cmd_end_label = nullptr;
        }
    }

    if (state->pipeline_statistics)
    {
        state->fn.get_pipeline_executable_properties =
            load_device_proc<PFN_vkGetPipelineExecutablePropertiesKHR>(state->device, "vkGetPipelineExecutablePropertiesKHR");
        state->fn.get_pipeline_executable_statistics =
            load_device_proc<PFN_vkGetPipelineExecutableStatisticsKHR>(state->device, "vkGetPipelineExecutableStatisticsKHR");
        state->pipeline_statistics = state->fn.get_pipeline_executable_properties && state->fn.get_pipeline_executable_statistics;
    }
    if (state->descriptor_heap)
    {
        state->fn.write_sampler_descriptors = load_device_proc<PFN_vkWriteSamplerDescriptorsEXT>(state->device, "vkWriteSamplerDescriptorsEXT");
        state->fn.write_resource_descriptors = load_device_proc<PFN_vkWriteResourceDescriptorsEXT>(state->device, "vkWriteResourceDescriptorsEXT");
        state->fn.cmd_bind_sampler_heap = load_device_proc<PFN_vkCmdBindSamplerHeapEXT>(state->device, "vkCmdBindSamplerHeapEXT");
        state->fn.cmd_bind_texture_heap = load_device_proc<PFN_vkCmdBindResourceHeapEXT>(state->device, "vkCmdBindResourceHeapEXT");
        state->fn.cmd_push_data = load_device_proc<PFN_vkCmdPushDataEXT>(state->device, "vkCmdPushDataEXT");
        if (!state->fn.write_sampler_descriptors || !state->fn.write_resource_descriptors ||
            !state->fn.cmd_bind_sampler_heap || !state->fn.cmd_bind_texture_heap ||
            !state->fn.cmd_push_data)
        {
            return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide the required Vulkan command entry points.");
        }
    }
    else
    {
        state->fn.get_descriptor = load_device_proc<PFN_vkGetDescriptorEXT>(state->device, "vkGetDescriptorEXT");
        state->fn.get_descriptor_offset = load_device_proc<PFN_vkGetDescriptorSetLayoutBindingOffsetEXT>(state->device, "vkGetDescriptorSetLayoutBindingOffsetEXT");
        state->fn.cmd_bind_descriptor_buffers = load_device_proc<PFN_vkCmdBindDescriptorBuffersEXT>(state->device, "vkCmdBindDescriptorBuffersEXT");
        state->fn.cmd_set_descriptor_offsets = load_device_proc<PFN_vkCmdSetDescriptorBufferOffsetsEXT>(state->device, "vkCmdSetDescriptorBufferOffsetsEXT");
        if (!state->fn.get_descriptor || !state->fn.get_descriptor_offset ||
            !state->fn.cmd_bind_descriptor_buffers || !state->fn.cmd_set_descriptor_offsets)
            return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide the Vulkan descriptor buffer commands.");
    }
    state->fn.cmd_draw_mesh_tasks = load_device_proc<PFN_vkCmdDrawMeshTasksEXT>(state->device, "vkCmdDrawMeshTasksEXT");
    if (!state->fn.cmd_draw_mesh_tasks) return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide vkCmdDrawMeshTasksEXT.");
    error = create_descriptor_bindings(*state);
    if (error != Error::none) return fail_device_creation(state, error);
    if (selected.address_commands)
    {
        state->fn.cmd_bind_index_buffer = load_device_proc<PFN_vkCmdBindIndexBuffer3KHR>(state->device, "vkCmdBindIndexBuffer3KHR");
        state->fn.cmd_draw_indirect = load_device_proc<PFN_vkCmdDrawIndirect2KHR>(state->device, "vkCmdDrawIndirect2KHR");
        state->fn.cmd_draw_indexed_indirect = load_device_proc<PFN_vkCmdDrawIndexedIndirect2KHR>(state->device, "vkCmdDrawIndexedIndirect2KHR");
        state->fn.cmd_dispatch_indirect = load_device_proc<PFN_vkCmdDispatchIndirect2KHR>(state->device, "vkCmdDispatchIndirect2KHR");
        state->fn.cmd_draw_mesh_tasks_indirect = load_device_proc<PFN_vkCmdDrawMeshTasksIndirect2EXT>(state->device, "vkCmdDrawMeshTasksIndirect2EXT");
        state->fn.cmd_copy_memory = load_device_proc<PFN_vkCmdCopyMemoryKHR>(state->device, "vkCmdCopyMemoryKHR");
        state->fn.cmd_copy_memory_to_image = load_device_proc<PFN_vkCmdCopyMemoryToImageKHR>(state->device, "vkCmdCopyMemoryToImageKHR");
        state->fn.cmd_copy_image_to_memory = load_device_proc<PFN_vkCmdCopyImageToMemoryKHR>(state->device, "vkCmdCopyImageToMemoryKHR");
        if (!state->fn.cmd_bind_index_buffer || !state->fn.cmd_draw_indirect || !state->fn.cmd_draw_indexed_indirect ||
            !state->fn.cmd_dispatch_indirect || !state->fn.cmd_draw_mesh_tasks_indirect || !state->fn.cmd_copy_memory ||
            !state->fn.cmd_copy_memory_to_image || !state->fn.cmd_copy_image_to_memory)
        {
            return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide the enabled Vulkan device address commands.");
        }
    }
    else
    {
        state->fn.cmd_draw_mesh_tasks_indirect_buffer = load_device_proc<PFN_vkCmdDrawMeshTasksIndirectEXT>(state->device, "vkCmdDrawMeshTasksIndirectEXT");
        if (!state->fn.cmd_draw_mesh_tasks_indirect_buffer)
            return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide vkCmdDrawMeshTasksIndirectEXT.");
        state->buffer_map = new detail::BufferAddressMap{};
    }

    if (selected.ray_query)
    {
        state->fn.get_acceleration_structure_build_sizes =
            load_device_proc<PFN_vkGetAccelerationStructureBuildSizesKHR>(state->device, "vkGetAccelerationStructureBuildSizesKHR");
        state->fn.create_acceleration_structure = load_device_proc<PFN_vkCreateAccelerationStructureKHR>(state->device, "vkCreateAccelerationStructureKHR");
        state->fn.destroy_acceleration_structure = load_device_proc<PFN_vkDestroyAccelerationStructureKHR>(state->device, "vkDestroyAccelerationStructureKHR");
        state->fn.get_acceleration_structure_address =
            load_device_proc<PFN_vkGetAccelerationStructureDeviceAddressKHR>(state->device, "vkGetAccelerationStructureDeviceAddressKHR");
        state->fn.cmd_build_acceleration_structures =
            load_device_proc<PFN_vkCmdBuildAccelerationStructuresKHR>(state->device, "vkCmdBuildAccelerationStructuresKHR");
        if (!state->fn.get_acceleration_structure_build_sizes || !state->fn.create_acceleration_structure || !state->fn.destroy_acceleration_structure ||
            !state->fn.get_acceleration_structure_address || !state->fn.cmd_build_acceleration_structures)
        {
            return fail_device_creation(state, Error::driver_error, "The graphics driver did not provide the enabled acceleration structure commands.");
        }
        VkPhysicalDeviceAccelerationStructurePropertiesKHR acceleration_properties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
        VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &acceleration_properties};
        vkGetPhysicalDeviceProperties2(state->physical_device, &properties);
        state->scratch_alignment = acceleration_properties.minAccelerationStructureScratchOffsetAlignment;
        state->gpu_heap_usage = universal_buffer_usage | ray_query_buffer_usage;
        state->address_flags = ray_query_address_flags;
    }

    if (presentation)
    {
        const VkSemaphoreTypeCreateInfo type_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        };
        const VkSemaphoreCreateInfo semaphore_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &type_info,
        };
        error = error_from_vk(vkCreateSemaphore(state->device, &semaphore_info, nullptr, &state->presentation_retirement), "vkCreateSemaphore (presentation)");
        if (error != Error::none)
            return fail_device_creation(state, error);
        for (uint32 index = 0; index < state->present_context_count; ++index)
        {
            error = state->create_present_context(state->present_contexts[index]);
            if (error != Error::none)
                return fail_device_creation(state, error);
        }
    }

    const VkPhysicalDeviceLimits& limits = selected.properties.limits;
    state->caps = {
        .device_name = state->physical_properties.deviceName,
        .queue_count = state->queue_count,
        .general_queue_count = queue_counts[0],
        .compute_queue_count = queue_counts[1],
        .copy_queue_count = queue_counts[2],
        .copy_texture_granularity = selected.copy_texture_granularity,
        .max_push_data_size = state->descriptor_heap ? state->heap_properties.maxPushDataSize : state->physical_properties.limits.maxPushConstantsSize,
        .root_alignment = state->descriptor_heap && selected.properties.limits.minUniformBufferOffsetAlignment > gpu_allocation_alignment
            ? selected.properties.limits.minUniformBufferOffsetAlignment : gpu_allocation_alignment,
        .texture_heap_alignment = state->texture_heap_alignment,
        .timestamp_period_ns = selected.properties.limits.timestampPeriod,
        .sub_texel_precision_bits = selected.properties.limits.subTexelPrecisionBits,
        .texture_compression_bc = selected.texture_compression_bc,
        .texture_compression_astc = selected.texture_compression_astc,
        .storage_input_output16 = selected.storage_input_output16,
        .indirect_mesh_draw = true,
        .storage_push_constant16 = selected.storage_push_constant16,
        .sample_counts = limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts & limits.framebufferStencilSampleCounts &
                         limits.sampledImageColorSampleCounts & limits.sampledImageDepthSampleCounts & limits.sampledImageStencilSampleCounts & 15u,
        .integer_sample_counts = selected.vulkan12_properties.framebufferIntegerColorSampleCounts & limits.sampledImageIntegerSampleCounts & 15u,
        .depth_resolve_min_max = (selected.vulkan12_properties.supportedDepthResolveModes & (VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT)) ==
                                 (VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT),
        .depth_resolve_multiview = true,
        .max_multiview_view_count = selected.vulkan11_properties.maxMultiviewViewCount,
        .max_mesh_multiview_view_count = selected.multiview_mesh_shader ? selected.mesh_properties.maxMeshMultiviewViewCount : 0u,
        .max_sampler_anisotropy = limits.maxSamplerAnisotropy,
        .ray_query = selected.ray_query,
        .pipeline_executable_statistics = state->pipeline_statistics,
        .serialize_submissions = state->serialize_submissions,
        .gpu_checkpoints = state->cmd_set_checkpoint != nullptr,
        .compute_occupancy_priority = state->cmd_set_compute_occupancy_priority != nullptr,
    };
    if (presentation)
    {
        state->swapchain = new Swapchain;
        state->swapchain->state = state;
        state->swapchain->format = desc.swapchain_format;
        state->swapchain->present_mode = desc.vsync ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR;
        state->swapchain->color_space = desc.swapchain_color_space == ColorSpace::extended_srgb_linear
            ? VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        error = recreate_swapchain(*state->swapchain);
        if (error != Error::none)
            return fail_device_creation(state, error);
    }
    return {
        .device = state,
    };
}

void destroy_device(Device* device) noexcept
{
    delete device;
}

TimelineSemaphore* create_timeline_semaphore(Device* device, uint64 initial_value) noexcept
{
    assert(device && "create_timeline_semaphore called with a null device");

    const VkSemaphoreTypeCreateInfo timeline_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = initial_value,
    };
    const VkSemaphoreCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &timeline_info,
    };
    TimelineSemaphore* result = new TimelineSemaphore{
        .state = device,
    };
    if (error_from_vk(vkCreateSemaphore(device->device, &create_info, nullptr, &result->semaphore), "vkCreateSemaphore (timeline)") != Error::none)
    {
        delete result;
        return nullptr;
    }
    return result;
}

void destroy_timeline_semaphore(TimelineSemaphore* semaphore) noexcept
{
    if (!semaphore) return;
    vkDestroySemaphore(semaphore->state->device, semaphore->semaphore, nullptr);
    delete semaphore;
}

uint64 timeline_completed_value(const TimelineSemaphore* semaphore) noexcept
{
    assert((semaphore && semaphore->state && semaphore->semaphore) && "timeline_completed_value received an invalid semaphore");
    return query_timeline_value(*semaphore);
}

void signal_timeline(TimelinePoint point) noexcept
{
    assert(point.semaphore);
    const VkSemaphoreSignalInfo signal{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = point.semaphore->semaphore, .value = point.value};
    assert_vk(vkSignalSemaphore(point.semaphore->state->device, &signal));
}

void wait_timeline(TimelinePoint point) noexcept
{
    TimelineSemaphore* semaphore = point.semaphore;
    assert((semaphore && semaphore->state && semaphore->semaphore) && "wait_timeline requires a live timeline semaphore");

    const VkSemaphore handle = semaphore->semaphore;
    const VkSemaphoreWaitInfo wait_info{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &handle,
        .pValues = &point.value,
    };
    check_device_result(semaphore->state, vkWaitSemaphores(semaphore->state->device, &wait_info, ~uint64{0}), "vkWaitSemaphores");
}

void write_timestamp(CommandBuffer* commands, uint64* cpu_destination, Stage stage) noexcept
{
    assert(commands && commands->state);
    if (!commands->timestamp_pool) return;
    assert(commands->timestamp_count < commands->state->timestamp_query_count);
    assert(cpu_destination);
    flush_barriers(commands);
    commands->timestamp_destinations[commands->timestamp_count] = cpu_destination;
    vkCmdWriteTimestamp2(commands->command_buffer, to_vk(stage), commands->timestamp_pool, commands->timestamp_count++);
}

void begin_pipeline_statistics(CommandBuffer* commands, PipelineStatistics* cpu_destination) noexcept
{
    assert(commands && commands->state);
    if (!commands->statistics_pool) return;
    assert(!commands->statistics_active && "pipeline statistics ranges do not nest");
    assert(commands->statistics_count < commands->state->statistics_query_count);
    assert(cpu_destination);
    flush_barriers(commands);
    commands->statistics_destinations[commands->statistics_count] = cpu_destination;
    vkCmdBeginQuery(commands->command_buffer, commands->statistics_pool, commands->statistics_count, 0);
    commands->statistics_active = true;
}

void end_pipeline_statistics(CommandBuffer* commands) noexcept
{
    assert(commands && commands->state);
    if (!commands->statistics_pool) return;
    assert(commands->statistics_active);
    vkCmdEndQuery(commands->command_buffer, commands->statistics_pool, commands->statistics_count++);
    commands->statistics_active = false;
}

GpuHeap create_gpu_heap(Device* device, uint64 byte_count, MemoryType memory) noexcept
{
    assert(device);
    return device->allocate_gpu_heap(byte_count, memory);
}

void destroy_gpu_heap(const GpuHeap& heap) noexcept
{
    if (!heap.owner) return;
    assert(heap.owner->state);
    if (heap.owner->record) heap.owner->state->buffer_map->remove(heap.owner->record);
    const VkDevice device = heap.owner->state->device;
    const detail::BackingBuffer& backing = heap.owner->backing;
    if (backing.mapped) vkUnmapMemory(device, backing.memory);
    vkDestroyBuffer(device, backing.buffer, nullptr);
    vkFreeMemory(device, backing.memory, nullptr);
    delete heap.owner;
}

namespace
{

void retire_swapchain_handle(Swapchain& swapchain) noexcept
{
    Device* device = swapchain.state;
    if (!swapchain.handle)
    {
        assert(swapchain.image_count == 0);
        swapchain.width = 0;
        swapchain.height = 0;
        return;
    }

    if (!device->swapchain_maintenance)
    {
        // Core WSI has no present-completion fence. Restrict the conventional idle wait to retirement.
        check_device_result(device, vkQueueWaitIdle(device->queues[0].queue), "vkQueueWaitIdle (swapchain retirement)");
        device->drain_contexts();
        for (uint32 index = 0; index < swapchain.image_count; ++index)
        {
            vkDestroyImageView(device->device, swapchain.render_views[index].view, nullptr);
            vkDestroySemaphore(device->device, swapchain.rendered[index], nullptr);
            swapchain.render_views[index] = {};
            swapchain.rendered[index] = VK_NULL_HANDLE;
            swapchain.images[index] = VK_NULL_HANDLE;
            swapchain.initialized[index] = false;
        }
        vkDestroySwapchainKHR(device->device, swapchain.handle, nullptr);
        swapchain.handle = VK_NULL_HANDLE;
        swapchain.image_count = swapchain.width = swapchain.height = 0;
        return;
    }
    device->poll_present_contexts();
    detail::RetiredSwapchain retired{
        .handle = swapchain.handle,
    };
    for (uint32 index = 0; index < swapchain.image_count; ++index)
    {
        RenderView& render_view = swapchain.render_views[index];
        retired.views[retired.view_count++] = render_view.view;
        render_view = {};
        swapchain.images[index] = VK_NULL_HANDLE;
        swapchain.initialized[index] = false;
    }
    swapchain.image_count = 0;
    swapchain.handle = VK_NULL_HANDLE;
    swapchain.width = 0;
    swapchain.height = 0;

    bool present_pending = false;
    for (uint32 index = 0; index < device->present_context_count; ++index)
    {
        const detail::PresentContext& context = device->present_contexts[index];
        if (context.present_pending && context.swapchain == retired.handle)
        {
            present_pending = true;
            break;
        }
    }
    if (!present_pending)
    {
        device->queue_retired_swapchain(retired);
        return;
    }
    for (detail::RetiredSwapchain& slot : device->retired_swapchains)
    {
        if (!slot.handle)
        {
            slot = retired;
            return;
        }
    }
    for (uint32 index = 0; index < device->present_context_count; ++index)
    {
        detail::PresentContext& context = device->present_contexts[index];
        if (context.present_pending && context.swapchain == retired.handle)
            device->wait_present_context(context);
    }
    device->queue_retired_swapchain(retired);
}

void destroy_owned_swapchain(Device& device) noexcept
{
    if (!device.swapchain)
        return;
    Swapchain* swapchain = device.swapchain;
    assert(!swapchain->acquired && device.acquired_swapchain != swapchain);
    retire_swapchain_handle(*swapchain);
    swapchain->state = nullptr;
    delete swapchain;
    device.swapchain = nullptr;
}

VkCompositeAlphaFlagBitsKHR choose_composite_alpha(VkCompositeAlphaFlagsKHR supported) noexcept
{
    constexpr VkCompositeAlphaFlagBitsKHR choices[]{
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
    };
    for (VkCompositeAlphaFlagBitsKHR choice : choices)
    {
        if ((supported & choice) != 0)
            return choice;
    }
    return static_cast<VkCompositeAlphaFlagBitsKHR>(0);
}

[[nodiscard]] bool swapchain_surface_configuration_changed(const Swapchain& swapchain) noexcept
{
    VkSurfaceCapabilitiesKHR capabilities{};
    const Error error = error_from_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(swapchain.state->physical_device, swapchain.state->surface, &capabilities),
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    require_error(error, "Display surface query");

    const VkExtent2D extent = capabilities.currentExtent;
    const uint32 variable_extent = UINT_MAX;
    return extent.width == variable_extent ||
           extent.height == variable_extent ||
           extent.width != swapchain.width ||
           extent.height != swapchain.height ||
           capabilities.currentTransform != swapchain.transform ||
           choose_composite_alpha(capabilities.supportedCompositeAlpha) != swapchain.composite_alpha;
}

Error recreate_swapchain(Swapchain& swapchain) noexcept
{
    Device& device = *swapchain.state;
    assert(!swapchain.acquired && !device.acquired_swapchain);
    if (swapchain.present_mode != VK_PRESENT_MODE_FIFO_KHR)
    {
        VkPresentModeKHR modes[max_present_modes]{};
        uint32 count = max_present_modes;
        const Error error = error_from_vk(vkGetPhysicalDeviceSurfacePresentModesKHR(device.physical_device, device.surface, &count, modes),
            "vkGetPhysicalDeviceSurfacePresentModesKHR");
        if (error != Error::none) return error;
        bool supported = false;
        for (uint32 i = 0; i < count; ++i) supported |= modes[i] == swapchain.present_mode;
        if (!supported) return Error::unsupported;
    }
    const VkSurfacePresentModeKHR present_mode_info{
        .sType = VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR,
        .presentMode = swapchain.present_mode,
    };
    const VkPhysicalDeviceSurfaceInfo2KHR surface_info{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        .pNext = device.swapchain_maintenance ? &present_mode_info : nullptr,
        .surface = device.surface,
    };
    VkPresentTimingSurfaceCapabilitiesEXT timing_caps{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT};
    VkSurfaceCapabilities2KHR capabilities_info{
        .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR,
        .pNext = device.get_time_domains && swapchain.present_mode == VK_PRESENT_MODE_FIFO_KHR ? &timing_caps : nullptr,
    };
    Error error = error_from_vk(vkGetPhysicalDeviceSurfaceCapabilities2KHR(device.physical_device, &surface_info, &capabilities_info),
        "vkGetPhysicalDeviceSurfaceCapabilities2KHR");
    if (error != Error::none)
        return error;
    const VkSurfaceCapabilitiesKHR& capabilities = capabilities_info.surfaceCapabilities;

    const VkExtent2D extent = capabilities.currentExtent;
    if (extent.width == UINT_MAX)
        return Error::unsupported;
    if ((capabilities.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) == 0)
    {
        return Error::unsupported;
    }

    VkSurfaceFormatKHR formats[max_surface_formats]{};
    uint32 surface_format_count = 0;
    error = error_from_vk(vkGetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &surface_format_count, nullptr),
        "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (error != Error::none)
        return error;
    if (surface_format_count == 0 || surface_format_count > max_surface_formats)
        return Error::unsupported;
    error = error_from_vk(vkGetPhysicalDeviceSurfaceFormatsKHR(device.physical_device, device.surface, &surface_format_count, formats),
        "vkGetPhysicalDeviceSurfaceFormatsKHR");
    if (error != Error::none)
        return error;

    const VkFormat requested_format = to_vk(swapchain.format);
    bool format_supported = false;
    for (uint32 index = 0; index < surface_format_count; ++index)
    {
        if ((formats[index].format == requested_format ||
             formats[index].format == VK_FORMAT_UNDEFINED) &&
            formats[index].colorSpace == swapchain.color_space)
        {
            format_supported = true;
            break;
        }
    }
    if (!format_supported)
        return Error::unsupported;

    if (extent.width == 0 || extent.height == 0)
    {
        swapchain.width = 0;
        swapchain.height = 0;
        swapchain.recreate_required = true;
        return Error::none;
    }

    uint32 requested_image_count = device.present_context_count;
    if (requested_image_count < capabilities.minImageCount) requested_image_count = capabilities.minImageCount;
    if (capabilities.maxImageCount != 0 && requested_image_count > capabilities.maxImageCount) requested_image_count = capabilities.maxImageCount;
    if (requested_image_count == 0 || requested_image_count > max_swapchain_images) return Error::unsupported;

    const VkCompositeAlphaFlagBitsKHR composite_alpha = choose_composite_alpha(capabilities.supportedCompositeAlpha);
    if (!composite_alpha)
    {
        if (error_callback) error_callback("The display surface exposes no supported composite alpha mode.", false);
        return Error::unsupported;
    }
    const VkSwapchainKHR old_handle = swapchain.handle;
    const VkSwapchainPresentModesCreateInfoKHR present_modes_info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR,
        .presentModeCount = 1,
        .pPresentModes = &swapchain.present_mode,
    };
    const VkSwapchainCreateInfoKHR create_info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = device.swapchain_maintenance ? &present_modes_info : nullptr,
        .flags = timing_caps.presentAtRelativeTimeSupported ? VkSwapchainCreateFlagsKHR(VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT) : 0u,
        .surface = device.surface,
        .minImageCount = requested_image_count,
        .imageFormat = requested_format,
        .imageColorSpace = swapchain.color_space,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .imageSharingMode = device.queue_family_count > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = device.queue_family_count,
        .pQueueFamilyIndices = device.queue_families,
        .preTransform = capabilities.currentTransform,
        .compositeAlpha = composite_alpha,
        .presentMode = swapchain.present_mode,
        .clipped = VK_TRUE,
        .oldSwapchain = old_handle,
    };
    VkSwapchainKHR new_handle = VK_NULL_HANDLE;
    error = error_from_vk(vkCreateSwapchainKHR(device.device, &create_info, nullptr, &new_handle), "vkCreateSwapchainKHR");
    if (error != Error::none)
    {
        retire_swapchain_handle(swapchain);
        return error;
    }

    VkImage images[max_swapchain_images]{};
    uint32 image_count = 0;
    VkResult result = vkGetSwapchainImagesKHR(device.device, new_handle, &image_count, nullptr);
    if (result != VK_SUCCESS || image_count == 0 || image_count > max_swapchain_images)
    {
        vkDestroySwapchainKHR(device.device, new_handle, nullptr);
        retire_swapchain_handle(swapchain);
        return result == VK_SUCCESS ? Error::unsupported : error_from_vk(result, "vkGetSwapchainImagesKHR");
    }
    result = vkGetSwapchainImagesKHR(device.device, new_handle, &image_count, images);
    if (result != VK_SUCCESS)
    {
        vkDestroySwapchainKHR(device.device, new_handle, nullptr);
        retire_swapchain_handle(swapchain);
        return error_from_vk(result, "vkGetSwapchainImagesKHR");
    }

    VkImageView views[max_swapchain_images]{};
    for (uint32 index = 0; index < image_count; ++index)
    {
        const VkImageViewCreateInfo view_info{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = images[index],
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = requested_format,
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .levelCount = 1,
                .layerCount = 1,
            },
        };
        result = vkCreateImageView(device.device, &view_info, nullptr, &views[index]);
        if (result != VK_SUCCESS)
        {
            for (uint32 created = 0; created < index; ++created)
            {
                vkDestroyImageView(device.device, views[created], nullptr);
            }
            vkDestroySwapchainKHR(device.device, new_handle, nullptr);
            retire_swapchain_handle(swapchain);
            return error_from_vk(result, "vkCreateImageView (swapchain)");
        }
    }

    VkSemaphore rendered[max_swapchain_images]{};
    if (!device.swapchain_maintenance)
    {
        const VkSemaphoreCreateInfo semaphore_info{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32 index = 0; index < image_count; ++index)
        {
            result = vkCreateSemaphore(device.device, &semaphore_info, nullptr, &rendered[index]);
            if (result != VK_SUCCESS)
            {
                for (uint32 created = 0; created < index; ++created) vkDestroySemaphore(device.device, rendered[created], nullptr);
                for (uint32 image = 0; image < image_count; ++image) vkDestroyImageView(device.device, views[image], nullptr);
                vkDestroySwapchainKHR(device.device, new_handle, nullptr);
                retire_swapchain_handle(swapchain);
                return error_from_vk(result, "vkCreateSemaphore (swapchain image)");
            }
        }
    }
    retire_swapchain_handle(swapchain);
    swapchain.handle = new_handle;
    swapchain.relative_present = false;
    if (timing_caps.presentAtRelativeTimeSupported)
    {
        // Relative durations need no clock conversion, but Vulkan still requires a domain ID returned for this swapchain.
        VkTimeDomainKHR domain{};
        VkSwapchainTimeDomainPropertiesEXT domains{.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT,
            .timeDomainCount = 1, .pTimeDomains = &domain, .pTimeDomainIds = &swapchain.time_domain_id};
        const VkResult domain_result = device.get_time_domains(device.device, new_handle, &domains, nullptr);
        swapchain.relative_present = (domain_result == VK_SUCCESS || domain_result == VK_INCOMPLETE) && domains.timeDomainCount == 1;
    }
    swapchain.image_count = image_count;
    swapchain.width = extent.width;
    swapchain.height = extent.height;
    swapchain.transform = capabilities.currentTransform;
    swapchain.composite_alpha = composite_alpha;
    swapchain.recreate_required = false;
    for (uint32 index = 0; index < image_count; ++index)
    {
        swapchain.images[index] = images[index];
        swapchain.rendered[index] = rendered[index];
        swapchain.render_views[index] = {
            .state = &device,
            .view = views[index],
            .width = extent.width,
            .height = extent.height,
            .swapchain_view = true,
        };
    }
    return Error::none;
}

} // namespace

Error set_swapchain_format(Device* device, Format format, ColorSpace color_space) noexcept
{
    assert(device && !device->acquired_swapchain);
    if (!device->swapchain || (color_space != ColorSpace::srgb && !device->swapchain_color_space_enabled))
        return Error::unsupported;

    Swapchain& swapchain = *device->swapchain;
    const VkColorSpaceKHR requested_color_space = color_space == ColorSpace::extended_srgb_linear
        ? VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT : VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    if (swapchain.format == format && swapchain.color_space == requested_color_space)
        return Error::none;

    const Format old_format = swapchain.format;
    const VkColorSpaceKHR old_color_space = swapchain.color_space;
    swapchain.format = format;
    swapchain.color_space = requested_color_space;
    const Error error = recreate_swapchain(swapchain);
    if (error != Error::none)
    {
        swapchain.format = old_format;
        swapchain.color_space = old_color_space;
        // vkCreateSwapchainKHR retires oldSwapchain even when creation fails.
        if (!swapchain.handle)
            require_error(recreate_swapchain(swapchain), "Swapchain recreation");
    }
    return error;
}

Error set_swapchain_vsync(Device* device, bool enabled) noexcept
{
    assert(device && !device->acquired_swapchain);
    if (!device->swapchain) return Error::unsupported;
    Swapchain& swapchain = *device->swapchain;
    const VkPresentModeKHR requested = enabled ? VK_PRESENT_MODE_FIFO_KHR : VK_PRESENT_MODE_IMMEDIATE_KHR;
    if (swapchain.present_mode == requested) return Error::none;
    const VkPresentModeKHR previous = swapchain.present_mode;
    swapchain.present_mode = requested;
    const Error error = recreate_swapchain(swapchain);
    if (error != Error::none)
    {
        swapchain.present_mode = previous;
        if (!swapchain.handle) require_error(recreate_swapchain(swapchain), "Swapchain recreation");
    }
    return error;
}

bool set_present_interval(Device* device, uint64 nanoseconds) noexcept
{
    device->present_interval_ns = nanoseconds;
    return device->swapchain && device->swapchain->handle && device->swapchain->relative_present;
}

uint32x2 get_drawable_extent(Device* device) noexcept
{
    assert(device && "get_drawable_extent called with a null device");
    assert(!device->acquired_swapchain && "get_drawable_extent must be called outside presentation");
    if (!device->swapchain)
        return {};

    VkSurfaceCapabilitiesKHR capabilities{};
    const Error error = error_from_vk(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device->physical_device, device->surface, &capabilities),
        "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
    if (error != Error::none) return {};
    const VkExtent2D extent = capabilities.currentExtent;
    if (extent.width == UINT_MAX || extent.height == UINT_MAX)
    {
        if (error_callback) error_callback("The display surface does not provide a fixed drawable extent.", false);
        return {};
    }

    Swapchain& swapchain = *device->swapchain;
    if (swapchain.handle && (swapchain.width != extent.width || swapchain.height != extent.height))
    {
        swapchain.recreate_required = true;
    }
    return {
        .x = extent.width,
        .y = extent.height,
    };
}

SwapchainFrame acquire(CommandBuffer* commands) noexcept
{
    assert(commands && commands->state && !commands->swapchain);
    Device* device = commands->state;
    assert(device->swapchain && !device->swapchain->acquired && !device->acquired_swapchain);
    device->poll_presentation_retirement();

    Swapchain* swapchain = device->swapchain;
    detail::PresentContext* present_context = nullptr;

    for (;;)
    {
        if (!swapchain->handle || swapchain->recreate_required)
        {
            const Error error = recreate_swapchain(*swapchain);
            require_error(error, "Swapchain recreation");
            const bool drawable = swapchain->handle && swapchain->width != 0 && swapchain->height != 0;
            if (!drawable)
                return {};
        }

        if (!present_context)
        {
            present_context = &device->present_contexts[device->next_present_context];
            device->wait_present_context(*present_context);
            assert(!present_context->present_pending && !present_context->swapchain);
        }

        uint32 image_index = 0;
        const VkResult result = vkAcquireNextImageKHR(
            device->device,
            swapchain->handle,
            ~uint64{0},
            present_context->acquired,
            VK_NULL_HANDLE,
            &image_index);
        if (result == VK_ERROR_OUT_OF_DATE_KHR)
        {
            swapchain->recreate_required = true;
            continue;
        }
        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
            abort_vk_failure(result, "vkAcquireNextImageKHR");
        assert((image_index < swapchain->image_count) && "swapchain returned an invalid image index");

        swapchain->image_index = image_index;
        swapchain->present_context = present_context;
        swapchain->acquired = true;
        swapchain->recreate_required = result == VK_SUBOPTIMAL_KHR && swapchain_surface_configuration_changed(*swapchain);
        device->acquired_swapchain = swapchain;
        // Its first scope is the acquire semaphore's wait stage (ALL_COMMANDS, submit_commands): the layout transition is ordered after
        // the wait (a NONE first scope gives it no dependency chain to the wait)
        const VkImageMemoryBarrier2 barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .oldLayout = swapchain->initialized[image_index] ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = swapchain->images[image_index],
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .levelCount = 1,
                .layerCount = 1,
            },
        };
        commands->acquire_barrier = barrier;
        commands->swapchain = swapchain;
        swapchain->transition_commands = commands;
        return {
            .render_view = &swapchain->render_views[image_index],
            .extent = {.x = swapchain->width, .y = swapchain->height},
        };
    }
}

namespace
{

struct PreparedTexture
{
    VkFormat view_formats[format_count]{};
    VkImageFormatListCreateInfo format_list{
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
    };
    VkImageCreateInfo image_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    };
};

void prepare_texture(Device& device, const TextureDesc& desc, PreparedTexture& output) noexcept
{
    output = {};
    output.format_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
    output.image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;

    VkImageUsageFlags usage = 0;
    if (has_flag(desc.usage, TextureUsage::sampled)) usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    if (has_flag(desc.usage, TextureUsage::storage)) usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (has_flag(desc.usage, TextureUsage::color_attachment)) usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (has_flag(desc.usage, TextureUsage::depth_stencil_attachment)) usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (has_flag(desc.usage, TextureUsage::transfer_source)) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (has_flag(desc.usage, TextureUsage::transfer_destination)) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    assert((desc.sample_count == 1 || desc.sample_count == 2 || desc.sample_count == 4 || desc.sample_count == 8) &&
           "texture sample_count must be 1, 2, 4 or 8");
    assert((desc.sample_count == 1 || ((desc.type == TextureType::two_d || desc.type == TextureType::two_d_array) && desc.mip_levels == 1 &&
                                       !has_flag(desc.usage, TextureUsage::storage))) &&
           "multisample textures must be 2D or 2D arrays with one mip level and no storage usage");
    const VkImageType image_type = to_vk(desc.type);
    const VkFormat format = to_vk(desc.format);
    const VkFormatFeatureFlags2 sampled_features = required_format_features(TextureUsage::sampled);
    const VkFormatFeatureFlags2 storage_features = required_format_features(TextureUsage::storage);
    const VkFormatFeatureFlags2 color_features = required_format_features(TextureUsage::color_attachment);
    uint32 view_format_count = 1;
    output.view_formats[0] = format;
    for (uint32 value = 0; (desc.mutable_format || desc.srgb_views) && value < format_count; ++value)
    {
        const Format view_format = static_cast<Format>(value);
        if ((!desc.mutable_format && view_format != srgb_view_pair(desc.format))
            || view_format == desc.format || !compatible_view_formats(desc.format, view_format))
            continue;
        const VkFormatFeatureFlags2 view_features = device.format_features[value];
        const bool sampled = has_flag(desc.usage, TextureUsage::sampled) && (view_features & sampled_features) == sampled_features;
        const bool storage = has_flag(desc.usage, TextureUsage::storage) && (view_features & storage_features) == storage_features;
        const bool color = has_flag(desc.usage, TextureUsage::color_attachment) && (view_features & color_features) == color_features;
        if (!sampled && !storage && !color)
            continue;
        assert(view_format_count < format_count);
        output.view_formats[view_format_count++] = to_vk(view_format);
    }

    VkImageCreateFlags image_flags = 0;
    if (desc.type == TextureType::cube || desc.type == TextureType::cube_array) image_flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (view_format_count > 1) image_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;

    output.format_list.viewFormatCount = view_format_count;
    output.format_list.pViewFormats = output.view_formats;
    output.image_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = view_format_count > 1 ? &output.format_list : nullptr,
        .flags = image_flags,
        .imageType = image_type,
        .format = format,
        .extent = {
            .width = desc.extent.x,
            .height = desc.extent.y,
            .depth = desc.extent.z,
        },
        .mipLevels = desc.mip_levels,
        .arrayLayers = desc.layer_count,
        .samples = static_cast<VkSampleCountFlagBits>(desc.sample_count),
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = device.queue_family_count > 1 ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = device.queue_family_count,
        .pQueueFamilyIndices = device.queue_families,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
}

} // namespace

TextureHeap create_texture_heap(Device* device, uint64 byte_count) noexcept
{
    assert(device && "create_texture_heap called with a null device");
    TextureHeapOwner* owner = new TextureHeapOwner{
        .state = device,
    };
    const VkMemoryAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = byte_count,
        .memoryTypeIndex = device->texture_memory_type,
    };
    if (error_from_vk(vkAllocateMemory(device->device, &allocate_info, nullptr, &owner->memory), "vkAllocateMemory (texture heap)", byte_count) != Error::none)
    {
        delete owner;
        return {};
    }
    return {
        .size = byte_count,
        .owner = owner,
    };
}

void destroy_texture_heap(const TextureHeap& heap) noexcept
{
    if (!heap.owner) return;
    vkFreeMemory(heap.owner->state->device, heap.owner->memory, nullptr);
    delete heap.owner;
}

SizeAlign get_texture_size_align(Device* device, const TextureDesc& desc) noexcept
{
    assert(device && "get_texture_size_align called with a null device");
    PreparedTexture texture{};
    prepare_texture(*device, desc, texture);
    if (!supports_image_create_info(*device, texture.image_info))
    {
        if (error_callback) error_callback("The GPU cannot create the requested texture format, usage, or extent.", false);
        return {};
    }
    const VkMemoryRequirements requirements = image_memory_requirements(*device, texture.image_info);
    return {
        .size = requirements.size,
        .align = requirements.alignment,
    };
}

Texture* create_texture(Device* device, const TextureDesc& desc, const TextureHeap& heap, uint64 offset) noexcept
{
    assert(device && heap.owner && heap.owner->state == device);
    PreparedTexture texture{};
    prepare_texture(*device, desc, texture);
    // NVIDIA 621.24 binds a texture at or past byte 4 GiB of its memory 4 GiB lower (docs/known-driver-issues.md): refused, never placed
    const uint64 texture_end = offset + image_memory_requirements(*device, texture.image_info).size;
    if (texture_end > (uint64(1) << 32))
    {
        if (error_callback)
        {
            char message[256];
            snprintf(message, sizeof(message), "create_texture refused: bytes %llu to %llu of its heap are past 4 GiB, where NVIDIA binds a texture "
                "4 GiB lower (docs/known-driver-issues.md).", (unsigned long long)offset, (unsigned long long)texture_end);
            error_callback(message, false);
        }
        return nullptr;
    }

    Texture* result = new Texture{
        .state = device,
        .width = desc.extent.x,
        .height = desc.extent.y,
        .depth = desc.extent.z,
        .layer_count = desc.layer_count,
        .sample_count = desc.sample_count,
        .type = desc.type,
        .format = desc.format,
        .mutable_format = desc.mutable_format,
        .srgb_views = desc.srgb_views,
    };
    if (error_from_vk(vkCreateImage(device->device, &texture.image_info, nullptr, &result->image), "vkCreateImage") != Error::none)
    {
        result->image = VK_NULL_HANDLE;
        delete result;
        return nullptr;
    }
    if (error_from_vk(vkBindImageMemory(device->device, result->image, heap.owner->memory, offset), "vkBindImageMemory") != Error::none)
    {
        delete result;
        return nullptr;
    }
    return result;
}

void destroy_texture(Texture* texture) noexcept
{
    delete texture;
}

Texture* create_external_texture(Device* device, const TextureDesc& desc, void* native_image) noexcept
{
    assert(device && native_image && "create_external_texture needs a device and an image");
    return new Texture{
        .state = device,
        .image = static_cast<VkImage>(native_image),
        .width = desc.extent.x,
        .height = desc.extent.y,
        .depth = desc.extent.z,
        .layer_count = desc.layer_count,
        .sample_count = desc.sample_count,
        .type = desc.type,
        .format = desc.format,
        .mutable_format = desc.mutable_format,
        .srgb_views = desc.srgb_views,
        .external = true,
    };
}

void begin_external_access(CommandBuffer* commands, Texture* texture) noexcept
{
    assert(commands && texture && commands->state == texture->state && texture->external);
    const VkImageMemoryBarrier2 image_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        // After every earlier command of the queue (the previous user's reads); the contents are discarded
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture->image,
        .subresourceRange = {
            .aspectMask = image_aspects(texture->format),
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    record_image_barriers(commands->command_buffer, {&image_barrier, 1});
}

void end_external_access(CommandBuffer* commands, Texture* texture) noexcept
{
    assert(commands && texture && commands->state == texture->state && texture->external);
    const bool depth = has_depth_aspect(texture->format) || has_stencil_aspect(texture->format);
    const VkImageMemoryBarrier2 image_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture->image,
        .subresourceRange = {
            .aspectMask = image_aspects(texture->format),
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    record_image_barriers(commands->command_buffer, {&image_barrier, 1});
}

NativeTextureView create_native_texture_view(Texture* texture, const TextureDescriptorDesc& desc) noexcept
{
    assert(texture && (texture->type == TextureType::two_d || texture->type == TextureType::two_d_array) && desc.base_layer < texture->layer_count);
    const VkFormat format = to_vk(desc.format == Format::undefined ? texture->format : desc.format);
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = texture->image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = format,
        .subresourceRange = {
            .aspectMask = view_aspect(texture->format, desc.aspect),
            .baseMipLevel = desc.base_mip,
            .levelCount = 1,
            .baseArrayLayer = desc.base_layer,
            .layerCount = 1,
        },
    };
    VkImageView view = VK_NULL_HANDLE;
    require_vk(vkCreateImageView(texture->state->device, &view_info, nullptr, &view), "vkCreateImageView (native)");
    const uint32 width = texture->width >> desc.base_mip;
    const uint32 height = texture->height >> desc.base_mip;
    return {
        .image = texture->image,
        .view = view,
        .format = static_cast<uint32>(format),
        .width = width ? width : 1,
        .height = height ? height : 1,
    };
}

void destroy_native_texture_view(Device* device, const NativeTextureView& view) noexcept
{
    assert(device);
    vkDestroyImageView(device->device, static_cast<VkImageView>(view.view), nullptr);
}

void initialize_texture(CommandBuffer* commands, Texture* texture, Stage before, Access before_access, Stage after) noexcept
{
    assert(commands && texture && commands->state == texture->state);
    const bool scoped = before != Stage::all_commands || after != Stage::all_commands;
    // Metadata initialization can access aliased storage and must follow the caller's memory dependency. Unscoped, it follows the
    // pending barriers and every earlier command; scoped, it carries its own dependency into the next flush, beside the pending barriers.
    if (!scoped || commands->pending_initialization_count == 8) flush_barriers(commands);
    const VkImageMemoryBarrier2 image_barrier{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        // Unscoped: join the caller's dependency without making unrelated image writes available again.
        .srcStageMask = to_vk(before),
        .srcAccessMask = to_vk(before_access, commands->state->descriptor_heap),
        .dstStageMask = to_vk(after),
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = texture->image,
        .subresourceRange = {
            .aspectMask = image_aspects(texture->format),
            .levelCount = VK_REMAINING_MIP_LEVELS,
            .layerCount = VK_REMAINING_ARRAY_LAYERS,
        },
    };
    if (scoped) commands->pending_initializations[commands->pending_initialization_count++] = image_barrier;
    else record_image_barriers(commands->command_buffer, {&image_barrier, 1});
}

RenderView* create_render_view(Texture* texture, const RenderViewDesc& desc) noexcept
{
    assert(texture && texture->state && desc.layer_count != 0 && desc.slice + desc.layer_count <= texture->layer_count);

    uint32 width = texture->width >> desc.mip_level;
    uint32 height = texture->height >> desc.mip_level;
    if (width == 0) width = 1;
    if (height == 0) height = 1;
    const Format view_format = desc.format == Format::undefined ? texture->format : desc.format;
    assert((view_format == texture->format || (texture->mutable_format && compatible_view_formats(texture->format, view_format)) ||
            (texture->srgb_views && view_format == srgb_view_pair(texture->format))) &&
           "a render view of another format needs a mutable_format texture and a compatible format, or the sRGB/UNORM pair on srgb_views");
    RenderView* result = new RenderView{
        .state = texture->state,
        .width = width,
        .height = height,
    };
    const VkImageViewUsageCreateInfo view_usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .usage = VkImageUsageFlags(image_aspects(texture->format) == VK_IMAGE_ASPECT_COLOR_BIT
            ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT),
    };
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = &view_usage,
        .image = texture->image,
        .viewType = desc.layer_count > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
        .format = to_vk(desc.format == Format::undefined ? texture->format : desc.format),
        .subresourceRange = {
            .aspectMask = image_aspects(texture->format),
            .baseMipLevel = desc.mip_level,
            .levelCount = 1,
            .baseArrayLayer = desc.slice,
            .layerCount = desc.layer_count,
        },
    };
    if (error_from_vk(vkCreateImageView(texture->state->device, &view_info, nullptr, &result->view), "vkCreateImageView") != Error::none)
    {
        delete result;
        return nullptr;
    }
    return result;
}

void destroy_render_view(RenderView* render_view) noexcept
{
    if (!render_view) return;
    assert(!render_view->swapchain_view && "swapchain render views are owned by their swapchain");
    vkDestroyImageView(render_view->state->device, render_view->view, nullptr);
    delete render_view;
}

namespace
{
void release_descriptor_object(Device& device, DescriptorObject* object) noexcept
{
    if (!object) return;
#if defined(_MSC_VER) && !defined(__clang__)
    if (_InterlockedDecrement(reinterpret_cast<volatile long*>(&object->references))) return;
#else
    if (__atomic_sub_fetch(&object->references, 1, __ATOMIC_ACQ_REL)) return;
#endif
    if (object->view) vkDestroyImageView(device.device, object->view, nullptr);
    if (object->sampler) vkDestroySampler(device.device, object->sampler, nullptr);
    delete object;
}

void copy_descriptor_objects(Device& device, Span<DescriptorObject*> source, Span<DescriptorObject*> destination) noexcept
{
    for (size_t index = 0; index < source.size; ++index)
    {
        DescriptorObject* object = source.data[index];
        if (!object) continue;
#if defined(_MSC_VER) && !defined(__clang__)
        _InterlockedIncrement(reinterpret_cast<volatile long*>(&object->references));
#else
        __atomic_add_fetch(&object->references, 1, __ATOMIC_RELAXED);
#endif
    }
    for (size_t index = 0; index < destination.size; ++index) release_descriptor_object(device, destination.data[index]);
    memmove(destination.data, source.data, source.size * sizeof(DescriptorObject*));
}

void upload_texture_descriptors(TextureDescriptorHeap& heap, uint32 index, uint32 count) noexcept
{
    const Device& device = *heap.state;
    const uint64 stride = device.heap_properties.imageDescriptorSize;
    if (device.descriptor_heap)
    {
        memcpy(heap.storage.range.cpu + uint64(index) * stride, heap.descriptors + uint64(index) * stride, size_t(count * stride));
        return;
    }
    const uint64 sampled_size = device.descriptor_properties.sampledImageDescriptorSize;
    const uint64 storage_size = device.descriptor_properties.storageImageDescriptorSize;
    for (uint32 slot = index; slot < index + count; ++slot)
    {
        memcpy(heap.storage.range.cpu + device.descriptor_offsets[0] + slot * sampled_size, heap.descriptors + slot * stride, size_t(sampled_size));
        memcpy(heap.storage.range.cpu + heap.storage_offset + device.descriptor_offsets[1] + slot * storage_size,
               heap.descriptors + slot * stride + sampled_size, size_t(storage_size));
    }
}
}

TextureDescriptorHeap* create_texture_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    assert(device && capacity);
    VkDeviceSize storage_offset = 0;
    VkDeviceSize size = uint64(capacity) * device->heap_properties.imageDescriptorSize;
    if (!device->descriptor_heap)
    {
        storage_offset = align_up(device->descriptor_offsets[0] + uint64(capacity) * device->descriptor_properties.sampledImageDescriptorSize,
                                  device->descriptor_properties.descriptorBufferOffsetAlignment);
        size = storage_offset + device->descriptor_offsets[1] + uint64(capacity) * device->descriptor_properties.storageImageDescriptorSize;
        if (capacity > device->descriptor_counts[0] || capacity > device->descriptor_counts[1] ||
            size > device->descriptor_properties.maxResourceDescriptorBufferRange)
        {
            if (error_callback) error_callback("Texture descriptor capacity exceeds the device's descriptor buffer limits.", false);
            return nullptr;
        }
    }
    TextureDescriptorHeap* heap = new TextureDescriptorHeap{
        .state = device,
        .storage = device->allocate_descriptor_heap(size, DescriptorHeapType::texture),
        .capacity = capacity,
        .storage_offset = storage_offset,
    };
    if (!heap->storage.owner)
    {
        delete heap;
        return nullptr;
    }
    heap->descriptors = new byte[uint64(capacity) * device->heap_properties.imageDescriptorSize]{};
    if (!device->descriptor_heap) heap->objects = new DescriptorObject*[capacity]{};
    return heap;
}

void destroy_texture_descriptor_heap(TextureDescriptorHeap* heap) noexcept
{
    if (!heap) return;
    if (heap->objects)
        for (uint32 index = 0; index < heap->capacity; ++index) release_descriptor_object(*heap->state, heap->objects[index]);
    destroy_gpu_heap(heap->storage);
    delete[] heap->objects;
    delete[] heap->descriptors;
    delete heap;
}

SamplerDescriptorHeap* create_sampler_descriptor_heap(Device* device, uint32 capacity) noexcept
{
    assert(device && capacity);
    const VkDeviceSize size = uint64(capacity) * device->heap_properties.samplerDescriptorSize + device->descriptor_offsets[2];
    if (!device->descriptor_heap && (capacity > device->descriptor_counts[2] || size > device->descriptor_properties.maxSamplerDescriptorBufferRange))
    {
        if (error_callback) error_callback("Sampler descriptor capacity exceeds the device's descriptor buffer limits.", false);
        return nullptr;
    }
    SamplerDescriptorHeap* heap = new SamplerDescriptorHeap{
        .state = device,
        .storage = device->allocate_descriptor_heap(size, DescriptorHeapType::sampler),
        .capacity = capacity,
    };
    if (!heap->storage.owner)
    {
        delete heap;
        return nullptr;
    }
    heap->descriptors = new byte[uint64(capacity) * device->heap_properties.samplerDescriptorSize]{};
    if (!device->descriptor_heap) heap->objects = new DescriptorObject*[capacity]{};
    return heap;
}

void destroy_sampler_descriptor_heap(SamplerDescriptorHeap* heap) noexcept
{
    if (!heap) return;
    if (heap->objects)
        for (uint32 index = 0; index < heap->capacity; ++index) release_descriptor_object(*heap->state, heap->objects[index]);
    destroy_gpu_heap(heap->storage);
    delete[] heap->objects;
    delete[] heap->descriptors;
    delete heap;
}

void copy_texture_descriptors(const TextureDescriptorHeap* source, uint32 source_index, TextureDescriptorHeap* destination,
                              uint32 destination_index, uint32 count) noexcept
{
    assert(source && destination && source->state == destination->state);
    assert(source_index <= source->capacity && count <= source->capacity - source_index);
    assert(destination_index <= destination->capacity && count <= destination->capacity - destination_index);
    if (!count || (source == destination && source_index == destination_index)) return;
    if (source->objects) copy_descriptor_objects(*source->state, {source->objects + source_index, count}, {destination->objects + destination_index, count});
    const uint64 stride = source->state->heap_properties.imageDescriptorSize;
    memmove(destination->descriptors + uint64(destination_index) * stride,
            source->descriptors + uint64(source_index) * stride, size_t(count * stride));
    upload_texture_descriptors(*destination, destination_index, count);
}

void copy_sampler_descriptors(const SamplerDescriptorHeap* source, uint32 source_index, SamplerDescriptorHeap* destination,
                              uint32 destination_index, uint32 count) noexcept
{
    assert(source && destination && source->state == destination->state);
    assert(source_index <= source->capacity && count <= source->capacity - source_index);
    assert(destination_index <= destination->capacity && count <= destination->capacity - destination_index);
    if (!count || (source == destination && source_index == destination_index)) return;
    if (source->objects) copy_descriptor_objects(*source->state, {source->objects + source_index, count}, {destination->objects + destination_index, count});
    const uint64 stride = source->state->heap_properties.samplerDescriptorSize;
    memmove(destination->descriptors + uint64(destination_index) * stride,
            source->descriptors + uint64(source_index) * stride, size_t(count * stride));
    memcpy(destination->storage.range.cpu + source->state->descriptor_offsets[2] + uint64(destination_index) * stride,
           destination->descriptors + uint64(destination_index) * stride, size_t(count * stride));
}

void write_texture_descriptor(TextureDescriptorHeap* heap, uint32 index, const Texture* texture, TextureDescriptorType type,
                              const TextureDescriptorDesc& desc) noexcept
{
    assert(heap && texture && index < heap->capacity && heap->state == texture->state);
    Device* device = heap->state;

    const VkImageUsageFlags descriptor_usage = static_cast<VkImageUsageFlags>(
        type == TextureDescriptorType::sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_STORAGE_BIT);

    const VkImageAspectFlags descriptor_aspect = view_aspect(texture->format, desc.aspect);
    const VkImageViewUsageCreateInfo view_usage{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        .usage = descriptor_usage,
    };
    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = &view_usage,
        .image = texture->image,
        .viewType = to_vk_view(texture->type),
        .format = to_vk(desc.format == Format::undefined ? texture->format : desc.format),
        .subresourceRange = {
            .aspectMask = descriptor_aspect,
            .baseMipLevel = desc.base_mip,
            .levelCount = desc.mip_count == 0 ? VK_REMAINING_MIP_LEVELS : desc.mip_count,
            .baseArrayLayer = desc.base_layer,
            .layerCount = desc.layer_count == 0 ? VK_REMAINING_ARRAY_LAYERS : desc.layer_count,
        },
    };
    if (!device->descriptor_heap)
    {
        DescriptorObject* object = new DescriptorObject;
        require_vk(vkCreateImageView(device->device, &view_info, nullptr, &object->view), "vkCreateImageView (descriptor)");
        const VkDescriptorImageInfo image_info{.imageView = object->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorGetInfoEXT get_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = type == TextureDescriptorType::sampled ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            .data = {.pSampledImage = &image_info},
        };
        const uint64 stride = device->heap_properties.imageDescriptorSize;
        byte* cache = heap->descriptors + uint64(index) * stride;
        memset(cache, 0, size_t(stride));
        device->fn.get_descriptor(device->device, &get_info, type == TextureDescriptorType::sampled
            ? device->descriptor_properties.sampledImageDescriptorSize : device->descriptor_properties.storageImageDescriptorSize,
            cache + (type == TextureDescriptorType::sampled ? 0 : device->descriptor_properties.sampledImageDescriptorSize));
        release_descriptor_object(*device, heap->objects[index]);
        heap->objects[index] = object;
        upload_texture_descriptors(*heap, index, 1);
        return;
    }
    const VkImageDescriptorInfoEXT image_descriptor{
        .sType = VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT,
        .pView = &view_info,
        .layout = VK_IMAGE_LAYOUT_GENERAL,
    };
    const VkResourceDescriptorInfoEXT descriptor_info{
        .sType = VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT,
        .type = type == TextureDescriptorType::sampled
            ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
            : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .data = {.pImage = &image_descriptor},
    };
    const VkHostAddressRangeEXT destination{
        .address = heap->descriptors + uint64(index) * device->heap_properties.imageDescriptorSize,
        .size = static_cast<size_t>(device->heap_properties.imageDescriptorSize),
    };
    assert_vk(device->fn.write_resource_descriptors(device->device, 1, &descriptor_info, &destination));
    memcpy(heap->storage.range.cpu + uint64(index) * device->heap_properties.imageDescriptorSize, destination.address, destination.size);
}

void write_sampler_descriptor(SamplerDescriptorHeap* heap, uint32 index, const SamplerDesc& desc) noexcept
{
    assert(heap && index < heap->capacity);
    Device* device = heap->state;
    const VkSamplerCreateInfo sampler_info{
        .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = static_cast<VkFilter>(desc.mag_filter),
        .minFilter = static_cast<VkFilter>(desc.min_filter),
        .mipmapMode = static_cast<VkSamplerMipmapMode>(desc.mip_filter),
        .addressModeU = static_cast<VkSamplerAddressMode>(desc.address_u),
        .addressModeV = static_cast<VkSamplerAddressMode>(desc.address_v),
        .addressModeW = static_cast<VkSamplerAddressMode>(desc.address_w),
        .anisotropyEnable = desc.anisotropic || desc.max_anisotropy > 1 ? VK_TRUE : VK_FALSE,
        .maxAnisotropy = desc.max_anisotropy > 1
            ? (float(desc.max_anisotropy) < device->caps.max_sampler_anisotropy ? float(desc.max_anisotropy) : device->caps.max_sampler_anisotropy)
            : desc.anisotropic ? 4.0f : 1.0f,
        .compareEnable = desc.compare_enabled ? VK_TRUE : VK_FALSE,
        .compareOp = static_cast<VkCompareOp>(desc.compare),
        .maxLod = VK_LOD_CLAMP_NONE,
    };
    const VkHostAddressRangeEXT destination{
        .address = heap->descriptors + uint64(index) * device->heap_properties.samplerDescriptorSize,
        .size = static_cast<size_t>(device->heap_properties.samplerDescriptorSize),
    };
    if (!device->descriptor_heap)
    {
        DescriptorObject* object = new DescriptorObject;
        require_vk(vkCreateSampler(device->device, &sampler_info, nullptr, &object->sampler), "vkCreateSampler (descriptor)");
        const VkDescriptorGetInfoEXT get_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT,
            .type = VK_DESCRIPTOR_TYPE_SAMPLER,
            .data = {.pSampler = &object->sampler},
        };
        device->fn.get_descriptor(device->device, &get_info, destination.size, destination.address);
        release_descriptor_object(*device, heap->objects[index]);
        heap->objects[index] = object;
        memcpy(heap->storage.range.cpu + device->descriptor_offsets[2] + uint64(index) * device->heap_properties.samplerDescriptorSize,
               destination.address, destination.size);
        return;
    }
    assert_vk(device->fn.write_sampler_descriptors(device->device, 1, &sampler_info, &destination));
    memcpy(heap->storage.range.cpu + uint64(index) * device->heap_properties.samplerDescriptorSize, destination.address, destination.size);
}

namespace
{

void assert_spirv(ByteSpan code) noexcept
{
    assert(code.data && code.size >= 5 * sizeof(uint32) && code.size % sizeof(uint32) == 0 &&
           reinterpret_cast<uintptr>(code.data) % alignof(uint32) == 0 && "PSO stages require aligned SPIR-V binaries");
    assert(*reinterpret_cast<const uint32*>(code.data) == 0x07230203u && "PSO stage does not contain SPIR-V");
}

constexpr VkDescriptorSetAndBindingMappingEXT root_mapping{
    .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_AND_BINDING_MAPPING_EXT,
    .bindingCount = 1,
    .resourceMask = VK_SPIRV_RESOURCE_TYPE_UNIFORM_BUFFER_BIT_EXT | VK_SPIRV_RESOURCE_TYPE_READ_ONLY_STORAGE_BUFFER_BIT_EXT,
    .source = VK_DESCRIPTOR_MAPPING_SOURCE_PUSH_ADDRESS_EXT,
    .sourceData = {.pushAddressOffset = 0},
};

ByteSpan shader_code(Device* device, const ShaderStage& stage) noexcept
{
    if (!stage.code.size) return {};
    uint32 magic = 0;
    if (stage.code.data && stage.code.size >= sizeof(magic)) memcpy(&magic, stage.code.data, sizeof(magic));
    if (magic == 0x07230203u && device->descriptor_heap) return stage.code;
    const ByteSpan code = detail::shader_package_code(stage.code, !device->descriptor_heap);
    if (!code.size && error_callback)
        error_callback(magic == 0x07230203u
            ? "This device requires a NoGraphicsAPI shader package. Build shaders with NoGraphicsAPI_compile_slang or tools/compile_shader.py."
            : "Invalid NoGraphicsAPI shader package. Rebuild the shader with the matching NoGraphicsAPI tools.", false);
    return code;
}

struct RasterTargets
{
    Span<const ColorTargetDesc> color_targets = {};
    Format depth_format = Format::undefined;
    Format stencil_format = Format::undefined;
    uint32 sample_count = 1;
    bool alpha_to_coverage = false;
    uint32 view_mask = 0;
};

// A line on stderr (Core's log in Surfbird: no fprintf there)
#if defined(_MSC_VER) && !defined(__clang__)
static void stat_line(const char* format, ...) noexcept
{
    char line[512];
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    fputs(line, stderr);
}
#else
static void stat_line(const char* format, ...) noexcept __attribute__((format(printf, 1, 2)));
static void stat_line(const char* format, ...) noexcept
{
    char line[512];
    __builtin_va_list arguments;
    __builtin_va_start(arguments, format);
    vsnprintf(line, sizeof(line), format, arguments);
    __builtin_va_end(arguments);
    fputs(line, stderr);
}
#endif

// One PSO created (get_pipeline_stats), with the driver's creation feedback (Vulkan 1.3): its duration when the driver gave one
static void count_pipeline(Device* device, const VkPipelineCreationFeedback& feedback) noexcept
{
    const uint64 elapsed = (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) ? feedback.duration : 0;
#if defined(_MSC_VER) && !defined(__clang__)
    _InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(&device->pipelines_created), 1);
    _InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(&device->pipeline_create_ns), static_cast<long long>(elapsed));
#else
    __atomic_add_fetch(&device->pipelines_created, 1ull, __ATOMIC_RELAXED);
    __atomic_add_fetch(&device->pipeline_create_ns, elapsed, __ATOMIC_RELAXED);
#endif
}

// DeviceDesc::pipeline_executable_statistics: one line per executable statistic, "NGA_STAT <entry> <executable> <name> = <value>" on stderr
static void report_pipeline_statistics(Device* device, VkPipeline pipeline, const char* entry) noexcept
{
    if (!device->pipeline_statistics)
        return;
    const VkPipelineInfoKHR info{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
    uint32 executable_count = 0;
    if (device->fn.get_pipeline_executable_properties(device->device, &info, &executable_count, nullptr) != VK_SUCCESS)
        return;
    VkPipelineExecutablePropertiesKHR executables[8];
    executable_count = executable_count < 8u ? executable_count : 8u;
    for (uint32 i = 0; i < executable_count; ++i)
        executables[i] = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR};
    device->fn.get_pipeline_executable_properties(device->device, &info, &executable_count, executables);
    for (uint32 i = 0; i < executable_count; ++i)
    {
        const VkPipelineExecutableInfoKHR executable{.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, .pipeline = pipeline, .executableIndex = i};
        VkPipelineExecutableStatisticKHR statistics[32];
        uint32 count = 32;
        for (uint32 k = 0; k < count; ++k)
            statistics[k] = {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR};
        const VkResult result = device->fn.get_pipeline_executable_statistics(device->device, &executable, &count, statistics);
        if (result != VK_SUCCESS && result != VK_INCOMPLETE)
            continue;
        stat_line("NGA_STAT %s %s subgroup = %u\n", entry, executables[i].name, executables[i].subgroupSize);
        for (uint32 k = 0; k < count; ++k)
        {
            const VkPipelineExecutableStatisticKHR& statistic = statistics[k];
            switch (statistic.format)
            {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                stat_line("NGA_STAT %s %s %s = %u\n", entry, executables[i].name, statistic.name, statistic.value.b32);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                stat_line("NGA_STAT %s %s %s = %lld\n", entry, executables[i].name, statistic.name, static_cast<long long>(statistic.value.i64));
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                stat_line("NGA_STAT %s %s %s = %llu\n", entry, executables[i].name, statistic.name, static_cast<unsigned long long>(statistic.value.u64));
                break;
            default:
                stat_line("NGA_STAT %s %s %s = %f\n", entry, executables[i].name, statistic.name, statistic.value.f64);
                break;
            }
        }
    }
}

PSO* create_raster_pso(Device* device, const ShaderStage& first_stage, const ShaderStage& fragment, const RasterTargets& targets,
                       const RasterizationState& rasterization_state, bool mesh, const ShaderStage& task = {}) noexcept
{
    const Span<const ColorTargetDesc> color_targets = targets.color_targets;
    assert(device && "PSO creation called with a null device");
    const ByteSpan first_code = shader_code(device, first_stage);
    const ByteSpan task_code = shader_code(device, task);
    const ByteSpan fragment_code = shader_code(device, fragment);
    if (!first_code.size || (task.code.size && !task_code.size) || (fragment.code.size && !fragment_code.size)) return nullptr;
    assert_spirv(first_code);
    if (task_code.size) assert_spirv(task_code);
    if (fragment_code.size) assert_spirv(fragment_code);
    assert((color_targets.size == 0 || color_targets.data) && color_targets.size <= max_color_attachments &&
           "color targets must fit the wrapper's attachment array");
    assert((targets.sample_count == 1 || targets.sample_count == 2 || targets.sample_count == 4 || targets.sample_count == 8) &&
           "PSO sample_count must be 1, 2, 4 or 8");

    const VkShaderModuleCreateInfo task_module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = task_code.size,
        .pCode = reinterpret_cast<const uint32*>(task_code.data),
    };
    const VkShaderModuleCreateInfo first_stage_module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = first_code.size,
        .pCode = reinterpret_cast<const uint32*>(first_code.data),
    };
    const VkShaderModuleCreateInfo fragment_module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = fragment_code.size,
        .pCode = reinterpret_cast<const uint32*>(fragment_code.data),
    };
    const VkShaderDescriptorSetAndBindingMappingInfoEXT mappings[]{
        {.sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .pNext = &task_module_info,
         .mappingCount = 1, .pMappings = &root_mapping},
        {.sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .pNext = &first_stage_module_info,
         .mappingCount = 1, .pMappings = &root_mapping},
        {.sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT, .pNext = &fragment_module_info,
         .mappingCount = 1, .pMappings = &root_mapping},
    };
    const VkPipelineShaderStageCreateInfo stages[]{
        VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = device->descriptor_heap ? static_cast<const void*>(&mappings[0]) : &task_module_info,
            .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
            .pName = task.entry_point,
        },
        VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = device->descriptor_heap ? static_cast<const void*>(&mappings[1]) : &first_stage_module_info,
            .stage = mesh ? VK_SHADER_STAGE_MESH_BIT_EXT : VK_SHADER_STAGE_VERTEX_BIT,
            .pName = first_stage.entry_point,
        },
        VkPipelineShaderStageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = device->descriptor_heap ? static_cast<const void*>(&mappings[2]) : &fragment_module_info,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .pName = fragment.entry_point,
        },
    };
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
    };
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    const VkPipelineViewportStateCreateInfo viewport_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
    };
    const VkPipelineRasterizationStateCreateInfo rasterization{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = static_cast<VkCullModeFlags>(rasterization_state.cull == CullMode::none ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT),
        .frontFace = rasterization_state.cull == CullMode::counter_clockwise ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = rasterization_state.depth_bias_constant != 0.0f ||
                           rasterization_state.depth_bias_clamp != 0.0f ||
                           rasterization_state.depth_bias_slope != 0.0f,
        .depthBiasConstantFactor = rasterization_state.depth_bias_constant,
        .depthBiasClamp = rasterization_state.depth_bias_clamp,
        .depthBiasSlopeFactor = rasterization_state.depth_bias_slope,
        .lineWidth = 1.0f,
    };
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = static_cast<VkSampleCountFlagBits>(targets.sample_count),
        .alphaToCoverageEnable = targets.alpha_to_coverage,
    };
    const VkPipelineDepthStencilStateCreateInfo depth_stencil{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
    };
    VkPipelineColorBlendAttachmentState color_attachments[max_color_attachments]{};
    for (size_t index = 0; index < color_targets.size; ++index)
    {
        const ColorTargetDesc& target = color_targets.data[index];
        color_attachments[index] = {
            .blendEnable = target.blend.enabled,
            .srcColorBlendFactor = to_vk(target.blend.color.source),
            .dstColorBlendFactor = to_vk(target.blend.color.destination),
            .colorBlendOp = static_cast<VkBlendOp>(target.blend.color.operation),
            .srcAlphaBlendFactor = to_vk(target.blend.alpha.source),
            .dstAlphaBlendFactor = to_vk(target.blend.alpha.destination),
            .alphaBlendOp = static_cast<VkBlendOp>(target.blend.alpha.operation),
            .colorWriteMask = target.write_mask,
        };
    }
    const VkPipelineColorBlendStateCreateInfo color_blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = static_cast<uint32>(color_targets.size),
        .pAttachments = color_targets.size ? color_attachments : nullptr,
    };
    constexpr VkDynamicState dynamic_states[]{
        VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT,
        VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT,
        VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
        VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
        VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
        VK_DYNAMIC_STATE_STENCIL_OP,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };
    const VkPipelineDynamicStateCreateInfo dynamic_state{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<uint32>(sizeof(dynamic_states) / sizeof(dynamic_states[0])),
        .pDynamicStates = dynamic_states,
    };
    VkFormat color_formats[max_color_attachments]{};
    for (size_t index = 0; index < color_targets.size; ++index)
    {
        color_formats[index] = to_vk(color_targets.data[index].format);
    }
    const VkPipelineRenderingCreateInfo rendering_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .viewMask = targets.view_mask,
        .colorAttachmentCount = static_cast<uint32>(color_targets.size),
        .pColorAttachmentFormats = color_targets.size ? color_formats : nullptr,
        .depthAttachmentFormat = to_vk(targets.depth_format),
        .stencilAttachmentFormat = to_vk(targets.stencil_format),
    };
    const VkPipelineCreateFlags2CreateInfo flags_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .pNext = &rendering_info,
        .flags = (device->descriptor_heap ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT : VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) |
                 (device->pipeline_statistics ? VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR : 0),
    };
    VkPipelineCreationFeedback feedback{};
    const VkPipelineCreationFeedbackCreateInfo feedback_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
        .pNext = &flags_info,
        .pPipelineCreationFeedback = &feedback,
    };
    const VkGraphicsPipelineCreateInfo pso_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &feedback_info,
        .stageCount = 1u + (task.code.size ? 1u : 0u) + (fragment.code.size ? 1u : 0u),
        .pStages = stages + (task.code.size ? 0u : 1u),
        .pVertexInputState = mesh ? nullptr : &vertex_input,
        .pInputAssemblyState = mesh ? nullptr : &input_assembly,
        .pViewportState = &viewport_state,
        .pRasterizationState = &rasterization,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth_stencil,
        .pColorBlendState = &color_blend,
        .pDynamicState = &dynamic_state,
        .layout = device->pipeline_layout,
        .basePipelineIndex = -1,
    };
    PSO* result = new PSO{
        .state = device,
        .bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS,
    };
    if (error_from_vk(vkCreateGraphicsPipelines(device->device, VK_NULL_HANDLE, 1, &pso_info, nullptr, &result->pso), "vkCreateGraphicsPipelines") != Error::none)
    {
        delete result;
        return nullptr;
    }
    count_pipeline(device, feedback);
    report_pipeline_statistics(device, result->pso, fragment.code.size ? fragment.entry_point : first_stage.entry_point);
    return result;
}

} // namespace

PSO* create_graphics_pso(Device* device, const GraphicsPSODesc& desc) noexcept
{
    return create_raster_pso(device, desc.vertex, desc.fragment, {.color_targets = desc.color_targets, .depth_format = desc.depth_format,
        .stencil_format = desc.stencil_format, .sample_count = desc.sample_count, .alpha_to_coverage = desc.alpha_to_coverage,
        .view_mask = desc.view_mask}, desc.rasterization, false);
}

PSO* create_mesh_pso(Device* device, const MeshPSODesc& desc) noexcept
{
    assert(desc.view_mask < (1ull << device->caps.max_mesh_multiview_view_count) && "mesh PSO view_mask exceeds DeviceCaps::max_mesh_multiview_view_count");
    return create_raster_pso(device, desc.mesh, desc.fragment, {.color_targets = desc.color_targets, .depth_format = desc.depth_format,
        .stencil_format = desc.stencil_format, .sample_count = desc.sample_count, .alpha_to_coverage = desc.alpha_to_coverage,
        .view_mask = desc.view_mask}, desc.rasterization, true, desc.task);
}

PSO* create_compute_pso(Device* device, const ShaderStage& compute) noexcept
{
    assert(device && "create_compute_pso called with a null device");
    const ByteSpan code = shader_code(device, compute);
    if (!code.size) return nullptr;
    assert_spirv(code);

    const VkShaderModuleCreateInfo module_info{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = code.size,
        .pCode = reinterpret_cast<const uint32*>(code.data),
    };
    const VkShaderDescriptorSetAndBindingMappingInfoEXT mapping{
        .sType = VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT,
        .pNext = &module_info,
        .mappingCount = 1,
        .pMappings = &root_mapping,
    };
    const VkPipelineShaderStageCreateInfo stage{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = device->descriptor_heap ? static_cast<const void*>(&mapping) : &module_info,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .pName = compute.entry_point,
    };
    const VkPipelineCreateFlags2CreateInfo flags_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
        .flags = (device->descriptor_heap ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT : VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT) |
                 (device->pipeline_statistics ? VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR : 0),
    };
    VkPipelineCreationFeedback feedback{};
    const VkPipelineCreationFeedbackCreateInfo feedback_info{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO,
        .pNext = &flags_info,
        .pPipelineCreationFeedback = &feedback,
    };
    const VkComputePipelineCreateInfo pso_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = &feedback_info,
        .stage = stage,
        .layout = device->pipeline_layout,
        .basePipelineIndex = -1,
    };
    PSO* result = new PSO{
        .state = device,
        .bind_point = VK_PIPELINE_BIND_POINT_COMPUTE,
    };
    if (error_from_vk(vkCreateComputePipelines(device->device, VK_NULL_HANDLE, 1, &pso_info, nullptr, &result->pso), "vkCreateComputePipelines") != Error::none)
    {
        delete result;
        return nullptr;
    }
    count_pipeline(device, feedback);
    report_pipeline_statistics(device, result->pso, compute.entry_point);
    return result;
}

void destroy_pso(PSO* pso) noexcept
{
    delete pso;
}

CommandPool* create_command_pool(Device* device, uint32 queue_index) noexcept
{
    assert(device && queue_index < device->queue_count && "create_command_pool requires an available queue index");
    CommandPool* pool = new CommandPool{.state = device, .timestamps = device->queues[queue_index].timestamps,
                                       .queue_flags = device->queues[queue_index].flags};
    const VkCommandPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = device->queues[queue_index].family_index,
    };
    if (error_from_vk(vkCreateCommandPool(device->device, &pool_info, nullptr, &pool->command_pool), "vkCreateCommandPool") != Error::none)
    {
        delete pool;
        return nullptr;
    }
    return pool;
}

void destroy_command_pool(CommandPool* pool) noexcept
{
    if (!pool) return;
    while (pool->first)
    {
        CommandBuffer* commands = pool->first;
        assert(!commands->swapchain && "an acquired swapchain image must be presented before destroying its command pool");
        pool->first = commands->next;
        if (commands->timestamp_pool) vkDestroyQueryPool(pool->state->device, commands->timestamp_pool, nullptr);
        free(commands->timestamp_destinations);
        free(commands->timestamp_results);
        if (commands->statistics_pool) vkDestroyQueryPool(pool->state->device, commands->statistics_pool, nullptr);
        free(commands->statistics_destinations);
        free(commands->statistics_results);
        delete commands;
    }
    vkDestroyCommandPool(pool->state->device, pool->command_pool, nullptr);
    delete pool;
}

void reset_command_pool(CommandPool* pool) noexcept
{
    assert(pool && pool->state && pool->command_pool);
    for (CommandBuffer* commands = pool->first; commands; commands = commands->next)
    {
        assert(!commands->swapchain && "an acquired swapchain image must be presented before resetting its command pool");
        commands->submitted = false;
        commands->timestamp_count = 0;
        commands->statistics_count = 0;
        commands->statistics_active = false;
    }
    assert_vk(vkResetCommandPool(pool->state->device, pool->command_pool, 0));
    pool->next_buffer = pool->first;
}

void read_timestamps(CommandPool* pool) noexcept
{
    assert(pool && pool->state);
    for (CommandBuffer* commands = pool->first; commands; commands = commands->next)
    {
        if (!commands->submitted || commands->timestamp_count == 0) continue;
        assert_vk(vkGetQueryPoolResults(pool->state->device, commands->timestamp_pool, 0, commands->timestamp_count,
                                       sizeof(uint64) * commands->timestamp_count, commands->timestamp_results, sizeof(uint64), VK_QUERY_RESULT_64_BIT));
        for (uint32 index = 0; index < commands->timestamp_count; ++index)
            *commands->timestamp_destinations[index] = commands->timestamp_results[index];
        commands->timestamp_count = 0;
    }
    constexpr uint32 statistics_values = sizeof(PipelineStatistics) / sizeof(uint64);
    for (CommandBuffer* commands = pool->first; commands; commands = commands->next)
    {
        if (!commands->submitted || commands->statistics_count == 0) continue;
        assert_vk(vkGetQueryPoolResults(pool->state->device, commands->statistics_pool, 0, commands->statistics_count,
                                       sizeof(PipelineStatistics) * commands->statistics_count, commands->statistics_results,
                                       sizeof(PipelineStatistics), VK_QUERY_RESULT_64_BIT));
        for (uint32 index = 0; index < commands->statistics_count; ++index)
        {
            const uint64* values = commands->statistics_results + index * statistics_values;
            *commands->statistics_destinations[index] = {.input_primitives = values[0], .vertex_shader_invocations = values[1],
                                                         .clipping_primitives = values[2], .fragment_shader_invocations = values[3],
                                                         .compute_shader_invocations = values[4]};
        }
        commands->statistics_count = 0;
    }
}

bool get_calibrated_timestamps(Device* device, CalibratedTimestamps& out) noexcept
{
    out = {};
    if (!device->get_calibrated_timestamps) return false;
    const VkCalibratedTimestampInfoKHR infos[2]{
        {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, .timeDomain = VK_TIME_DOMAIN_DEVICE_KHR},
        {.sType = VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_KHR, .timeDomain = device->host_time_domain},
    };
    uint64 values[2]{};
    uint64 deviation = 0;
    if (device->get_calibrated_timestamps(device->device, 2, infos, values, &deviation) != VK_SUCCESS) return false;
    out.gpu = values[0];
    out.host = values[1];
    out.max_deviation_ns = deviation;
    out.host_domain = device->host_time_domain == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR ? HostTimeDomain::query_performance_counter
                                                                                                : HostTimeDomain::clock_monotonic;
    return true;
}

namespace
{

// A name not among the first `searched` published ones: under the names' lock (held for this insert only, once per new name and
// device), looked for again past the names published meanwhile, else written and published with the count (release)
uint32 intern_checkpoint_name(Device* device, const char* name, uint32 searched) noexcept
{
#if defined(_MSC_VER) && !defined(__clang__)
    while (_InterlockedExchange(reinterpret_cast<volatile long*>(&device->checkpoint_name_lock), 1)) _mm_pause();
#else
    while (__atomic_exchange_n(&device->checkpoint_name_lock, 1u, __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
#endif
    const uint32 count = device->checkpoint_name_count;
    uint32 index = searched;
    while (index < count && strncmp(device->checkpoint_names[index], name, Device::checkpoint_name_bytes - 1) != 0) ++index;
    if (index == count && count < Device::checkpoint_name_capacity)
    {
        for (uint32 byte = 0; byte < Device::checkpoint_name_bytes - 1 && name[byte]; ++byte)
            device->checkpoint_names[index][byte] = name[byte];
#if defined(_MSC_VER) && !defined(__clang__)
        _InterlockedExchange(reinterpret_cast<volatile long*>(&device->checkpoint_name_count), static_cast<long>(count + 1));
#else
        __atomic_store_n(&device->checkpoint_name_count, count + 1, __ATOMIC_RELEASE);
#endif
    }
#if defined(_MSC_VER) && !defined(__clang__)
    _InterlockedExchange(reinterpret_cast<volatile long*>(&device->checkpoint_name_lock), 0);
#else
    __atomic_store_n(&device->checkpoint_name_lock, 0u, __ATOMIC_RELEASE);
#endif
    return index;
}

} // namespace

void begin_debug_label(CommandBuffer* commands, const char* name) noexcept
{
    Device* device = commands->state;
    if (device->cmd_set_checkpoint && name)
    {
        // The name's index, interned once (pools record concurrently: the lookup takes no lock, a new name intern_checkpoint_name's);
        // past the capacity, the last slot stands for the rest
        const uint32 published = published_checkpoint_names(device);
        uint32 index = 0;
        while (index < published && strncmp(device->checkpoint_names[index], name, Device::checkpoint_name_bytes - 1) != 0) ++index;
        if (index == published) index = intern_checkpoint_name(device, name, published);
        if (index >= Device::checkpoint_name_capacity) index = Device::checkpoint_name_capacity - 1;
        device->cmd_set_checkpoint(commands->command_buffer, reinterpret_cast<void*>(static_cast<uintptr>(index + 1)));
    }
    if (!device->cmd_begin_label) return;
    const VkDebugUtilsLabelEXT label{.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT, .pLabelName = name};
    device->cmd_begin_label(commands->command_buffer, &label);
}

void end_debug_label(CommandBuffer* commands) noexcept
{
    if (!commands->state->cmd_end_label) return;
    commands->state->cmd_end_label(commands->command_buffer);
}

CommandBuffer* begin_commands(CommandPool* pool) noexcept
{
    assert(pool && pool->state && pool->command_pool);
    CommandBuffer* commands = pool->next_buffer;
    if (commands)
    {
        pool->next_buffer = commands->next;
    }
    else
    {
        commands = new CommandBuffer{.state = pool->state, .command_pool = pool->command_pool, .queue_flags = pool->queue_flags};
        const VkCommandBufferAllocateInfo allocate_info{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = pool->command_pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (error_from_vk(vkAllocateCommandBuffers(pool->state->device, &allocate_info, &commands->command_buffer), "vkAllocateCommandBuffers") != Error::none)
        {
            delete commands;
            return nullptr;
        }
        if (pool->timestamps)
        {
            const VkQueryPoolCreateInfo query_info{
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                .queryCount = pool->state->timestamp_query_count,
            };
            if (error_from_vk(vkCreateQueryPool(pool->state->device, &query_info, nullptr, &commands->timestamp_pool), "vkCreateQueryPool") != Error::none)
            {
                vkFreeCommandBuffers(pool->state->device, pool->command_pool, 1, &commands->command_buffer);
                delete commands;
                return nullptr;
            }
            commands->timestamp_destinations = static_cast<uint64**>(malloc(sizeof(uint64*) * pool->state->timestamp_query_count));
            commands->timestamp_results = static_cast<uint64*>(malloc(sizeof(uint64) * pool->state->timestamp_query_count));
        }
        if (pool->state->statistics_query_count != 0 && (pool->queue_flags & VK_QUEUE_GRAPHICS_BIT))
        {
            // The order of the counters is the bits' order: PipelineStatistics' fields
            const VkQueryPoolCreateInfo query_info{
                .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
                .queryCount = pool->state->statistics_query_count,
                .pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_CLIPPING_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT |
                                      VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT,
            };
            if (error_from_vk(vkCreateQueryPool(pool->state->device, &query_info, nullptr, &commands->statistics_pool), "vkCreateQueryPool") == Error::none)
            {
                commands->statistics_destinations = static_cast<PipelineStatistics**>(malloc(sizeof(PipelineStatistics*) * pool->state->statistics_query_count));
                commands->statistics_results = static_cast<uint64*>(malloc(sizeof(PipelineStatistics) * pool->state->statistics_query_count));
            }
        }
        if (pool->last)
            pool->last->next = commands;
        else
            pool->first = commands;
        pool->last = commands;
    }
    assert(!commands->swapchain);
    const VkCommandBufferBeginInfo begin_info{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    assert_vk(vkBeginCommandBuffer(commands->command_buffer, &begin_info));
    commands->timestamp_count = 0;
    commands->pending_barrier = {};
    commands->acquire_barrier = {};
    commands->pending_initialization_count = 0;
    commands->submitted = false;
    commands->has_epilogue = false;
    commands->texture_descriptors = nullptr;
    commands->sampler_descriptors = nullptr;
    if (commands->timestamp_pool)
        vkResetQueryPool(pool->state->device, commands->timestamp_pool, 0, pool->state->timestamp_query_count);
    if (commands->statistics_pool)
        vkResetQueryPool(pool->state->device, commands->statistics_pool, 0, pool->state->statistics_query_count);
    commands->statistics_count = 0;
    commands->statistics_active = false;
    return commands;
}

void end_commands(CommandBuffer* commands) noexcept
{
    assert(commands);
    flush_barriers(commands);
    VkCommandBuffer command_buffer = commands->command_buffer;
    if (commands->swapchain)
    {
        assert_vk(vkEndCommandBuffer(command_buffer));
        if (!commands->epilogue)
        {
            const VkCommandBufferAllocateInfo allocate_info{
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                .commandPool = commands->command_pool,
                .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                .commandBufferCount = 1,
            };
            require_vk(vkAllocateCommandBuffers(commands->state->device, &allocate_info, &commands->epilogue), "vkAllocateCommandBuffers (epilogue)");
        }
        const VkCommandBufferBeginInfo begin_info{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        command_buffer = commands->epilogue;
        assert_vk(vkBeginCommandBuffer(command_buffer, &begin_info));
        commands->has_epilogue = true;
        Swapchain* swapchain = commands->swapchain;
        assert(swapchain->acquired && swapchain->transition_commands == commands);
        const VkImageMemoryBarrier2 barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = swapchain->images[swapchain->image_index],
            .subresourceRange = {
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .levelCount = 1,
                .layerCount = 1,
            },
        };
        record_image_barriers(command_buffer, {&barrier, 1});
    }
    assert_vk(vkEndCommandBuffer(command_buffer));
}

namespace
{

// Driver workaround (docs/repro-queue-device-lost.md): on NVIDIA (RTX 4090, drivers 596.99 to 621.24), two threads submitting to queues
// of different families at the same time can lose the device. A device with several queue families takes this spin lock around each
// queue submission and present; the GPU still runs the queues concurrently. Held for one driver call only.
void lock_submissions(Device* device) noexcept
{
    if (!device->serialize_submissions) return;
#if defined(_MSC_VER) && !defined(__clang__)
    while (_InterlockedExchange(reinterpret_cast<volatile long*>(&device->submission_lock), 1)) _mm_pause();
#else
    while (__atomic_exchange_n(&device->submission_lock, 1u, __ATOMIC_ACQUIRE)) __builtin_ia32_pause();
#endif
}

void unlock_submissions(Device* device) noexcept
{
    if (!device->serialize_submissions) return;
#if defined(_MSC_VER) && !defined(__clang__)
    _InterlockedExchange(reinterpret_cast<volatile long*>(&device->submission_lock), 0);
#else
    __atomic_store_n(&device->submission_lock, 0u, __ATOMIC_RELEASE);
#endif
}

void submit_commands(Device* device, const SubmitDesc& desc, uint32 queue_index, VkSemaphore wait_semaphore, VkSemaphore signal_semaphore,
                     VkFence fence = VK_NULL_HANDLE) noexcept
{
    detail::Queue* queue = &device->queues[queue_index];
    TimelineSemaphore* completion = desc.completion.semaphore;
    assert(completion);
    assert(desc.waits.data || desc.waits.size == 0);
    size_t command_count = desc.commands.size;
    for (size_t index = 0; index < desc.commands.size; ++index)
    {
        assert(desc.commands.data[index]);
        if (desc.commands.data[index]->has_epilogue) ++command_count;
    }
    if (command_count > queue->command_submit_capacity)
    {
        queue->command_submit_capacity = queue->command_submit_capacity == 0 ? 4 : queue->command_submit_capacity * 2;
        if (queue->command_submit_capacity < command_count) queue->command_submit_capacity = command_count;
        queue->command_submit_infos = static_cast<VkCommandBufferSubmitInfo*>(
            realloc(queue->command_submit_infos, queue->command_submit_capacity * sizeof(VkCommandBufferSubmitInfo)));
    }
    for (size_t index = 0; index < desc.commands.size; ++index)
    {
        CommandBuffer* commands = desc.commands.data[index];
        assert(commands);
        queue->command_submit_infos[index] = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = commands->command_buffer,
            .deviceMask = 1,
        };
    }
    // Presentation transitions must follow every suspended/resumed segment.
    size_t epilogue_index = desc.commands.size;
    for (size_t index = 0; index < desc.commands.size; ++index)
    {
        CommandBuffer* commands = desc.commands.data[index];
        if (commands->has_epilogue)
        {
            queue->command_submit_infos[epilogue_index++] = {
                .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
                .commandBuffer = commands->epilogue,
                .deviceMask = 1,
            };
        }
    }
    const size_t wait_count = desc.waits.size + (wait_semaphore ? 1 : 0);
    if (wait_count > queue->wait_submit_capacity)
    {
        queue->wait_submit_capacity = queue->wait_submit_capacity == 0 ? 4 : queue->wait_submit_capacity * 2;
        if (queue->wait_submit_capacity < wait_count) queue->wait_submit_capacity = wait_count;
        queue->wait_submit_infos = static_cast<VkSemaphoreSubmitInfo*>(
            realloc(queue->wait_submit_infos, queue->wait_submit_capacity * sizeof(VkSemaphoreSubmitInfo)));
    }
    for (size_t index = 0; index < desc.waits.size; ++index)
    {
        const TimelinePoint point = desc.waits.data[index];
        assert(point.semaphore);
        queue->wait_submit_infos[index] = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = point.semaphore->semaphore,
            .value = point.value,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
    }
    if (wait_semaphore)
    {
        queue->wait_submit_infos[desc.waits.size] = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = wait_semaphore,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
    }
    VkSemaphoreSubmitInfo signal_infos[3]{
        {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = completion->semaphore,
            .value = desc.completion.value,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        },
    };
    uint32 signal_count = 1;
    if (signal_semaphore)
    {
        signal_infos[signal_count++] = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = signal_semaphore,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
        signal_infos[signal_count++] = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = device->presentation_retirement,
            .value = device->next_presentation_retirement(),
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        };
    }
    const VkSubmitInfo2 submit_info{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = static_cast<uint32>(wait_count),
        .pWaitSemaphoreInfos = queue->wait_submit_infos,
        .commandBufferInfoCount = static_cast<uint32>(command_count),
        .pCommandBufferInfos = queue->command_submit_infos,
        .signalSemaphoreInfoCount = signal_count,
        .pSignalSemaphoreInfos = signal_infos,
    };
    lock_submissions(device);
    const VkResult submitted = vkQueueSubmit2(queue->queue, 1, &submit_info, fence);
    unlock_submissions(device);
    // A failed submission is fatal in every build: its timeline value would never be signaled and the next wait would block for ever
    if (submitted == VK_ERROR_DEVICE_LOST) check_device_result(device, submitted, "vkQueueSubmit2");
    else if (submitted != VK_SUCCESS) abort_vk_failure(submitted, "vkQueueSubmit2");
    for (size_t index = 0; index < desc.commands.size; ++index) desc.commands.data[index]->submitted = true;
}

} // namespace

void submit(Device* device, const SubmitDesc& desc, uint32 queue_index) noexcept
{
    assert(device && queue_index < device->queue_count && "submit requires an available queue index");
    assert(desc.commands.data || desc.commands.size == 0);
#if !defined(NDEBUG)
    for (size_t index = 0; index < desc.commands.size; ++index)
        assert(desc.commands.data[index] && !desc.commands.data[index]->swapchain && "swapchain commands require submit_and_present");
#endif
    submit_commands(device, desc, queue_index, VK_NULL_HANDLE, VK_NULL_HANDLE);
}

void submit_and_present(Device* device, const SubmitDesc& desc) noexcept
{
    assert(device);
    assert(desc.commands.data || desc.commands.size == 0);
    Swapchain* swapchain = device->swapchain;
    assert(swapchain && swapchain->acquired && swapchain->transition_commands && swapchain->present_context);
#if !defined(NDEBUG)
    bool contains_swapchain = false;
    for (size_t index = 0; index < desc.commands.size; ++index)
    {
        assert(desc.commands.data[index] && (!desc.commands.data[index]->swapchain || desc.commands.data[index] == swapchain->transition_commands));
        if (desc.commands.data[index] == swapchain->transition_commands) contains_swapchain = true;
    }
    assert(contains_swapchain && "presentation submission must include the acquired command buffer");
#endif
    detail::PresentContext& present_context = *swapchain->present_context;
    assert(!present_context.present_pending && !present_context.swapchain);
    assert_vk(vkResetFences(device->device, 1, &present_context.presented));
    const VkSemaphore rendered = device->swapchain_maintenance ? present_context.rendered : swapchain->rendered[swapchain->image_index];
    submit_commands(device, desc, 0, present_context.acquired, rendered, device->swapchain_maintenance ? VK_NULL_HANDLE : present_context.presented);
    swapchain->transition_commands->swapchain = nullptr;
    swapchain->transition_commands = nullptr;
    swapchain->initialized[swapchain->image_index] = true;

    const VkSwapchainPresentFenceInfoKHR fence_info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR,
        .swapchainCount = 1,
        .pFences = &present_context.presented,
    };
    const VkPresentTimingInfoEXT timing{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT,
        .flags = VK_PRESENT_TIMING_INFO_PRESENT_AT_RELATIVE_TIME_BIT_EXT | VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT,
        .targetTime = device->present_interval_ns, .timeDomainId = swapchain->time_domain_id,
        .targetTimeDomainPresentStage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_VISIBLE_BIT_EXT};
    const VkPresentTimingsInfoEXT timings{.sType = VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT,
        .pNext = device->swapchain_maintenance ? &fence_info : nullptr, .swapchainCount = 1, .pTimingInfos = &timing};
    const VkPresentInfoKHR present_info{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .pNext = swapchain->relative_present && device->present_interval_ns ? &timings : timings.pNext,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &rendered,
        .swapchainCount = 1,
        .pSwapchains = &swapchain->handle,
        .pImageIndices = &swapchain->image_index,
    };
    lock_submissions(device);
    const VkResult result = vkQueuePresentKHR(device->queues[0].queue, &present_info);
    unlock_submissions(device);
    if (result == VK_ERROR_DEVICE_LOST) check_device_result(device, result, "vkQueuePresentKHR");
    present_context.present_pending = true;
    present_context.swapchain = swapchain->handle;
    swapchain->present_context = nullptr;
    swapchain->acquired = false;
    device->acquired_swapchain = nullptr;
    device->next_present_context = (device->next_present_context + 1) % device->present_context_count;
    if (result == VK_ERROR_OUT_OF_DATE_KHR)
        swapchain->recreate_required = true;
    else if (result == VK_SUBOPTIMAL_KHR)
        swapchain->recreate_required = swapchain->recreate_required || swapchain_surface_configuration_changed(*swapchain);
    else if (result != VK_SUCCESS)
        abort_vk_failure(result, "vkQueuePresentKHR");
}

void wait_idle(Device* device) noexcept
{
    assert(device && "wait_idle called with a null device");
    assert(!device->acquired_swapchain && "wait_idle is not allowed while a swapchain image is acquired");
    check_device_result(device, vkDeviceWaitIdle(device->device), "vkDeviceWaitIdle");
    device->drain_contexts();
    device->next_present_context = 0;
}

const DeviceCaps& get_device_caps(const Device* device) noexcept
{
    assert(device && "get_device_caps called with a null device");
    return device->caps;
}

PipelineStats get_pipeline_stats(const Device* device) noexcept
{
    assert(device && "get_pipeline_stats called with a null device");
#if defined(_MSC_VER) && !defined(__clang__)
    return {.created = static_cast<uint64>(_InterlockedOr64(reinterpret_cast<volatile long long*>(const_cast<uint64*>(&device->pipelines_created)), 0)),
            .create_ns = static_cast<uint64>(_InterlockedOr64(reinterpret_cast<volatile long long*>(const_cast<uint64*>(&device->pipeline_create_ns)), 0))};
#else
    return {.created = __atomic_load_n(&device->pipelines_created, __ATOMIC_RELAXED),
            .create_ns = __atomic_load_n(&device->pipeline_create_ns, __ATOMIC_RELAXED)};
#endif
}

MemoryBudget get_memory_budget(const Device* device) noexcept
{
    assert(device);
    VkPhysicalDeviceMemoryBudgetPropertiesEXT heaps{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &heaps};
    vkGetPhysicalDeviceMemoryProperties2(device->physical_device, &properties);
    MemoryBudget result{};
    for (uint32 heap = 0; heap < properties.memoryProperties.memoryHeapCount; ++heap)
    {
        if (properties.memoryProperties.memoryHeaps[heap].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
        {
            result.budget += heaps.heapBudget[heap];
            result.usage += heaps.heapUsage[heap];
        }
    }
    return result;
}

VulkanHandles get_vulkan_handles(const Device* device, uint32 queue_index) noexcept
{
    assert(device && queue_index < device->queue_count);
    // Queues are made family by family, in order: the index within the family counts the earlier queues of the same family
    uint32 index_in_family = 0;
    for (uint32 index = 0; index < queue_index; ++index)
        index_in_family += device->queues[index].family_index == device->queues[queue_index].family_index ? 1u : 0u;
    return {
        .instance = device->instance,
        .physical_device = device->physical_device,
        .device = device->device,
        .queue_family_index = device->queues[queue_index].family_index,
        .queue_index = index_in_family,
    };
}

bool supports_texture_format(const Device* device, Format format, TextureUsage usage) noexcept
{
    assert(device && static_cast<uint32>(format) < format_count && has_valid_texture_usage_bits(usage));

    const TextureFormatInfo info = get_texture_format_info(format);
    if ((info.depth || info.stencil) && has_flag(usage, TextureUsage::color_attachment))
    {
        return false;
    }
    if (!info.depth && !info.stencil && has_flag(usage, TextureUsage::depth_stencil_attachment))
    {
        return false;
    }
    if (info.depth && info.stencil && (has_flag(usage, TextureUsage::transfer_source) || has_flag(usage, TextureUsage::transfer_destination)))
    {
        return false;
    }
    switch (texture_compression(format))
    {
    case TextureCompression::none: break;
    case TextureCompression::etc2:
        if (!device->texture_compression_etc2)
            return false;
        break;
    case TextureCompression::astc:
        if (!device->caps.texture_compression_astc)
            return false;
        break;
    case TextureCompression::bc:
        if (!device->caps.texture_compression_bc)
            return false;
        break;
    }

    const VkFormatFeatureFlags2 available = device->format_features[static_cast<uint32>(format)];
    const VkFormatFeatureFlags2 required = required_format_features(usage);
    return (available & required) == required;
}

void bind_pso(CommandBuffer* commands, const PSO* pso) noexcept
{
    assert(commands && pso);
    vkCmdBindPipeline(commands->command_buffer, pso->bind_point, pso->pso);
}

VkDeviceMemoryImageCopyKHR make_texture_copy_region(const Texture& texture, const TextureCopyDesc& copy, GpuRange memory) noexcept
{
    uint32 mip_width = texture.width >> copy.mip_level;
    uint32 mip_height = texture.height >> copy.mip_level;
    uint32 mip_depth = texture.depth >> copy.mip_level;
    if (mip_width == 0) mip_width = 1;
    if (mip_height == 0) mip_height = 1;
    if (mip_depth == 0) mip_depth = 1;

    const uint32 width = copy.extent.x == 0 ? mip_width - copy.offset.x : copy.extent.x;
    const TextureFormatInfo format_info = get_texture_format_info(texture.format);
    const uint64 row_pitch = copy.row_pitch_bytes == 0
                                 ? divide_up(width, format_info.block_extent.x) * format_info.bytes_per_block
                                 : copy.row_pitch_bytes;
    assert((copy.slice_pitch_bytes == 0 || row_pitch != 0) && "slice pitch conversion requires a non-zero row pitch");
    return {
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(memory.gpu)),
            .size = memory.size,
        },
        .addressFlags = texture.state->address_flags,
        .addressRowLength = static_cast<uint32>(copy.row_pitch_bytes / format_info.bytes_per_block * format_info.block_extent.x),
        .addressImageHeight = copy.slice_pitch_bytes == 0 ? 0u : static_cast<uint32>(copy.slice_pitch_bytes / row_pitch * format_info.block_extent.y),
        .imageSubresource = {
            .aspectMask = image_aspects(texture.format),
            .mipLevel = copy.mip_level,
            .baseArrayLayer = copy.base_slice,
            .layerCount = copy.slice_count == 0 ? texture.layer_count - copy.base_slice : copy.slice_count,
        },
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .imageOffset = {
            .x = static_cast<int32>(copy.offset.x),
            .y = static_cast<int32>(copy.offset.y),
            .z = static_cast<int32>(copy.offset.z),
        },
        .imageExtent = {
            .width = width,
            .height = copy.extent.y == 0 ? mip_height - copy.offset.y : copy.extent.y,
            .depth = copy.extent.z == 0 ? mip_depth - copy.offset.z : copy.extent.z,
        },
    };
}

namespace
{
VkBufferImageCopy2 buffer_texture_copy_region(const VkDeviceMemoryImageCopyKHR& region, uint64 offset) noexcept
{
    return {
        .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
        .bufferOffset = offset,
        .bufferRowLength = region.addressRowLength,
        .bufferImageHeight = region.addressImageHeight,
        .imageSubresource = region.imageSubresource,
        .imageOffset = region.imageOffset,
        .imageExtent = region.imageExtent,
    };
}

void bind_indices(CommandBuffer* commands, GpuRange indices, IndexType type) noexcept
{
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(indices, &offset));
        vkCmdBindIndexBuffer2(commands->command_buffer, buffer, offset, indices.size, static_cast<VkIndexType>(type));
        return;
    }
    const VkBindIndexBuffer3InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(indices.gpu)),
            .size = indices.size,
        },
        .addressFlags = commands->state->address_flags,
        .indexType = static_cast<VkIndexType>(type),
    };
    commands->state->fn.cmd_bind_index_buffer(commands->command_buffer, &info);
}

void emit_root_pointer(CommandBuffer* commands, const void* root) noexcept
{
    flush_barriers(commands);
    if (!root) return;
    assert(reinterpret_cast<uintptr>(root) % commands->state->caps.root_alignment == 0);
    if (!commands->state->descriptor_heap)
    {
        vkCmdPushConstants(commands->command_buffer, commands->state->pipeline_layout, descriptor_stages, 0, sizeof(root), &root);
        return;
    }
    const VkPushDataInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT,
        .data = {.address = &root, .size = sizeof(root)},
    };
    commands->state->fn.cmd_push_data(commands->command_buffer, &info);
}

void bind_descriptor_buffers(CommandBuffer& commands) noexcept
{
    Device& device = *commands.state;
    VkDescriptorBufferBindingInfoEXT bindings[2]{};
    uint32 binding_count = 0;
    if (commands.texture_descriptors)
        bindings[binding_count++] = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
            .address = reinterpret_cast<uintptr>(commands.texture_descriptors->storage.range.gpu), .usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT};
    const uint32 sampler_binding = binding_count;
    if (commands.sampler_descriptors)
        bindings[binding_count++] = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
            .address = reinterpret_cast<uintptr>(commands.sampler_descriptors->storage.range.gpu), .usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT};
    device.fn.cmd_bind_descriptor_buffers(commands.command_buffer, binding_count, bindings);
    for (VkPipelineBindPoint point : {VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE})
    {
        if (!(commands.queue_flags & (point == VK_PIPELINE_BIND_POINT_GRAPHICS ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT))) continue;
        if (commands.texture_descriptors)
        {
            const uint32 indices[]{0, 0};
            const VkDeviceSize offsets[]{0, commands.texture_descriptors->storage_offset};
            device.fn.cmd_set_descriptor_offsets(commands.command_buffer, point, device.pipeline_layout, 1, 2, indices, offsets);
        }
        if (commands.sampler_descriptors)
        {
            const VkDeviceSize offset = 0;
            device.fn.cmd_set_descriptor_offsets(commands.command_buffer, point, device.pipeline_layout, 3, 1, &sampler_binding, &offset);
        }
    }
}
}

void set_texture_descriptor_heap(CommandBuffer* commands, TextureDescriptorHeap* heap) noexcept
{
    assert(commands && heap && commands->state == heap->state);
    commands->texture_descriptors = heap; // end_native_commands binds it again
    if (!commands->state->descriptor_heap)
    {
        bind_descriptor_buffers(*commands);
        return;
    }
    const VkPhysicalDeviceDescriptorHeapPropertiesEXT& properties = commands->state->heap_properties;
    VkBindHeapInfoEXT bind_info{};
    make_heap_bind_info(
        gpu_range(heap->storage),
        properties.imageDescriptorAlignment > properties.bufferDescriptorAlignment
            ? properties.imageDescriptorAlignment
            : properties.bufferDescriptorAlignment,
        properties.minResourceHeapReservedRange,
        bind_info);
    commands->state->fn.cmd_bind_texture_heap(commands->command_buffer, &bind_info);
}

void set_sampler_descriptor_heap(CommandBuffer* commands, SamplerDescriptorHeap* heap) noexcept
{
    assert(commands && heap && commands->state == heap->state);
    commands->sampler_descriptors = heap; // end_native_commands binds it again
    if (!commands->state->descriptor_heap)
    {
        bind_descriptor_buffers(*commands);
        return;
    }
    const VkPhysicalDeviceDescriptorHeapPropertiesEXT& properties = commands->state->heap_properties;
    VkBindHeapInfoEXT bind_info{};
    make_heap_bind_info(gpu_range(heap->storage), properties.samplerDescriptorAlignment, properties.minSamplerHeapReservedRange, bind_info);
    commands->state->fn.cmd_bind_sampler_heap(commands->command_buffer, &bind_info);
}

void* begin_native_commands(CommandBuffer* commands) noexcept
{
    assert(commands);
    flush_barriers(commands);
    Device& device = *commands->state;
    // On a descriptor heap device, an empty classic set bound first: the heaps unbound, the command buffer in the classic model, as a
    // native library made for it (NGX: its image view handles) expects
    if (device.descriptor_heap)
    {
        if (!device.native_set)
        {
            const VkDescriptorSetLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            require_vk(vkCreateDescriptorSetLayout(device.device, &layout_info, nullptr, &device.native_set_layout), "vkCreateDescriptorSetLayout (native)");
            const VkPipelineLayoutCreateInfo pipeline_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                                           .pSetLayouts = &device.native_set_layout};
            require_vk(vkCreatePipelineLayout(device.device, &pipeline_info, nullptr, &device.native_pipeline_layout), "vkCreatePipelineLayout (native)");
            const VkDescriptorPoolSize size{.type = VK_DESCRIPTOR_TYPE_SAMPLER, .descriptorCount = 1};
            const VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1,
                                                       .pPoolSizes = &size};
            require_vk(vkCreateDescriptorPool(device.device, &pool_info, nullptr, &device.native_pool), "vkCreateDescriptorPool (native)");
            const VkDescriptorSetAllocateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = device.native_pool,
                                                       .descriptorSetCount = 1, .pSetLayouts = &device.native_set_layout};
            require_vk(vkAllocateDescriptorSets(device.device, &set_info, &device.native_set), "vkAllocateDescriptorSets (native)");
        }
        for (VkPipelineBindPoint point : {VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE})
        {
            if (!(commands->queue_flags & (point == VK_PIPELINE_BIND_POINT_GRAPHICS ? VK_QUEUE_GRAPHICS_BIT : VK_QUEUE_COMPUTE_BIT))) continue;
            vkCmdBindDescriptorSets(commands->command_buffer, point, device.native_pipeline_layout, 0, 1, &device.native_set, 0, nullptr);
        }
    }
    return commands->command_buffer;
}

void end_native_commands(CommandBuffer* commands) noexcept
{
    assert(commands);
    // Native descriptor-set state invalidates the descriptor heaps (VK_EXT_descriptor_heap) and the descriptor buffers' offsets
    if (!commands->state->descriptor_heap)
    {
        if (commands->texture_descriptors || commands->sampler_descriptors) bind_descriptor_buffers(*commands);
        return;
    }
    if (commands->texture_descriptors) set_texture_descriptor_heap(commands, commands->texture_descriptors);
    if (commands->sampler_descriptors) set_sampler_descriptor_heap(commands, commands->sampler_descriptors);
}

void set_compute_occupancy_priority(CommandBuffer* commands, float priority, float throttling) noexcept
{
    assert(commands && commands->state);
    if (!commands->state->cmd_set_compute_occupancy_priority || !(commands->queue_flags & VK_QUEUE_COMPUTE_BIT)) return;
    const float clamped_priority = priority < 0.0f ? 0.0f : (priority > 1.0f ? 1.0f : priority);
    const float clamped_throttling = throttling < 0.0f ? 0.0f : (throttling > 1.0f ? 1.0f : throttling);
    const VkComputeOccupancyPriorityParametersNV parameters{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_OCCUPANCY_PRIORITY_PARAMETERS_NV,
        .occupancyPriority = clamped_priority,
        .occupancyThrottling = clamped_throttling,
    };
    commands->state->cmd_set_compute_occupancy_priority(commands->command_buffer, &parameters);
}

void set_viewport(CommandBuffer* commands, const Viewport& viewport) noexcept
{
    assert(commands);
    const VkViewport vk_viewport{
        .x = viewport.x,
        .y = viewport.y,
        .width = viewport.width,
        .height = viewport.height,
        .minDepth = viewport.min_depth,
        .maxDepth = viewport.max_depth,
    };
    vkCmdSetViewportWithCount(commands->command_buffer, 1, &vk_viewport);
}

void set_scissor(CommandBuffer* commands, const Scissor& scissor) noexcept
{
    assert(commands);
    const VkRect2D vk_scissor{
        .offset = {.x = scissor.x, .y = scissor.y},
        .extent = {.width = scissor.width, .height = scissor.height},
    };
    vkCmdSetScissorWithCount(commands->command_buffer, 1, &vk_scissor);
}

void set_depth_stencil(CommandBuffer* commands, const DepthStencilState& state) noexcept
{
    assert(commands);

    vkCmdSetDepthTestEnable(commands->command_buffer, state.depth_test);
    if (state.depth_test)
    {
        vkCmdSetDepthWriteEnable(commands->command_buffer, state.depth_write);
        vkCmdSetDepthCompareOp(commands->command_buffer, static_cast<VkCompareOp>(state.depth_compare));
    }
    vkCmdSetStencilTestEnable(commands->command_buffer, state.stencil_test);
    if (!state.stencil_test)
        return;

    vkCmdSetStencilOp(commands->command_buffer, VK_STENCIL_FACE_FRONT_BIT,
                     static_cast<VkStencilOp>(state.front.fail), static_cast<VkStencilOp>(state.front.pass),
                     static_cast<VkStencilOp>(state.front.depth_fail), static_cast<VkCompareOp>(state.front.compare));
    vkCmdSetStencilOp(commands->command_buffer, VK_STENCIL_FACE_BACK_BIT,
                     static_cast<VkStencilOp>(state.back.fail), static_cast<VkStencilOp>(state.back.pass),
                     static_cast<VkStencilOp>(state.back.depth_fail), static_cast<VkCompareOp>(state.back.compare));
    vkCmdSetStencilCompareMask(commands->command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, state.stencil_read_mask);
    vkCmdSetStencilWriteMask(commands->command_buffer, VK_STENCIL_FACE_FRONT_AND_BACK, state.stencil_write_mask);
    vkCmdSetStencilReference(commands->command_buffer, VK_STENCIL_FACE_FRONT_BIT, state.front.reference);
    vkCmdSetStencilReference(commands->command_buffer, VK_STENCIL_FACE_BACK_BIT, state.back.reference);
}

void begin_render_pass(CommandBuffer* commands, const RenderingDesc& desc, RenderingFlags flags) noexcept
{
    assert(commands && (desc.colors.size == 0 || desc.colors.data) && desc.colors.size <= max_color_attachments);
    flush_barriers(commands);
    const RenderView* area_view = desc.colors.size ? desc.colors.data[0].render_view
                                                  : (desc.depth.render_view ? desc.depth.render_view : desc.stencil.render_view);
    assert(area_view && "begin_render_pass requires an attachment to determine the render area");

    VkRenderingAttachmentInfo color_attachments[max_color_attachments]{};
    for (size_t index = 0; index < desc.colors.size; ++index)
    {
        const ColorAttachment& attachment = desc.colors.data[index];
        assert(attachment.render_view);
        color_attachments[index] = {
            .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            .imageView = attachment.render_view->view,
            .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .loadOp = static_cast<VkAttachmentLoadOp>(attachment.load),
            .storeOp = static_cast<VkAttachmentStoreOp>(attachment.store),
            .clearValue = {
                .color = {
                    .float32 = {attachment.clear.x, attachment.clear.y, attachment.clear.z, attachment.clear.w},
                },
            },
        };
    }

    const bool depth_resolve = desc.depth.render_view && desc.depth.resolve_view && desc.depth.resolve != DepthResolve::none;
    const VkRenderingAttachmentInfo depth_attachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = desc.depth.render_view ? desc.depth.render_view->view : VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .resolveMode = !depth_resolve ? VK_RESOLVE_MODE_NONE :
                       desc.depth.resolve == DepthResolve::min ? VK_RESOLVE_MODE_MIN_BIT :
                       desc.depth.resolve == DepthResolve::max ? VK_RESOLVE_MODE_MAX_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT,
        .resolveImageView = depth_resolve ? desc.depth.resolve_view->view : VK_NULL_HANDLE,
        .resolveImageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = static_cast<VkAttachmentLoadOp>(desc.depth.load),
        .storeOp = static_cast<VkAttachmentStoreOp>(desc.depth.store),
        .clearValue = {
            .depthStencil = {
                .depth = desc.depth.clear,
            },
        },
    };
    const VkRenderingAttachmentInfo stencil_attachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = desc.stencil.render_view ? desc.stencil.render_view->view : VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .loadOp = static_cast<VkAttachmentLoadOp>(desc.stencil.load),
        .storeOp = static_cast<VkAttachmentStoreOp>(desc.stencil.store),
        .clearValue = {
            .depthStencil = {
                .stencil = desc.stencil.clear,
            },
        },
    };
    const VkRenderingInfo rendering_info{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .flags = static_cast<VkRenderingFlags>(flags),
        .renderArea = {
            .extent = {.width = area_view->width, .height = area_view->height},
        },
        .layerCount = 1,
        .viewMask = desc.view_mask,
        .colorAttachmentCount = static_cast<uint32>(desc.colors.size),
        .pColorAttachments = color_attachments,
        .pDepthAttachment = desc.depth.render_view ? &depth_attachment : nullptr,
        .pStencilAttachment = desc.stencil.render_view ? &stencil_attachment : nullptr,
    };
    vkCmdBeginRendering(commands->command_buffer, &rendering_info);

    set_viewport(commands, {.width = static_cast<float>(area_view->width), .height = static_cast<float>(area_view->height)});
    set_scissor(commands, {.width = area_view->width, .height = area_view->height});
    set_depth_stencil(commands, {});
}

void end_render_pass(CommandBuffer* commands) noexcept
{
    assert(commands);
    flush_barriers(commands);
    vkCmdEndRendering(commands->command_buffer);
}

void draw(CommandBuffer* commands, const void* root, uint32 vertex_count, uint32 instance_count, uint32 first_vertex, uint32 first_instance) noexcept
{
    assert(commands);
    emit_root_pointer(commands, root);
    vkCmdDraw(commands->command_buffer, vertex_count, instance_count, first_vertex, first_instance);
}

void draw_indexed(CommandBuffer* commands, const void* root, GpuRange indices, IndexType type, uint32 index_count, uint32 instance_count, uint32 first_index,
                  int32 vertex_offset, uint32 first_instance) noexcept
{
    assert(commands && commands->state);
    emit_root_pointer(commands, root);
    bind_indices(commands, indices, type);
    vkCmdDrawIndexed(commands->command_buffer, index_count, instance_count, first_index, vertex_offset, first_instance);
}

void draw_indirect(CommandBuffer* commands, const void* root, GpuRange arguments, uint32 draw_count, uint32 stride) noexcept
{
    assert(commands && commands->state);
    emit_root_pointer(commands, root);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(arguments, &offset));
        vkCmdDrawIndirect(commands->command_buffer, buffer, offset, draw_count, stride == 0 ? sizeof(VkDrawIndirectCommand) : stride);
        return;
    }
    const VkDrawIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(arguments.gpu)),
            .size = arguments.size,
            .stride = stride == 0 ? sizeof(VkDrawIndirectCommand) : stride,
        },
        .addressFlags = commands->state->address_flags,
        .drawCount = draw_count,
    };
    commands->state->fn.cmd_draw_indirect(commands->command_buffer, &info);
}

void draw_indexed_indirect(CommandBuffer* commands, const void* root, GpuRange indices, IndexType type, GpuRange arguments, uint32 draw_count,
                           uint32 stride) noexcept
{
    assert(commands && commands->state);
    emit_root_pointer(commands, root);
    bind_indices(commands, indices, type);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(arguments, &offset));
        vkCmdDrawIndexedIndirect(commands->command_buffer, buffer, offset, draw_count, stride == 0 ? sizeof(VkDrawIndexedIndirectCommand) : stride);
        return;
    }
    const VkDrawIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(arguments.gpu)),
            .size = arguments.size,
            .stride = stride == 0 ? sizeof(VkDrawIndexedIndirectCommand) : stride,
        },
        .addressFlags = commands->state->address_flags,
        .drawCount = draw_count,
    };
    commands->state->fn.cmd_draw_indexed_indirect(commands->command_buffer, &info);
}

void dispatch(CommandBuffer* commands, const void* root, uint32x3 group_count) noexcept
{
    assert(commands);
    emit_root_pointer(commands, root);
    vkCmdDispatch(commands->command_buffer, group_count.x, group_count.y, group_count.z);
}

void dispatch_indirect(CommandBuffer* commands, const void* root, GpuRange arguments) noexcept
{
    assert(commands && commands->state);
    emit_root_pointer(commands, root);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(arguments, &offset));
        vkCmdDispatchIndirect(commands->command_buffer, buffer, offset);
        return;
    }
    const VkDispatchIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(arguments.gpu)),
            .size = arguments.size,
        },
        .addressFlags = commands->state->address_flags,
    };
    commands->state->fn.cmd_dispatch_indirect(commands->command_buffer, &info);
}

void draw_meshlets(CommandBuffer* commands, const void* root, uint32x3 group_count) noexcept
{
    assert(commands && commands->state);
    emit_root_pointer(commands, root);
    commands->state->fn.cmd_draw_mesh_tasks(commands->command_buffer, group_count.x, group_count.y, group_count.z);
}

void draw_meshlets_indirect(CommandBuffer* commands, const void* root, GpuRange arguments, uint32 draw_count, uint32 stride) noexcept
{
    assert(commands && commands->state);
    assert(commands->state->caps.indirect_mesh_draw);
    emit_root_pointer(commands, root);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(arguments, &offset));
        commands->state->fn.cmd_draw_mesh_tasks_indirect_buffer(
            commands->command_buffer, buffer, offset, draw_count, stride == 0 ? sizeof(VkDrawMeshTasksIndirectCommandEXT) : stride);
        return;
    }
    const VkDrawIndirect2InfoKHR info{
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(arguments.gpu)),
            .size = arguments.size,
            .stride = stride == 0 ? sizeof(VkDrawMeshTasksIndirectCommandEXT) : stride,
        },
        .addressFlags = commands->state->address_flags,
        .drawCount = draw_count,
    };
    commands->state->fn.cmd_draw_mesh_tasks_indirect(commands->command_buffer, &info);
}

void copy_memory(CommandBuffer* commands, GpuRange source, GpuRange destination) noexcept
{
    assert(commands && commands->state);
    flush_barriers(commands);
    if (commands->state->buffer_map)
    {
        uint64 source_offset;
        uint64 destination_offset;
        const VkBuffer source_buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(source, &source_offset));
        const VkBuffer destination_buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(destination, &destination_offset));
        const VkBufferCopy2 region{
            .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
            .srcOffset = source_offset,
            .dstOffset = destination_offset,
            .size = source.size,
        };
        const VkCopyBufferInfo2 info{
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
            .srcBuffer = source_buffer,
            .dstBuffer = destination_buffer,
            .regionCount = 1,
            .pRegions = &region,
        };
        vkCmdCopyBuffer2(commands->command_buffer, &info);
        return;
    }
    const VkDeviceMemoryCopyKHR region{
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
        .srcRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(source.gpu)),
            .size = source.size,
        },
        .srcFlags = commands->state->address_flags,
        .dstRange = {
            .address = static_cast<VkDeviceAddress>(reinterpret_cast<uintptr>(destination.gpu)),
            .size = destination.size,
        },
        .dstFlags = commands->state->address_flags,
    };
    const VkCopyDeviceMemoryInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
        .regionCount = 1,
        .pRegions = &region,
    };
    commands->state->fn.cmd_copy_memory(commands->command_buffer, &info);
}

void copy_memory_to_texture(CommandBuffer* commands, GpuRange source, Texture* destination, const TextureCopyDesc& copy) noexcept
{
    assert(commands && commands->state && destination && destination->sample_count == 1);
    flush_barriers(commands);
    const VkDeviceMemoryImageCopyKHR region = make_texture_copy_region(*destination, copy, source);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(source, &offset));
        const VkBufferImageCopy2 buffer_region = buffer_texture_copy_region(region, offset);
        const VkCopyBufferToImageInfo2 info{
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = buffer,
            .dstImage = destination->image,
            .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .regionCount = 1,
            .pRegions = &buffer_region,
        };
        vkCmdCopyBufferToImage2(commands->command_buffer, &info);
        return;
    }
    const VkCopyDeviceMemoryImageInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        .image = destination->image,
        .regionCount = 1,
        .pRegions = &region,
    };
    commands->state->fn.cmd_copy_memory_to_image(commands->command_buffer, &info);
}

void copy_texture_to_memory(CommandBuffer* commands, Texture* source, GpuRange destination, const TextureCopyDesc& copy) noexcept
{
    assert(commands && commands->state && source && source->sample_count == 1);
    flush_barriers(commands);
    const VkDeviceMemoryImageCopyKHR region = make_texture_copy_region(*source, copy, destination);
    if (commands->state->buffer_map)
    {
        uint64 offset;
        const VkBuffer buffer = reinterpret_cast<VkBuffer>(commands->state->buffer_map->resolve(destination, &offset));
        const VkBufferImageCopy2 buffer_region = buffer_texture_copy_region(region, offset);
        const VkCopyImageToBufferInfo2 info{
            .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            .srcImage = source->image,
            .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
            .dstBuffer = buffer,
            .regionCount = 1,
            .pRegions = &buffer_region,
        };
        vkCmdCopyImageToBuffer2(commands->command_buffer, &info);
        return;
    }
    const VkCopyDeviceMemoryImageInfoKHR info{
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        .image = source->image,
        .regionCount = 1,
        .pRegions = &region,
    };
    commands->state->fn.cmd_copy_image_to_memory(commands->command_buffer, &info);
}

void copy_texture(CommandBuffer* commands, Texture* source, Texture* destination) noexcept
{
    assert(commands && commands->state && source && destination && source->sample_count == 1 && destination->sample_count == 1);
    assert(source->width == destination->width && source->height == destination->height && source->layer_count == destination->layer_count);
    flush_barriers(commands);
    const VkImageCopy2 region{
        .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
        .srcSubresource = {.aspectMask = image_aspects(source->format), .layerCount = source->layer_count},
        .dstSubresource = {.aspectMask = image_aspects(destination->format), .layerCount = destination->layer_count},
        .extent = {source->width, source->height, 1},
    };
    const VkCopyImageInfo2 info{
        .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
        .srcImage = source->image,
        .srcImageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .dstImage = destination->image,
        .dstImageLayout = VK_IMAGE_LAYOUT_GENERAL,
        .regionCount = 1,
        .pRegions = &region,
    };
    vkCmdCopyImage2(commands->command_buffer, &info);
}

void barrier(CommandBuffer* commands, Stage before, Access before_access, Stage after, Access after_access) noexcept
{
    assert(commands);
    // Separate barriers in one Vulkan call do not chain; merge scopes to preserve consecutive dependencies.
    VkMemoryBarrier2& pending = commands->pending_barrier;
    pending.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    pending.srcStageMask |= to_vk(before);
    pending.srcAccessMask |= to_vk(before_access, commands->state->descriptor_heap);
    pending.dstStageMask |= to_vk(after);
    pending.dstAccessMask |= to_vk(after_access, commands->state->descriptor_heap);
}

// Ray tracing (DeviceCaps::ray_query): VK_KHR_acceleration_structure, built on the device, read by VK_KHR_ray_query
struct AccelerationStructure
{
    Device* state = nullptr;
    detail::BackingBuffer storage{};
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
};

namespace
{

struct AccelerationStructureBuildInfo
{
    VkAccelerationStructureGeometryKHR geometry{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR build{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    uint32 primitive_count = 0;

    explicit AccelerationStructureBuildInfo(const AccelerationStructureDesc& desc) noexcept
    {
        if (desc.type == AccelerationStructureType::bottom_level && desc.triangles.triangle_count > 0)
        {
            geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geometry.geometry.triangles = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                .vertexData = {.deviceAddress = reinterpret_cast<VkDeviceAddress>(desc.triangles.vertices.gpu)},
                .vertexStride = desc.triangles.vertex_stride,
                .maxVertex = desc.triangles.vertex_count > 0 ? desc.triangles.vertex_count - 1 : 0,
                .indexType = VK_INDEX_TYPE_UINT32,
                .indexData = {.deviceAddress = reinterpret_cast<VkDeviceAddress>(desc.triangles.indices.gpu)},
            };
            geometry.flags = desc.triangles.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
            primitive_count = desc.triangles.triangle_count;
        }
        else if (desc.type == AccelerationStructureType::bottom_level)
        {
            geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
            geometry.geometry.aabbs = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
                .data = {.deviceAddress = reinterpret_cast<VkDeviceAddress>(desc.aabbs.aabbs.gpu)},
                .stride = desc.aabbs.stride,
            };
            geometry.flags = desc.aabbs.opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
            primitive_count = desc.aabbs.count;
        }
        else
        {
            geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
            geometry.geometry.instances = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                .arrayOfPointers = VK_FALSE,
                .data = {.deviceAddress = reinterpret_cast<VkDeviceAddress>(desc.instances.gpu)},
            };
            primitive_count = desc.instance_count;
        }
        build.type = desc.type == AccelerationStructureType::bottom_level ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
                                                                          : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        build.flags = desc.fast_build ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.geometryCount = 1;
        build.pGeometries = &geometry;
    }
};

static_assert(sizeof(AccelerationStructureInstance) == sizeof(VkAccelerationStructureInstanceKHR));

} // namespace

AccelerationStructureSizes get_acceleration_structure_sizes(Device* device, const AccelerationStructureDesc& desc) noexcept
{
    assert(device->caps.ray_query);
    AccelerationStructureBuildInfo info(desc);
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    device->fn.get_acceleration_structure_build_sizes(device->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info.build,
                                                      &info.primitive_count, &sizes);
    return {.storage = sizes.accelerationStructureSize, .scratch = sizes.buildScratchSize, .scratch_alignment = device->scratch_alignment};
}

AccelerationStructure* create_acceleration_structure(Device* device, AccelerationStructureType type, uint64 size) noexcept
{
    assert(device->caps.ray_query);
    AccelerationStructure* structure = new AccelerationStructure{.state = device};
    if (!device->create_backing_buffer(structure->storage, size,
                                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
    {
        delete structure;
        return nullptr;
    }
    const VkAccelerationStructureCreateInfoKHR create_info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = structure->storage.buffer,
        .size = size,
        .type = type == AccelerationStructureType::bottom_level ? VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR
                                                                : VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    if (error_from_vk(device->fn.create_acceleration_structure(device->device, &create_info, nullptr, &structure->handle),
                      "vkCreateAccelerationStructureKHR", size) != Error::none)
    {
        vkDestroyBuffer(device->device, structure->storage.buffer, nullptr);
        vkFreeMemory(device->device, structure->storage.memory, nullptr);
        delete structure;
        return nullptr;
    }
    const VkAccelerationStructureDeviceAddressInfoKHR address_info{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        .accelerationStructure = structure->handle,
    };
    structure->address = device->fn.get_acceleration_structure_address(device->device, &address_info);
    return structure;
}

void destroy_acceleration_structure(AccelerationStructure* structure) noexcept
{
    if (!structure) return;
    Device* device = structure->state;
    device->fn.destroy_acceleration_structure(device->device, structure->handle, nullptr);
    vkDestroyBuffer(device->device, structure->storage.buffer, nullptr);
    vkFreeMemory(device->device, structure->storage.memory, nullptr);
    delete structure;
}

uint64 get_acceleration_structure_address(const AccelerationStructure* structure) noexcept
{
    return structure->address;
}

void build_acceleration_structure(CommandBuffer* commands, AccelerationStructure* destination, const AccelerationStructureDesc& desc,
                                  GpuRange scratch) noexcept
{
    assert(commands->state->caps.ray_query);
    assert(commands->state->scratch_alignment == 0 || reinterpret_cast<uintptr>(scratch.gpu) % commands->state->scratch_alignment == 0);
    // The barriers recorded before the build (its inputs' copy, a bottom level a top level reads) apply before it
    flush_barriers(commands);
    AccelerationStructureBuildInfo info(desc);
    info.build.dstAccelerationStructure = destination->handle;
    info.build.scratchData.deviceAddress = reinterpret_cast<VkDeviceAddress>(scratch.gpu);
    const VkAccelerationStructureBuildRangeInfoKHR range{.primitiveCount = info.primitive_count};
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    commands->state->fn.cmd_build_acceleration_structures(commands->command_buffer, 1, &info.build, &ranges);
}

} // namespace gpu

