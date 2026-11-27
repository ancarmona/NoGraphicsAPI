#include <NoGraphicsAPI/NoGraphicsAPI.hpp>
#include "queue_family_shared.h"
#include "shader_code.h"

#include <vulkan/vulkan.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// A native library's call between this library's commands (docs/native-commands.md), without the library:
// - DeviceDesc::extra_instance_extensions and extra_device_extensions reach the create infos once each (a name the library enables
//   already, or one given twice, is not repeated); an extension the driver lacks fails create_device with Error::unsupported.
// - create_native_texture_view: a 2D view of one layer of a 2-layer array, at the texture's size and format.
// - begin_native_commands / end_native_commands: native commands clear the source image, bind a native descriptor set (which
//   invalidates the descriptor heaps) and dispatch a classic-set pipeline that writes a layer's native view; after
//   end_native_commands, a dispatch reads the cleared source and writes the destination through the heap, and the copies read back
//   what both wrote.
namespace
{
constexpr int skipped = 77;
constexpr uint64 slot_bytes = 2048;
constexpr uint64 data_bytes = queue_test_width * queue_test_height * 4;

struct ExtensionLog
{
    uint32 instance_counts[2]{}; // VK_KHR_surface, VK_KHR_get_physical_device_properties2
    uint32 device_counts[2]{};   // VK_KHR_push_descriptor, VK_EXT_mesh_shader
};

uint32 count_name(uint32 count, const char* const* names, const char* name) noexcept
{
    uint32 found = 0;
    for (uint32 index = 0; index < count; ++index) found += strcmp(names[index], name) == 0 ? 1u : 0u;
    return found;
}

int32 create_instance(void* user, const void* create_info, void* instance) noexcept
{
    const VkInstanceCreateInfo& info = *static_cast<const VkInstanceCreateInfo*>(create_info);
    ExtensionLog& log = *static_cast<ExtensionLog*>(user);
    log.instance_counts[0] = count_name(info.enabledExtensionCount, info.ppEnabledExtensionNames, VK_KHR_SURFACE_EXTENSION_NAME);
    log.instance_counts[1] = count_name(info.enabledExtensionCount, info.ppEnabledExtensionNames, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    return vkCreateInstance(&info, nullptr, static_cast<VkInstance*>(instance));
}

int32 create_device(void* user, void* physical_device, const void* create_info, void* device) noexcept
{
    const VkDeviceCreateInfo& info = *static_cast<const VkDeviceCreateInfo*>(create_info);
    ExtensionLog& log = *static_cast<ExtensionLog*>(user);
    log.device_counts[0] = count_name(info.enabledExtensionCount, info.ppEnabledExtensionNames, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    log.device_counts[1] = count_name(info.enabledExtensionCount, info.ppEnabledExtensionNames, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    return vkCreateDevice(static_cast<VkPhysicalDevice>(physical_device), &info, nullptr, static_cast<VkDevice*>(device));
}

int fail(const char* message) noexcept
{
    fprintf(stderr, "native commands: %s\n", message);
    return 1;
}
}

int main()
{
    // An extension no driver has: create_device refuses it
    const char* const missing[] = {"VK_NGA_no_such_extension"};
    const gpu::DeviceInit refused = gpu::create_device({.timestamp_query_count = 0, .extra_device_extensions = missing});
    if (refused.device || refused.error != gpu::Error::unsupported)
        return fail("a missing extra device extension must fail with Error::unsupported");

    ExtensionLog log;
    const gpu::VulkanCreateHooks hooks{.user = &log, .create_instance = create_instance, .create_device = create_device};
    const char* const instance_extensions[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
                                               VK_KHR_SURFACE_EXTENSION_NAME};
    const char* const device_extensions[] = {VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, VK_EXT_MESH_SHADER_EXTENSION_NAME};
    const gpu::DeviceInit init = gpu::create_device({.timestamp_query_count = 0, .vulkan_create_hooks = &hooks,
                                                     .extra_instance_extensions = instance_extensions, .extra_device_extensions = device_extensions});
    if (init.error == gpu::Error::unsupported)
        return skipped;
    if (!init.device)
        return fail("create_device with extra extensions failed");
    gpu::Device* device = init.device;
    if (log.instance_counts[0] != 1 || log.instance_counts[1] != 1 || log.device_counts[0] != 1 || log.device_counts[1] != 1)
        return fail("each extra extension must be enabled once");
    const VkDevice vk_device = static_cast<VkDevice>(gpu::get_vulkan_handles(device).device);

    gpu::Span<byte> code = read_shader(NOGRAPHICSAPI_QUEUE_FAMILY_SPV);
    if (!code.data)
        return fail("the queue family shader");
    gpu::PSO* pso = gpu::create_compute_pso(device, {.code = {code.data, code.size}, .entry_point = "computeMain",
                                                     .threadgroup_size = {.x = 8, .y = 8, .z = 1}});
    free(code.data);
    const gpu::TextureDesc source_desc{
        .extent = {.x = queue_test_width, .y = queue_test_height, .z = 1},
        .usage = gpu::TextureUsage::sampled | gpu::TextureUsage::transfer_destination,
    };
    const gpu::TextureDesc destination_desc{
        .extent = {.x = queue_test_width, .y = queue_test_height, .z = 1},
        .usage = gpu::TextureUsage::storage | gpu::TextureUsage::transfer_source,
    };
    const gpu::TextureDesc layers_desc{
        .type = gpu::TextureType::two_d_array,
        .extent = {.x = 8, .y = 4, .z = 1},
        .layer_count = 2,
        .usage = gpu::TextureUsage::storage | gpu::TextureUsage::transfer_source,
    };
    const gpu::SizeAlign placements[] = {gpu::get_texture_size_align(device, source_desc), gpu::get_texture_size_align(device, destination_desc),
                                         gpu::get_texture_size_align(device, layers_desc)};
    uint64 offsets[3]{};
    uint64 heap_bytes = 0;
    for (uint32 index = 0; index < 3; ++index)
    {
        offsets[index] = (heap_bytes + placements[index].align - 1) / placements[index].align * placements[index].align;
        heap_bytes = offsets[index] + placements[index].size;
    }
    const gpu::TextureHeap texture_heap = gpu::create_texture_heap(device, heap_bytes);
    gpu::Texture* source = gpu::create_texture(device, source_desc, texture_heap, offsets[0]);
    gpu::Texture* destination = gpu::create_texture(device, destination_desc, texture_heap, offsets[1]);
    gpu::Texture* layers = gpu::create_texture(device, layers_desc, texture_heap, offsets[2]);
    gpu::TextureDescriptorHeap* descriptors = gpu::create_texture_descriptor_heap(device, 2);
    const gpu::GpuHeap upload = gpu::create_gpu_heap(device, slot_bytes + sizeof(QueueFamilyRoot));
    const gpu::GpuHeap data = gpu::create_gpu_heap(device, 2 * slot_bytes, gpu::MemoryType::gpu_only);
    const gpu::GpuHeap readback = gpu::create_gpu_heap(device, 3 * slot_bytes, gpu::MemoryType::readback);
    gpu::TimelineSemaphore* timeline = gpu::create_timeline_semaphore(device);
    gpu::CommandPool* pool = gpu::create_command_pool(device);
    if (!pso || !source || !destination || !layers || !descriptors || !timeline || !pool)
        return fail("the PSO, textures, heaps, timeline or pool");
    gpu::write_texture_descriptor(descriptors, 0, source, gpu::TextureDescriptorType::sampled);
    gpu::write_texture_descriptor(descriptors, 1, destination, gpu::TextureDescriptorType::storage);

    const gpu::NativeTextureView layer_view = gpu::create_native_texture_view(layers, {.base_layer = 1});
    const gpu::NativeTextureView source_view = gpu::create_native_texture_view(source);
    if (!layer_view.view || !layer_view.image || layer_view.format != VK_FORMAT_R8G8B8A8_UNORM || layer_view.width != 8 || layer_view.height != 4 ||
        !source_view.view || !source_view.image || source_view.width != queue_test_width || source_view.height != queue_test_height)
        return fail("create_native_texture_view: the views, their images, format or size");

    // The native library's descriptor set: one storage image, the layer view
    const VkDescriptorSetLayoutBinding binding{.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
                                               .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    const VkDescriptorSetLayoutCreateInfo set_layout_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 1,
                                                          .pBindings = &binding};
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    const VkDescriptorPoolSize pool_size{.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1};
    const VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1,
                                               .pPoolSizes = &pool_size};
    if (vkCreateDescriptorSetLayout(vk_device, &set_layout_info, nullptr, &set_layout) != VK_SUCCESS)
        return fail("vkCreateDescriptorSetLayout");
    const VkPipelineLayoutCreateInfo layout_info{.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                                 .pSetLayouts = &set_layout};
    if (vkCreatePipelineLayout(vk_device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS ||
        vkCreateDescriptorPool(vk_device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS)
        return fail("vkCreatePipelineLayout or vkCreateDescriptorPool");
    const VkDescriptorSetAllocateInfo set_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = descriptor_pool,
                                               .descriptorSetCount = 1, .pSetLayouts = &set_layout};
    if (vkAllocateDescriptorSets(vk_device, &set_info, &set) != VK_SUCCESS)
        return fail("vkAllocateDescriptorSets");
    const VkDescriptorImageInfo image_info{.imageView = static_cast<VkImageView>(layer_view.view), .imageLayout = VK_IMAGE_LAYOUT_GENERAL};
    const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &image_info};
    vkUpdateDescriptorSets(vk_device, 1, &write, 0, nullptr);
    // The native library's own pipeline: a classic-set compute shader writing the layer view
    gpu::Span<byte> classic_code = read_shader(NOGRAPHICSAPI_NATIVE_CLASSIC_SPV);
    if (!classic_code.data)
        return fail("the native classic shader");
    const VkShaderModuleCreateInfo module_info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = classic_code.size,
                                               .pCode = reinterpret_cast<const uint32*>(classic_code.data)};
    VkShaderModule module = VK_NULL_HANDLE;
    VkPipeline classic_pipeline = VK_NULL_HANDLE;
    const bool module_made = vkCreateShaderModule(vk_device, &module_info, nullptr, &module) == VK_SUCCESS;
    free(classic_code.data);
    const VkComputePipelineCreateInfo pipeline_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main"},
        .layout = pipeline_layout,
    };
    if (!module_made || vkCreateComputePipelines(vk_device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &classic_pipeline) != VK_SUCCESS)
        return fail("the native classic pipeline");

    for (uint32 index = 0; index < data_bytes / 4; ++index) reinterpret_cast<uint32*>(upload.range.cpu)[index] = index;
    *reinterpret_cast<QueueFamilyRoot*>(upload.range.cpu + slot_bytes) = {
        .source = reinterpret_cast<uint32*>(data.range.gpu),
        .destination = reinterpret_cast<uint32*>(data.range.gpu + slot_bytes),
        .source_texture = 0,
        .destination_texture = 1,
    };
    gpu::CommandBuffer* commands = gpu::begin_commands(pool);
    gpu::initialize_texture(commands, source);
    gpu::initialize_texture(commands, destination);
    gpu::initialize_texture(commands, layers);
    gpu::set_texture_descriptor_heap(commands, descriptors);
    gpu::copy_memory(commands, {.gpu = upload.range.gpu, .size = data_bytes}, {.gpu = data.range.gpu, .size = data_bytes});
    gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::transfer, gpu::Access::transfer_write);
    // The native library's commands: a clear of the source (in GENERAL, as every image of the library) and its descriptor set
    const VkCommandBuffer native = static_cast<VkCommandBuffer>(gpu::begin_native_commands(commands));
    if (!native)
        return fail("begin_native_commands gave no command buffer");
    const VkClearColorValue clear{.float32 = {0.2f, 0.4f, 0.6f, 1.0f}};
    const VkImageSubresourceRange range{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1};
    vkCmdClearColorImage(native, static_cast<VkImage>(source_view.image), VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &range);
    vkCmdBindDescriptorSets(native, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
    vkCmdBindPipeline(native, VK_PIPELINE_BIND_POINT_COMPUTE, classic_pipeline);
    vkCmdDispatch(native, 1, 1, 1);
    gpu::end_native_commands(commands);
    gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::compute, gpu::Access::shader_read);
    gpu::bind_pso(commands, pso);
    gpu::dispatch(commands, upload.range.gpu + slot_bytes, {.x = (queue_test_width + 7) / 8, .y = (queue_test_height + 7) / 8, .z = 1});
    gpu::barrier(commands, gpu::Stage::compute, gpu::Access::shader_write, gpu::Stage::transfer, gpu::Access::transfer_read);
    gpu::copy_memory(commands, {.gpu = data.range.gpu + slot_bytes, .size = data_bytes}, {.gpu = readback.range.gpu, .size = data_bytes});
    gpu::copy_texture_to_memory(commands, destination, {.gpu = readback.range.gpu + slot_bytes, .size = data_bytes});
    gpu::copy_texture_to_memory(commands, layers, {.gpu = readback.range.gpu + 2 * slot_bytes, .size = 8 * 4 * 4}, {.base_slice = 1, .slice_count = 1});
    gpu::barrier(commands, gpu::Stage::transfer, gpu::Access::transfer_write, gpu::Stage::host, gpu::Access::host_read);
    gpu::end_commands(commands);
    gpu::submit(device, {.commands = {commands}, .completion = {.semaphore = timeline, .value = 1}});
    gpu::wait_timeline({.semaphore = timeline, .value = 1});

    // The buffer through the root, the texture through the rebound heap: the cleared source (51, 102, 153, 255) swizzled to bgra
    int result = 0;
    for (uint32 index = 0; index < data_bytes / 4; ++index)
    {
        const uint32 value = reinterpret_cast<const uint32*>(readback.range.cpu)[index];
        const uint8* pixel = readback.range.cpu + slot_bytes + index * 4;
        if (value != index * 3 + 7 || pixel[0] != 153 || pixel[1] != 102 || pixel[2] != 51 || pixel[3] != 255)
        {
            fprintf(stderr, "native commands: element %u = %u and (%u, %u, %u, %u), expected %u and (153, 102, 51, 255)\n", index, value,
                    pixel[0], pixel[1], pixel[2], pixel[3], index * 3 + 7);
            result = 1;
            break;
        }
    }
    // The native pipeline's writes through its classic set, in the layer view's layer: (0.2, 0.4, 0.6, 1) as UNORM8
    for (uint32 index = 0; index < 8 * 4 && result == 0; ++index)
    {
        const uint8* pixel = readback.range.cpu + 2 * slot_bytes + index * 4;
        if (pixel[0] != 51 || pixel[1] != 102 || pixel[2] != 153 || pixel[3] != 255)
        {
            fprintf(stderr, "native commands: the classic pipeline's texel %u = (%u, %u, %u, %u), expected (51, 102, 153, 255)\n", index, pixel[0],
                    pixel[1], pixel[2], pixel[3]);
            result = 1;
        }
    }

    gpu::wait_idle(device);
    vkDestroyPipeline(vk_device, classic_pipeline, nullptr);
    vkDestroyShaderModule(vk_device, module, nullptr);
    vkDestroyDescriptorPool(vk_device, descriptor_pool, nullptr);
    vkDestroyPipelineLayout(vk_device, pipeline_layout, nullptr);
    vkDestroyDescriptorSetLayout(vk_device, set_layout, nullptr);
    gpu::destroy_native_texture_view(device, source_view);
    gpu::destroy_native_texture_view(device, layer_view);
    gpu::destroy_command_pool(pool);
    gpu::destroy_timeline_semaphore(timeline);
    gpu::destroy_gpu_heap(readback);
    gpu::destroy_gpu_heap(data);
    gpu::destroy_gpu_heap(upload);
    gpu::destroy_texture_descriptor_heap(descriptors);
    gpu::destroy_texture(layers);
    gpu::destroy_texture(destination);
    gpu::destroy_texture(source);
    gpu::destroy_texture_heap(texture_heap);
    gpu::destroy_pso(pso);
    gpu::destroy_device(device);
    if (result == 0)
        printf("native commands: extra extensions, a layer's native view, heaps bound again after native commands: OK\n");
    return result;
}
