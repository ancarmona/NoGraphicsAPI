# Native commands (Vulkan)

A native Vulkan library, such as NVIDIA NGX (DLSS), records its own commands into the application's command buffer, with its
own pipelines and descriptor sets. The Vulkan backend has three small additions for it. Metal has none of them: the calls
return empty or do nothing.

| Addition | Use |
| --- | --- |
| `DeviceDesc::extra_instance_extensions`, `extra_device_extensions` | The extensions the library asks for before the instance and the device exist (NGX: `NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements` and `..._GetFeatureDeviceExtensionRequirements`), up to 8 of each. They are enabled with the backend's own, once each, and they reach `vulkan_create_hooks` in the create infos (OpenXR). One the driver lacks fails `create_device` with `Error::unsupported`. |
| `create_native_texture_view` | The texture's `VkImage` and a 2D `VkImageView` of one mip and one array layer, with its `VkFormat` and size. The library takes one view per eye of a 2-layer texture. `destroy_native_texture_view` destroys the view; the view must not outlive the texture. |
| `begin_native_commands` / `end_native_commands` | `begin_native_commands` records the pending barriers and returns the `VkCommandBuffer`. Order the native work with `barrier()` before it and after `end_native_commands`. Every image stays in `VK_IMAGE_LAYOUT_GENERAL`. Native descriptor-set state invalidates the descriptor heaps (`VK_EXT_descriptor_heap`: the two models are mutually exclusive) and the descriptor buffers' offsets, so `end_native_commands` binds the texture and sampler heaps again. The next draw or dispatch needs its `bind_pso`. Outside a render pass. |

`DeviceDesc::test_descriptor_buffer` (tests only) makes a device on the descriptor-buffer fallback although it has the heap
extension, to compare a native library under both descriptor models on one GPU (Surfbird's DLSS isolation test, T553).

`tests/native_commands_test.cpp` plays the library: it checks that the extra extensions reach the create infos once each and
that a missing one fails. It makes a native view of one layer of a 2-layer array. In one command buffer, native commands clear a
texture and bind a native descriptor set; after `end_native_commands`, a dispatch reads the cleared texture and writes another
through the heap, and the copies read back what it wrote.
