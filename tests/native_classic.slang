// tests/native_commands_test.cpp's native library: a classic descriptor set's storage image (set 0, binding 0), compiled to SPIR-V
// without the library's root ABI, as a native library's own pipeline would be
[[vk::binding(0, 0)]] RWTexture2D<float4> target;

[shader("compute")]
[numthreads(8, 4, 1)]
void computeMain(uint3 thread : SV_DispatchThreadID)
{
    target[thread.xy] = float4(0.2f, 0.4f, 0.6f, 1.0f); // 51, 102, 153, 255 in UNORM8, no half-way rounding
}
