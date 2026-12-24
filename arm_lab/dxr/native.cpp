// G1 Lab: hardware DXR 1.1, inline ray queries and a synchronous CPU frame interface.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
using Microsoft::WRL::ComPtr;
using Buffer = ComPtr<ID3D12Resource>;
using Address = D3D12_GPU_VIRTUAL_ADDRESS;
using Inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS;
using Instance = D3D12_RAYTRACING_INSTANCE_DESC;
constexpr UINT stride = sizeof(float) * 6;
constexpr auto asState = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
constexpr auto uaState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

void check(HRESULT hr, const char* operation) {
    if (FAILED(hr)) {
        char msg[192];
        std::snprintf(msg, sizeof(msg), "DXR: %s failed (0x%08X)", operation, unsigned(hr));
        throw std::runtime_error(msg);
    }
}

struct Renderer {
    ComPtr<ID3D12Device5> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList4> list;
    ComPtr<ID3D12Fence> fence;
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> trace, denoise1, denoise2, post;
    HANDLE event = nullptr;
    UINT64 serial = 0;
    UINT width, height;
    static constexpr UINT imageCount = 7;
    Buffer verts, meta, materials, blas, tlas, scratch, upload, images[imageCount], readback;
    std::vector<Instance> instances;
    Inputs top{};
    D3D12_RAYTRACING_GEOMETRY_DESC lastMesh{};
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC lastBuild{};
    Buffer editedVertices;
    bool meshDirty = false;
    unsigned char* mapped = nullptr;
    bool built = false;

    ~Renderer() {
        if (mapped) upload->Unmap(0, nullptr);
        if (event) CloseHandle(event);
    }

    void setup() {
        ComPtr<IDXGIFactory6> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "DXGI factory");
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            HRESULT hr = factory->EnumAdapterByGpuPreference(
                i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
            if (hr == DXGI_ERROR_NOT_FOUND)
                throw std::runtime_error("G1 Lab requires hardware DXR 1.1 and Shader Model 6.5");
            check(hr, "DXGI adapter");
            DXGI_ADAPTER_DESC1 desc{};
            check(adapter->GetDesc1(&desc), "adapter description");
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            ComPtr<ID3D12Device5> candidate;
            if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&candidate)))) continue;
            D3D12_FEATURE_DATA_D3D12_OPTIONS5 caps{};
            D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL_6_5};
            if (SUCCEEDED(candidate->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, &caps, sizeof(caps))) &&
                caps.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1 &&
                SUCCEEDED(candidate->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof(sm))) &&
                sm.HighestShaderModel >= D3D_SHADER_MODEL_6_5) {
                device = candidate;
                break;
            }
        }
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "command queue");
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)), "command allocator");
        check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)), "command list");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) check(HRESULT_FROM_WIN32(GetLastError()), "fence event");
    }

    void submit() {
        check(list->Close(), "close command list");
        ID3D12CommandList* cmd = list.Get();
        queue->ExecuteCommandLists(1, &cmd);
        check(queue->Signal(fence.Get(), ++serial), "queue signal");
        if (fence->GetCompletedValue() < serial) {
            check(fence->SetEventOnCompletion(serial, event), "fence event");
            if (WaitForSingleObject(event, 5000) != WAIT_OBJECT_0)
                throw std::runtime_error("DXR: fence wait failed");
        }
        if (fence->GetCompletedValue() == UINT64_MAX)
            check(device->GetDeviceRemovedReason(), "GPU submission");
    }

    Buffer buffer(UINT64 size, D3D12_RESOURCE_STATES state, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = size;
        d.Height = d.SampleDesc.Count = 1;
        d.DepthOrArraySize = d.MipLevels = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (state == asState || state == uaState) d.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        Buffer result;
        check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr,
                                               IID_PPV_ARGS(&result)), "allocate buffer");
        return result;
    }

    static unsigned char* map(const Buffer& buf, SIZE_T bytesRead = 0) {
        D3D12_RANGE range{0, bytesRead};
        void* ptr = nullptr;
        check(buf->Map(0, &range, &ptr), "map buffer");
        return static_cast<unsigned char*>(ptr);
    }

    void transition(const Buffer& buf, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        barrier.Transition = {buf.Get(), 0, from, to};
        list->ResourceBarrier(1, &barrier);
    }

    void uav(ID3D12Resource* resource = nullptr) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        barrier.UAV.pResource = resource;
        list->ResourceBarrier(1, &barrier);
    }

    void pipelines(D3D12_SHADER_BYTECODE a, D3D12_SHADER_BYTECODE b,
                   D3D12_SHADER_BYTECODE first, D3D12_SHADER_BYTECODE second) {
        // Root descriptors: config b0, scene t0..3, frame buffers u0..4, filter buffers u5..6.
        D3D12_ROOT_PARAMETER params[5 + imageCount]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        for (UINT i = 1; i < 5 + imageCount; ++i) {
            params[i].ParameterType = i <= 4 ? D3D12_ROOT_PARAMETER_TYPE_SRV : D3D12_ROOT_PARAMETER_TYPE_UAV;
            params[i].Descriptor.ShaderRegister = i <= 4 ? i - 1 : i - 5;
        }
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 5 + imageCount;
        desc.pParameters = params;
        ComPtr<ID3DBlob> bytes;
        check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &bytes, nullptr), "root signature");
        check(device->CreateRootSignature(0, bytes->GetBufferPointer(), bytes->GetBufferSize(),
                                          IID_PPV_ARGS(&root)), "create root signature");
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root.Get();
        pso.CS = a;
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&trace)), "trace pipeline");
        pso.CS = first;
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&denoise1)), "first denoise pipeline");
        pso.CS = second;
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&denoise2)), "second denoise pipeline");
        pso.CS = b;
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&post)), "post pipeline");
    }

    Buffer stage(const void* data, UINT64 bytes, std::vector<Buffer>& transient) {
        auto source = buffer(bytes, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD);
        std::memcpy(map(source), data, bytes);
        source->Unmap(0, nullptr);
        auto target = buffer(bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        list->CopyResource(target.Get(), source.Get());
        transition(target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        transient.push_back(source);
        return target;
    }

    void scene(UINT vertexCount, const UINT* ranges, UINT meshCount, const UINT* rows,
               UINT instanceCount, UINT materialCount) {
        // One opaque triangle BLAS per mesh, packed in a single aligned allocation.
        std::vector<D3D12_RAYTRACING_GEOMETRY_DESC> shapes(meshCount);
        std::vector<Address> offsets(meshCount);
        Inputs bottom{};
        bottom.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL;
        bottom.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        bottom.NumDescs = 1;
        UINT64 total = 0, maxScratch = 0;
        for (UINT i = 0; i < meshCount; ++i) {
            UINT first = ranges[2 * i], count = ranges[2 * i + 1];
            if (!count || count % 3 || first > vertexCount || count > vertexCount - first)
                throw std::runtime_error("DXR: invalid triangle range");
            auto& g = shapes[i];
            g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES;
            g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE;
            g.Triangles.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT;
            g.Triangles.VertexCount = count;
            g.Triangles.VertexBuffer = {verts->GetGPUVirtualAddress() + UINT64(first) * stride, stride};
            bottom.pGeometryDescs = &g;
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
            device->GetRaytracingAccelerationStructurePrebuildInfo(&bottom, &info);
            offsets[i] = total;
            constexpr UINT64 mask = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT - 1;
            total += (info.ResultDataMaxSizeInBytes + mask) & ~mask;
            maxScratch = std::max(maxScratch, info.ScratchDataSizeInBytes);
        }
        blas = buffer(total, asState);
        instances.resize(instanceCount);
        for (UINT i = 0; i < instanceCount; ++i) {
            const UINT* m = rows + 4 * i;
            if (m[0] >= meshCount || m[1] != ranges[2 * m[0]] || m[2] >= materialCount)
                throw std::runtime_error("DXR: invalid instance metadata");
            auto& d = instances[i];
            d.InstanceID = i;
            d.InstanceMask = 0xff;
            d.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE;
            d.AccelerationStructure = blas->GetGPUVirtualAddress() + offsets[m[0]];
        }

        // Config and instance descriptors share one persistently mapped upload buffer.
        upload = buffer(256 + sizeof(Instance) * instanceCount, D3D12_RESOURCE_STATE_GENERIC_READ,
                        D3D12_HEAP_TYPE_UPLOAD);
        mapped = map(upload);
        top.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL;
        top.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE |
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE;
        top.NumDescs = instanceCount;
        top.InstanceDescs = upload->GetGPUVirtualAddress() + 256;
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info{};
        device->GetRaytracingAccelerationStructurePrebuildInfo(&top, &info);
        tlas = buffer(info.ResultDataMaxSizeInBytes, asState);
        scratch = buffer(std::max({maxScratch, info.ScratchDataSizeInBytes, info.UpdateScratchDataSizeInBytes}), uaState);
        for (UINT i = 0; i < meshCount; ++i) {
            bottom.pGeometryDescs = &shapes[i];
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
            build.Inputs = bottom;
            build.DestAccelerationStructureData = blas->GetGPUVirtualAddress() + offsets[i];
            build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
            if (i + 1 == meshCount) {
                lastMesh = shapes[i];
                lastBuild = build;
                lastBuild.Inputs.pGeometryDescs = &lastMesh;
            }
            list->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
            uav(scratch.Get());
        }
        uav(blas.Get());
    }

    void deform(const float* data, UINT count) {
        if (!data || count != lastMesh.Triangles.VertexCount)
            throw std::runtime_error("DXR: deformation must match the last mesh's vertex count");
        const UINT64 bytes = UINT64(count) * stride;
        if (!editedVertices)
            editedVertices = buffer(bytes, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_HEAP_TYPE_UPLOAD);
        std::memcpy(map(editedVertices), data, bytes);
        editedVertices->Unmap(0, nullptr);
        meshDirty = true;
    }

    void update(const float* transforms) {
        // A deformed surface changes TLAS bounds even with a stationary instance.
        bool dirty = !built || meshDirty;
        if (meshDirty) {
            const auto& tri = lastMesh.Triangles;
            const auto offset = tri.VertexBuffer.StartAddress - verts->GetGPUVirtualAddress();
            transition(verts, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            list->CopyBufferRegion(verts.Get(), offset, editedVertices.Get(), 0, UINT64(tri.VertexCount) * stride);
            transition(verts, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
            list->BuildRaytracingAccelerationStructure(&lastBuild, 0, nullptr);
            uav();  // Complete BLAS writes and scratch use before the TLAS refit.
            meshDirty = false;
        }
        for (auto& d : instances) {
            if (std::memcmp(d.Transform, transforms, sizeof(d.Transform))) {
                std::memcpy(d.Transform, transforms, sizeof(d.Transform));
                dirty = true;
            }
            transforms += 12;
        }
        if (!dirty) return;
        std::memcpy(mapped + 256, instances.data(), sizeof(Instance) * instances.size());
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC build{};
        build.Inputs = top;
        build.DestAccelerationStructureData = tlas->GetGPUVirtualAddress();
        build.ScratchAccelerationStructureData = scratch->GetGPUVirtualAddress();
        if (built) {
            build.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
            build.SourceAccelerationStructureData = build.DestAccelerationStructureData;
        }
        list->BuildRaytracingAccelerationStructure(&build, 0, nullptr);
        uav(tlas.Get());
        built = true;
    }

    void frame(const float* transforms, const float* config, UINT* output) {
        check(allocator->Reset(), "reset allocator");
        check(list->Reset(allocator.Get(), trace.Get()), "reset command list");
        std::memcpy(mapped, config, 256);
        update(transforms);
        list->SetComputeRootSignature(root.Get());
        list->SetComputeRootConstantBufferView(0, upload->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(1, tlas->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(2, verts->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(3, meta->GetGPUVirtualAddress());
        list->SetComputeRootShaderResourceView(4, materials->GetGPUVirtualAddress());
        for (UINT i = 0; i < imageCount; ++i)
            list->SetComputeRootUnorderedAccessView(5 + i, images[i]->GetGPUVirtualAddress());

        const UINT x = (width + 7) / 8, y = (height + 7) / 8;
        list->Dispatch(x, y, 1);
        for (auto* pass : {denoise1.Get(), denoise2.Get(), post.Get()}) {
            uav();
            list->SetPipelineState(pass);
            list->Dispatch(x, y, 1);
        }
        transition(images[4], uaState, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->CopyResource(readback.Get(), images[4].Get());
        transition(images[4], D3D12_RESOURCE_STATE_COPY_SOURCE, uaState);
        submit();

        const SIZE_T bytes = SIZE_T(width) * height * 8;
        std::memcpy(output, map(readback, bytes), bytes);
        D3D12_RANGE noWrites{};
        readback->Unmap(0, &noWrites);
    }
};

std::unique_ptr<Renderer> renderer;
std::mutex gate;
thread_local char error[256];

template <class F>
const char* execute(F fn) {
    std::lock_guard<std::mutex> lock(gate);
    try {
        fn();
        return nullptr;
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
        return error;
    }
}
} // namespace

#define API extern "C" __declspec(dllexport)
API const char* init(uint32_t width, uint32_t height, const float* verts, uint32_t vertexCount,
                     const uint32_t* ranges, uint32_t meshCount, const uint32_t* metadata,
                     uint32_t instanceCount, const float* materials, uint32_t materialCount,
                     const void* shader, uint32_t shaderBytes, const void* post, uint32_t postBytes,
                     const void* denoise1, uint32_t denoise1Bytes, const void* denoise2, uint32_t denoise2Bytes) {
    return execute([&] {
        if (!width || !height || !verts || !vertexCount || !ranges || !meshCount ||
            !metadata || !instanceCount || instanceCount > 0x1000000 || !materials ||
            !materialCount || !shader || !shaderBytes || !post || !postBytes ||
            !denoise1 || !denoise1Bytes || !denoise2 || !denoise2Bytes)
            throw std::runtime_error("DXR: missing scene, frame size or shaders");
        renderer.reset();
        auto r = std::make_unique<Renderer>();
        r->setup();
        r->pipelines({shader, shaderBytes}, {post, postBytes}, {denoise1, denoise1Bytes}, {denoise2, denoise2Bytes});
        r->width = width;
        r->height = height;
        const UINT64 pixels = UINT64(width) * height;
        for (UINT i = 0; i < Renderer::imageCount; ++i)
            r->images[i] = r->buffer(pixels * (i == 4 ? 8 : 16), uaState);
        r->readback = r->buffer(pixels * 8, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_HEAP_TYPE_READBACK);
        std::vector<Buffer> transient;
        r->verts = r->stage(verts, UINT64(vertexCount) * stride, transient);
        r->meta = r->stage(metadata, UINT64(instanceCount) * 16, transient);
        r->materials = r->stage(materials, UINT64(materialCount) * 32, transient);
        r->scene(vertexCount, ranges, meshCount, metadata, instanceCount, materialCount);
        r->submit();
        renderer = std::move(r);
    });
}

API const char* draw(const float* transforms, const float* config, uint32_t* output) {
    return execute([&] {
        if (!renderer || !transforms || !config || !output)
            throw std::runtime_error("DXR: no active scene or missing frame buffers");
        renderer->frame(transforms, config, output);
    });
}

API const char* deform(const float* verts, uint32_t vertexCount) {
    return execute([&] {
        if (!renderer) throw std::runtime_error("DXR: no active scene");
        renderer->deform(verts, vertexCount);
    });
}

API void shutdown() {
    std::lock_guard<std::mutex> lock(gate);
    renderer.reset();
}
