#pragma once

#include <optix.h>
#include <optix_stubs.h>
#include <cuda_runtime.h>
#include <vector_types.h>
#ifdef __CUDACC__
#include <cuda_runtime_api.h>
#else
extern "C" __device__ unsigned int __float_as_uint(float);
extern "C" __device__ float __uint_as_float(unsigned int);
#endif

static __forceinline__ __device__ void *unpackPointer(unsigned int i0, unsigned int i1)
{
    const unsigned long long uptr = static_cast<unsigned long long>(i0) << 32 | i1;
    void *ptr = reinterpret_cast<void *>(uptr);
    return ptr;
}

static __forceinline__ __device__ void packPointer(void *ptr, unsigned int &i0, unsigned int &i1)
{
    const unsigned long long uptr = reinterpret_cast<unsigned long long>(ptr);
    i0 = uptr >> 32;
    i1 = uptr & 0x00000000ffffffff;
}

// Helper to convert a float to a payload uint.
static __forceinline__ __device__ unsigned int optixConvertFloatToPayload(float f)
{
    return __float_as_uint(f);
}

// Helper to convert a payload uint to a float.
static __forceinline__ __device__ float optixConvertPayloadToFloat(unsigned int u)
{
    return __uint_as_float(u);
}

// Vector math functions
static __forceinline__ __device__ float3 cross(const float3 &a, const float3 &b)
{
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

static __forceinline__ __device__ float dot(const float3 &a, const float3 &b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static __forceinline__ __device__ float3 operator-(const float3 &a, const float3 &b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static __forceinline__ __device__ float3 normalize(const float3 &v)
{
    float invLen = rsqrtf(dot(v, v));
    return make_float3(v.x * invLen, v.y * invLen, v.z * invLen);
}
