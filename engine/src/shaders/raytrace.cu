#include <optix.h>
#include <optix_device.h>
#include "helpers.h"
#include "device_types.h"

// =================================================================
// Ray Generation Program (Empty - using DrJit-core API)
// =================================================================
// extern "C" __global__ void __raygen__rg()
// {
//     // Empty - ray generation is handled by jit_optix_ray_trace on host side
// }

// =================================================================
// Miss Program
// =================================================================
extern "C" __global__ void __miss__ms()
{
    optixSetPayload_0(__float_as_uint(1e16f)); // t_hit = infinity
    optixSetPayload_1(0xFFFFFFFF);
    optixSetPayload_2(0);
    optixSetPayload_3(0);
    optixSetPayload_4(0);
}

// =================================================================
// Closest Hit Program - TEST VERSION
// =================================================================
extern "C" __global__ void __closesthit__ch()
{
    // // DIAGNOSTIC TEST: Set fixed values to verify shader is being called
    // // If you see these values (999, 123, 1, 2, 3) in output, shader works!
    // optixSetPayload_0(__float_as_uint(999.0f)); // t_hit = 999
    // optixSetPayload_1(123);                     // prim_id = 123
    // optixSetPayload_2(__float_as_uint(1.0f));   // normal.x = 1
    // optixSetPayload_3(__float_as_uint(2.0f));   // normal.y = 2
    // optixSetPayload_4(__float_as_uint(3.0f));   // normal.z = 3

    // // CRITICAL: Early return to prevent executing any code below
    // return;

    // Production code below (will NOT execute due to return above)
    int primitive_id = optixGetPrimitiveIndex();
    float t_hit = optixGetRayTmax();

    // Get data from SBT record
    const HitGroupData *sbt_data = (const HitGroupData *)optixGetSbtDataPointer();

    // Get triangle vertices
    uint3 face = sbt_data->faces[primitive_id];
    float3 v0 = sbt_data->vertices[face.x];
    float3 v1 = sbt_data->vertices[face.y];
    float3 v2 = sbt_data->vertices[face.z];

    // Compute geometric normal
    float3 e1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 e2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
    float3 normal = normalize(cross(e1, e2));

    optixSetPayload_0(__float_as_uint(t_hit));
    optixSetPayload_1(primitive_id);
    optixSetPayload_2(__float_as_uint(normal.x));
    optixSetPayload_3(__float_as_uint(normal.y));
    optixSetPayload_4(__float_as_uint(normal.z));
}

// =================================================================
// Shadow Ray - Ray Generation (Empty - using DrJit-core API)
// =================================================================
// extern "C" __global__ void __raygen__shadow()
// {
//     // Empty - shadow ray tracing is handled by jit_optix_ray_trace on host side
// }

// =================================================================
// Shadow Ray - Miss Program
// =================================================================
extern "C" __global__ void __miss__shadow()
{
    // If we miss, the path is not occluded
    optixSetPayload_0(0); // occluded = false
}

// =================================================================
// Shadow Ray - Any Hit Program
// =================================================================
extern "C" __global__ void __anyhit__shadow()
{
    // If we hit anything, the path is occluded
    optixSetPayload_0(1); // occluded = true
    optixTerminateRay();
}
