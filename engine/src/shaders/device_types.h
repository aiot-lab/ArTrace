#pragma once

// 设备端：只定义必要的结构体，不包含任何OptiX类型重定义
#include <vector_types.h> // 只包含CUDA基本类型

struct Material
{
    float absorption;
    float scattering;
};

struct Payload
{
    float t_hit;
    unsigned int primitive_id;
    float3 hit_normal;
};

struct OcclusionPayload
{
    bool occluded;
};

struct HitGroupData
{
    const float3 *vertices;
    const uint3 *faces;
};

// struct Params
// {
//     OptixTraversableHandle handle;
//     const Material *materials;
//     const int *face_material_ids;
//     const float3 *vertices;
//     const uint3 *faces;

//     // 主光线数据
//     const float3 *ray_origins;
//     const float3 *ray_directions;
//     Payload *payloads;

//     // 阴影光线数据
//     const float3 *shadow_ray_origins;
//     const float3 *shadow_ray_directions;
//     OcclusionPayload *occlusion_payloads;
// };

#ifndef __CUDA_ARCH__
#include "../optix_constants.h"
#endif