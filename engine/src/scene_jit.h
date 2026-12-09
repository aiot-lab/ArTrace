#pragma once

#include "shaders/device_types.h"

#include <string>
#include <vector_types.h>
#include <memory>
#include <drjit-core/optix.h>
#include <art/ray.h>

// Forward declaration for the helper function from renderer.cpp
std::string read_ptx_file(const std::string &filepath);

// Simple SBT record structure.
struct SbtRecord
{
    alignas(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    HitGroupData data;
};

// A struct to hold all SBT records together.
// struct ShaderBindingTable
// {
//     CUdeviceptr raygen = 0;
//     CUdeviceptr miss = 0;
//     CUdeviceptr hitgroup = 0;
//     unsigned int miss_stride = 0;
//     unsigned int miss_count = 0;
//     unsigned int hitgroup_stride = 0;
//     unsigned int hitgroup_count = 0;

//     // Add entries for shadow ray pipeline
//     CUdeviceptr shadow_raygen = 0;
//     CUdeviceptr shadow_miss = 0;
//     CUdeviceptr shadow_hitgroup = 0;
//     unsigned int shadow_miss_stride = 0;
//     unsigned int shadow_miss_count = 0;
//     unsigned int shadow_hitgroup_stride = 0;
//     unsigned int shadow_hitgroup_count = 0;
// };

namespace art
{

    /**
     * @brief Host-side representation of acoustic materials using Dr.Jit arrays.
     */
    struct AcousticMaterial
    {
        Float absorption;
        Float scattering;
    };

    /**
     * @brief Manages the OptiX scene representation.
     *
     * This class is responsible for taking geometric data (as Dr.Jit
     * arrays), building the necessary acceleration structures (GAS/IAS), and
     * preparing the scene for tracing.
     */
    class OptixJitScene
    {
    public:
        OptixJitScene(const nb::dict &geometry, const nb::dict &materials);
        ~OptixJitScene();

        OptixJitScene(const OptixJitScene &) = delete;
        OptixJitScene &operator=(const OptixJitScene &) = delete;

        void build_gas(const nb::dict &geometry); // geometry acceleration structure
        void build_ias();                         // index acceleration structure
        void build_sbt();                         // shader binding table
        void cleanup();

        void setup_drjit_pipeline(); // set up the pipeline for drjit + optix

        Vector3f vertices_for_renderer() const
        {
            return Vector3f(Float(vertices_.x()), Float(vertices_.y()), Float(vertices_.z()));
        }

        UInt32 face_material_ids_for_renderer() const
        {
            return UInt32(face_material_ids_);
        }

        /// Per-material coefficients, as the arrays the renderer actually reads.
        ///
        /// These are handed out and taken back as Dr.Jit arrays rather than plain
        /// buffers so that a caller can attach them to an autodiff graph: assigning a
        /// gradient-enabled array here is what lets a loss computed on the impulse
        /// response be differentiated with respect to the material.
        Float absorption() const { return materials_.absorption; }
        Float scattering() const { return materials_.scattering; }

        void set_absorption(const Float &absorption);
        void set_scattering(const Float &scattering);

        OptixTraversableHandle handle() const { return ias_handle_; }
        const OptixPipeline &pipeline() const { return pipeline_; }
        const OptixShaderBindingTable &sbt() const { return sbt_; }
        const AcousticMaterial &materials() const { return materials_; }
        AcousticMaterial &materials() { return materials_; }
        const UInt32P &face_material_ids() const { return face_material_ids_; }
        const Vector3fP &vertices() const { return vertices_; }
        const Vector3uP &faces() const { return faces_; }

        Hit trace(const Ray<Vector3f> &ray);
        /// trace() without the device synchronisation and diagnostics.
        Hit trace_fast(const Ray<Vector3f> &ray);
        Mask trace_any(const Ray<Vector3f> &ray);

        uint32_t pipeline_handle() const { return pipeline_handle_; }
        uint32_t sbt_handle() const { return sbt_handle_; }
        uint32_t shadow_sbt_handle() const { return shadow_sbt_handle_; }

    private:
        // OptiX context and pipeline
        bool is_cleaned_up_ = false;
        OptixDeviceContext context_ = nullptr;
        OptixPipeline pipeline_ = nullptr;
        OptixPipelineCompileOptions pipeline_compile_options_ = {};
        OptixPipelineLinkOptions pipeline_link_options_ = {};
        OptixModule module_ = nullptr;

        uint32_t pipeline_handle_;
        uint32_t sbt_handle_;
        uint32_t shadow_sbt_handle_;

        // Program groups
        enum ProgramGroupIDs
        {
            // PG_PRIMARY_RAYGEN,
            PG_PRIMARY_MISS,
            PG_PRIMARY_HIT,
            // PG_SHADOW_RAYGEN,
            PG_SHADOW_MISS,
            PG_SHADOW_ANYHIT,
            NUM_PROGRAM_GROUPS
        };
        OptixProgramGroup program_groups_[NUM_PROGRAM_GROUPS];
        // OptixProgramGroup *program_groups_;

        // Acceleration structures
        OptixTraversableHandle ias_handle_ = 0;
        void *ias_buffer_ = nullptr;
        OptixTraversableHandle gas_handle_ = 0;
        void *gas_buffer_ = nullptr;

        // Shader Binding Table
        OptixShaderBindingTable sbt_;
        OptixShaderBindingTable shadow_sbt;
        void *sbt_buffer_ = nullptr;

        // AoS data for OptiX
        FloatP vertices_aos_buffer_;
        UInt32P faces_aos_buffer_;

        // Scene data on the device
        Vector3fP vertices_;
        Vector3uP faces_;
        UInt32P face_material_ids_;
        AcousticMaterial materials_;

        // staic device buffer
        void *d_vertices_static = nullptr;
        void *d_faces_static = nullptr;
        size_t vertices_count_static = 0;
        size_t faces_count_static = 0;
    };

} // namespace art
