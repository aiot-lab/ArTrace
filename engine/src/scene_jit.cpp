// #include <optix_stack_size.h>
#include <drjit/array.h>
#include <drjit/autodiff.h>
#include <drjit-core/optix.h>
#include <drjit/jit.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>
// #include <optix_function_table_definition.h>
// #include <optix_stubs.h>
#include "optix_constants.h"
#include "shaders/device_types.h"
#include <iostream>
#include "scene_jit.h"
extern "C" const char ptx_string[];

namespace art
{

    static void context_log_cb(unsigned int level, const char *tag, const char *message, void *)
    {
        fprintf(stderr, "[%2u][%12s]: %s\n", level, tag, message);
    }

    static std::string dlpack_dtype_to_string(uint8_t code, uint8_t bits)
    {
        std::string string_type = "";
        switch (code)
        {
        case 0:
            string_type = "Int";
            break;
        case 1:
            string_type = "UInt";
            break;
        case 2:
            string_type = "Float";
            break;
        case 4:
            string_type = "Bfloat";
            break;
        case 5:
            string_type = "Complex";
            break;
        default:
            throw std::runtime_error("Unsupported dlpack code.");
        }

        string_type += std::to_string(bits);
        return string_type;
    }

    OptixJitScene::OptixJitScene(const nb::dict &geometry, const nb::dict &materials)
    {
        // 0. Check the input format
        if (!geometry.contains("vertices"))
        {
            throw std::runtime_error("Missing 'vertices' in geometry");
        }

        auto vertices_py = nb::cast<nb::ndarray<>>(geometry["vertices"]);

        // Check Type
        if (vertices_py.dtype() != nb::dtype<float>())
        {
            throw std::runtime_error(
                "Invalid vertices dtype: expected float32, got " +
                dlpack_dtype_to_string(vertices_py.dtype().code, vertices_py.dtype().bits));
        }

        auto faces_py = nb::cast<nb::ndarray<>>(geometry["faces"]);

        // Check Type
        if (faces_py.dtype() != nb::dtype<uint32_t>())
        {
            throw std::runtime_error(
                "Invalid faces dtype: expected uint32, got " +
                dlpack_dtype_to_string(faces_py.dtype().code, faces_py.dtype().bits));
        }

        // 1. Initialize CUDA and OptiX context
        spdlog::info("Initializing Dr.Jit CUDA backend...");
        try
        {
            static bool is_initialized_ = false;
            if (!is_initialized_)
            {
                is_initialized_ = true;
                spdlog::info("Dr.Jit not initialized yet, initializing now...");
                jit_init((int)JitBackend::CUDA);
                spdlog::info("Dr.Jit CUDA backend initialized successfully");
            }
            else
            {
                spdlog::info("Dr.Jit already initialized, reusing context");
                dr::sync_thread();
                jit_flush_malloc_cache();
                jit_flush_kernel_cache();
                cudaDeviceSynchronize();
                // jit_cuda_pop_context();
                // jit_cuda_push_context(jit_cuda_context());
            }
        }
        catch (const std::exception &e)
        {
            spdlog::warn("Dr.Jit may already be initialized: {}", e.what());
        }
        jit_cuda_push_context(jit_cuda_context());
        context_ = jit_optix_context(); // get context

        // 2. set pipeline compile options
        pipeline_compile_options_ = {};
        pipeline_compile_options_.usesMotionBlur = false;
        // pipeline_compile_options_.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_compile_options_.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        pipeline_compile_options_.numPayloadValues = 5;
        pipeline_compile_options_.numAttributeValues = 2;
        pipeline_compile_options_.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_compile_options_.pipelineLaunchParamsVariableName = "params";
        pipeline_compile_options_.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;

        pipeline_link_options_.maxTraceDepth = 1;

        // 3. create the drjit pipeline and program groups
        setup_drjit_pipeline();

        // 4. config the pipeline
        pipeline_handle_ = jit_optix_configure_pipeline(
            &pipeline_compile_options_,
            module_,
            program_groups_,
            NUM_PROGRAM_GROUPS);
        // jit_var_inc_ref(pipeline_handle_);

        // 5. load materials
        auto absorption_py = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(materials["absorption"]);
        materials_.absorption = dr::load<Float>(absorption_py.data(), absorption_py.size());
        auto scattering_py = nb::cast<nb::ndarray<float, nb::shape<-1>, nb::c_contig, nb::device::cpu>>(materials["scattering"]);
        materials_.scattering = dr::load<Float>(scattering_py.data(), scattering_py.size());

        // 6. construct geometry and shading bind table
        build_gas(geometry);
        build_ias();
        build_sbt();

        // jit_set_flag(JitFlag::Debug, 1);
    }

    OptixJitScene::~OptixJitScene()
    {
        if (!is_cleaned_up_)
        {
            cleanup();
            is_cleaned_up_ = true;
        }
    }

    namespace
    {
        /// Materials are addressed by the face material IDs baked into the scene, so a
        /// replacement has to keep the same number of entries or those IDs would index
        /// past the end of the array.
        void check_material_width(const Float &replacement, const Float &current,
                                  const char *name)
        {
            size_t expected = dr::width(current), got = dr::width(replacement);
            if (got != expected)
                throw std::runtime_error(
                    std::string("set_") + name + "(): expected " +
                    std::to_string(expected) + " entries to match the scene's material "
                    "count, but got " + std::to_string(got));
        }
    }

    void OptixJitScene::set_absorption(const Float &absorption)
    {
        check_material_width(absorption, materials_.absorption, "absorption");
        materials_.absorption = absorption;
    }

    void OptixJitScene::set_scattering(const Float &scattering)
    {
        check_material_width(scattering, materials_.scattering, "scattering");
        materials_.scattering = scattering;
    }

    void OptixJitScene::setup_drjit_pipeline()
    {
        char log[2048];
        size_t log_size = sizeof(log);

        typedef OptixResult (*OptixModuleCreateFn)(
            OptixDeviceContext, const OptixModuleCompileOptions *,
            const OptixPipelineCompileOptions *, const char *, size_t,
            char *, size_t *, OptixModule *);

        typedef OptixResult (*OptixProgramGroupCreateFn)(
            OptixDeviceContext, const OptixProgramGroupDesc *, unsigned int,
            const OptixProgramGroupOptions *, char *, size_t *, OptixProgramGroup *);

        OptixModuleCreateFn optixModuleCreate =
            (OptixModuleCreateFn)jit_optix_lookup("optixModuleCreate");
        OptixProgramGroupCreateFn optixProgramGroupCreate =
            (OptixProgramGroupCreateFn)jit_optix_lookup("optixProgramGroupCreate");

        // Module Create
        OptixModuleCompileOptions module_compile_options = {};

        // std::cout << "=========================" << std::endl;
        // std::cout << "PTX string diagnostics: " << std::endl;
        // std::cout << "  PTX string address: " << (void *)ptx_string << std::endl;
        // size_t ptx_len = strlen(ptx_string);
        // std::cout << "  PTX string length: " << ptx_len << " bytes" << std::endl;

        jit_optix_check(optixModuleCreate(
            context_, &module_compile_options, &pipeline_compile_options_,
            ptx_string, strlen(ptx_string), log, &log_size, &module_));

        spdlog::info("=== OptiX Module Creation Log ===");
        if (log_size > 1)
        {
            spdlog::info("Log content:\n{}", log);
        }
        else
        {
            spdlog::info("No log output (success)");
        }
        spdlog::info("Module handle: {}", module_);

        // create program group
        OptixProgramGroupOptions pg_options = {};
        OptixProgramGroupDesc pg_descs[NUM_PROGRAM_GROUPS];
        memset(pg_descs, 0, sizeof(pg_descs));

        // // primary ray program group
        // pg_descs[PG_PRIMARY_RAYGEN].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        // pg_descs[PG_PRIMARY_RAYGEN].raygen.module = module_;
        // pg_descs[PG_PRIMARY_RAYGEN].raygen.entryFunctionName = "__raygen__rg";

        pg_descs[PG_PRIMARY_MISS].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        pg_descs[PG_PRIMARY_MISS].miss.module = module_;
        pg_descs[PG_PRIMARY_MISS].miss.entryFunctionName = "__miss__ms";

        pg_descs[PG_PRIMARY_HIT].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        pg_descs[PG_PRIMARY_HIT].hitgroup.moduleCH = module_;
        pg_descs[PG_PRIMARY_HIT].hitgroup.entryFunctionNameCH = "__closesthit__ch";

        // // shadow light program group
        // pg_descs[PG_SHADOW_RAYGEN].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        // pg_descs[PG_SHADOW_RAYGEN].raygen.module = module_;
        // pg_descs[PG_SHADOW_RAYGEN].raygen.entryFunctionName = "__raygen__shadow";

        pg_descs[PG_SHADOW_MISS].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        pg_descs[PG_SHADOW_MISS].miss.module = module_;
        pg_descs[PG_SHADOW_MISS].miss.entryFunctionName = "__miss__shadow";

        pg_descs[PG_SHADOW_ANYHIT].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        pg_descs[PG_SHADOW_ANYHIT].hitgroup.moduleAH = module_;
        pg_descs[PG_SHADOW_ANYHIT].hitgroup.entryFunctionNameAH = "__anyhit__shadow";

        jit_optix_check(optixProgramGroupCreate(
            context_, pg_descs, NUM_PROGRAM_GROUPS, &pg_options,
            log, &log_size, reinterpret_cast<OptixProgramGroup *>(program_groups_)));

        spdlog::info("=== OptiX Module Creation Log ===");
        if (log_size > 1)
        {
            spdlog::info("Log content:\n{}", log);
        }
        else
        {
            spdlog::info("No log output (success)");
        }
        spdlog::info("Module handle: {}", module_);

        spdlog::info("OptiX module and program groups created successfully");
    }

    void OptixJitScene::build_gas(const nb::dict &geometry)
    {

        typedef OptixResult (*OptixAccelComputeMemoryUsageFn)(
            OptixDeviceContext, const OptixAccelBuildOptions *,
            const OptixBuildInput *, unsigned int, OptixAccelBufferSizes *);

        typedef OptixResult (*OptixAccelBuildFn)(
            OptixDeviceContext, CUstream, const OptixAccelBuildOptions *,
            const OptixBuildInput *, unsigned int, CUdeviceptr, size_t,
            CUdeviceptr, size_t, OptixTraversableHandle *,
            const OptixAccelEmitDesc *, unsigned int);

        OptixAccelComputeMemoryUsageFn optixAccelComputeMemoryUsage =
            (OptixAccelComputeMemoryUsageFn)jit_optix_lookup("optixAccelComputeMemoryUsage");
        OptixAccelBuildFn optixAccelBuild =
            (OptixAccelBuildFn)jit_optix_lookup("optixAccelBuild");

        // check data format, default AoS
        bool is_soa_format = false;
        if (geometry.contains("layout") && nb::cast<std::string>(geometry["layout"]) == "soa")
        {
            is_soa_format = true;
        }

        size_t n_vertices, n_faces;

        if (is_soa_format)
        {
            // Process SoA data (from drjit)
            vertices_ = nb::cast<Vector3fP>(geometry["vertices"]);
            faces_ = nb::cast<Vector3uP>(geometry["faces"]);
            face_material_ids_ = nb::cast<UInt32P>(geometry["face_material_ids"]);

            n_vertices = vertices_.x().size();
            n_faces = faces_.x().size();
            auto n_face_materials = face_material_ids_.size();

            if (n_faces != n_face_materials)
            {
                throw std::runtime_error(
                    "face_material_ids length (" + std::to_string(n_face_materials) +
                    ") does not match faces count (" + std::to_string(n_faces) + ")");
            }

            // Create vertice data
            vertices_aos_buffer_ = dr::empty<FloatP>(n_vertices * 3);
            UInt32P v_indices = dr::arange<UInt32P>(n_vertices);

            // Convert
            dr::scatter(vertices_aos_buffer_, vertices_.x(), v_indices * 3 + 0);
            dr::scatter(vertices_aos_buffer_, vertices_.y(), v_indices * 3 + 1);
            dr::scatter(vertices_aos_buffer_, vertices_.z(), v_indices * 3 + 2);

            // Create AoS data index
            faces_aos_buffer_ = dr::empty<UInt32P>(n_faces * 3);
            UInt32P f_indices = dr::arange<UInt32P>(n_faces);

            dr::scatter(faces_aos_buffer_, faces_.x(), f_indices * 3 + 0);
            dr::scatter(faces_aos_buffer_, faces_.y(), f_indices * 3 + 1);
            dr::scatter(faces_aos_buffer_, faces_.z(), f_indices * 3 + 2);
        }
        else
        {
            // Process AoS data from Numpy
            auto vertices_py = nb::cast<nb::ndarray<float, nb::shape<-1, 3>, nb::c_contig>>(geometry["vertices"]);
            auto faces_py = nb::cast<nb::ndarray<uint32_t, nb::shape<-1, 3>, nb::c_contig>>(geometry["faces"]);
            auto face_material_ids_py = nb::cast<nb::ndarray<uint32_t, nb::shape<-1>, nb::c_contig>>(geometry["face_material_ids"]);

            n_vertices = vertices_py.shape(0);
            n_faces = faces_py.shape(0);
            auto n_face_materials = face_material_ids_py.shape(0);

            if (n_faces != n_face_materials)
            {
                throw std::runtime_error(
                    "face_material_ids length (" + std::to_string(n_face_materials) +
                    ") does not match faces count (" + std::to_string(n_faces) + ")");
            }

            // Load as drjit flat array
            FloatP vertices_flat = dr::load<FloatP>(vertices_py.data(), n_vertices * 3);
            UInt32P faces_flat = dr::load<UInt32P>(faces_py.data(), n_faces * 3);
            face_material_ids_ = dr::load<UInt32P>(face_material_ids_py.data(), face_material_ids_py.size());

            // Transform to SoA for Drjit
            UInt32P idx_v = dr::arange<UInt32P>(n_vertices);
            vertices_ = Vector3fP(
                dr::gather<FloatP>(vertices_flat, idx_v * 3 + 0),
                dr::gather<FloatP>(vertices_flat, idx_v * 3 + 1),
                dr::gather<FloatP>(vertices_flat, idx_v * 3 + 2));

            UInt32P idx_f = dr::arange<UInt32P>(n_faces);
            faces_ = Vector3uP(
                dr::gather<UInt32P>(faces_flat, idx_f * 3 + 0),
                dr::gather<UInt32P>(faces_flat, idx_f * 3 + 1),
                dr::gather<UInt32P>(faces_flat, idx_f * 3 + 2));

            // AoS data
            vertices_aos_buffer_ = dr::load<FloatP>(vertices_py.data(), n_vertices * 3);
            faces_aos_buffer_ = dr::load<UInt32P>(faces_py.data(), n_faces * 3);
        }

        dr::eval(vertices_aos_buffer_, faces_aos_buffer_);
        dr::sync_thread();

        spdlog::debug("\n========== CRITICAL DIAGNOSTIC (BEFORE GAS BUILD) ==========");
        spdlog::debug("DrJit arrays evaluated before GAS build");
        spdlog::debug("  vertices_aos_buffer_.data() = {}", (void *)vertices_aos_buffer_.data());
        spdlog::debug("  faces_aos_buffer_.data() = {}", (void *)faces_aos_buffer_.data());
        spdlog::debug("  n_vertices = {}", n_vertices);
        spdlog::debug("  n_faces = {}", n_faces);

        size_t v_size = n_vertices * sizeof(float) * 3;
        size_t f_size = n_faces * sizeof(uint32_t) * 3;
        cudaDeviceSynchronize();
        if (d_vertices_static)
        {
            cudaFree(d_vertices_static);
            d_vertices_static = nullptr;
        }
        if (d_faces_static)
        {
            cudaFree(d_faces_static);
            d_faces_static = nullptr;
        }
        cudaDeviceSynchronize();
        cudaMalloc(&d_vertices_static, v_size);
        cudaMalloc(&d_faces_static, f_size);

        cudaMemcpy(d_vertices_static, vertices_aos_buffer_.data(), v_size, cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_faces_static, faces_aos_buffer_.data(), f_size, cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();

        // float pre_build_vertices[9];
        // uint32_t pre_build_faces[3];
        // jit_memcpy(JitBackend::CUDA, pre_build_vertices, vertices_aos_buffer_.data(), 9 * sizeof(float));
        // jit_memcpy(JitBackend::CUDA, pre_build_faces, faces_aos_buffer_.data(), 3 * sizeof(uint32_t));
        // jit_sync_thread();

        // spdlog::debug(" Pre-build vertex check:");
        // spdlog::debug("    v0: ({}, {}, {})", pre_build_vertices[0], pre_build_vertices[1], pre_build_vertices[2]);
        // spdlog::debug("    v1: ({}, {}, {})", pre_build_vertices[3], pre_build_vertices[4], pre_build_vertices[5]);
        // spdlog::debug("    v2: ({}, {}, {})", pre_build_vertices[6], pre_build_vertices[7], pre_build_vertices[8]);
        // spdlog::debug("  Pre-build face check:");
        // spdlog::debug("    f0: ({}, {}, {})", pre_build_faces[0], pre_build_faces[1], pre_build_faces[2]);
        // spdlog::debug("=============================================================\n");

        // OptiX structure
        OptixBuildInput build_input = {};
        build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        build_input.triangleArray.numVertices = n_vertices;

        // vertice buffer
        // CUdeviceptr d_vertices = (CUdeviceptr)vertices_aos_buffer_.data();
        CUdeviceptr d_vertices = (CUdeviceptr)d_vertices_static;
        build_input.triangleArray.vertexBuffers = &d_vertices;
        // build_input.triangleArray.vertexBuffers = (CUdeviceptr *)&d_vertices_static;
        build_input.triangleArray.vertexStrideInBytes = sizeof(float) * 3;

        // index buffer
        build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
        // build_input.triangleArray.indexBuffer = (CUdeviceptr)faces_aos_buffer_.data();
        build_input.triangleArray.indexBuffer = (CUdeviceptr)d_faces_static;
        build_input.triangleArray.indexStrideInBytes = sizeof(uint32_t) * 3;
        build_input.triangleArray.numIndexTriplets = n_faces;

        uint32_t triangle_input_flags[1] = {OPTIX_GEOMETRY_FLAG_NONE};
        build_input.triangleArray.flags = triangle_input_flags;
        build_input.triangleArray.numSbtRecords = 1;

        // compute memory bound
        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes gas_buffer_sizes;
        jit_optix_check(optixAccelComputeMemoryUsage(context_, &accel_options, &build_input, 1, &gas_buffer_sizes));

        // allocate temp buffer
        void *d_temp_buffer = jit_malloc(AllocType::Device, gas_buffer_sizes.tempSizeInBytes);
        cudaMalloc(&gas_buffer_, gas_buffer_sizes.outputSizeInBytes);
        // gas_buffer_ = jit_malloc(AllocType::Device, gas_buffer_sizes.outputSizeInBytes);

        // construct the optix acc structure
        jit_optix_check(optixAccelBuild(context_, 0, &accel_options, &build_input, 1,
                                        (CUdeviceptr)d_temp_buffer, gas_buffer_sizes.tempSizeInBytes,
                                        (CUdeviceptr)gas_buffer_, gas_buffer_sizes.outputSizeInBytes,
                                        &gas_handle_, nullptr, 0));

        // clean the temporal buffer
        if (d_temp_buffer)
            jit_free(d_temp_buffer);

        // CRITICAL DIAGNOSTIC: Verify GAS was built
        spdlog::debug("GAS Handle: {}", gas_handle_);
        spdlog::debug("GAS buffer size: {} bytes", gas_buffer_sizes.outputSizeInBytes);
        spdlog::debug("Vertices buffer pointer: {}", (void *)vertices_aos_buffer_.data());
        spdlog::debug("Faces buffer pointer: {}", (void *)faces_aos_buffer_.data());

        // // Verify first few vertices (copy back to check)
        // dr::sync_thread();
        // float test_vertices[9];
        // jit_memcpy_async(JitBackend::CUDA, test_vertices, vertices_aos_buffer_.data(), 9 * sizeof(float));
        // jit_sync_thread();
        // spdlog::debug("First 3 vertices from GPU:");
        // spdlog::debug("  v0: ({}, {}, {})", test_vertices[0], test_vertices[1], test_vertices[2]);
        // spdlog::debug("  v1: ({}, {}, {})", test_vertices[3], test_vertices[4], test_vertices[5]);
        // spdlog::debug("  v2: ({}, {}, {})", test_vertices[6], test_vertices[7], test_vertices[8]);
    }

    void OptixJitScene::build_ias()
    {
        typedef OptixResult (*OptixAccelComputeMemoryUsageFn)(
            OptixDeviceContext, const OptixAccelBuildOptions *, const OptixBuildInput *, unsigned int, OptixAccelBufferSizes *);

        typedef OptixResult (*OptixAccelBuildFn)(
            OptixDeviceContext, CUstream, const OptixAccelBuildOptions *,
            const OptixBuildInput *, unsigned int, CUdeviceptr, size_t,
            CUdeviceptr, size_t, OptixTraversableHandle *,
            const OptixAccelEmitDesc *, unsigned int);

        OptixAccelComputeMemoryUsageFn optixAccelComputeMemoryUsage =
            (OptixAccelComputeMemoryUsageFn)jit_optix_lookup("optixAccelComputeMemoryUsage");
        OptixAccelBuildFn optixAccelBuild =
            (OptixAccelBuildFn)jit_optix_lookup("optixAccelBuild");

        OptixInstance instance = {};
        instance.traversableHandle = gas_handle_;
        instance.flags = OPTIX_INSTANCE_FLAG_NONE;
        instance.instanceId = 0;
        instance.sbtOffset = 0;
        instance.visibilityMask = 255;
        dr::Matrix<float, 4> m = dr::identity<dr::Matrix<float, 4>>();
        memcpy(instance.transform, m.data(), sizeof(float) * 12);

        void *d_instance = jit_malloc(AllocType::Device, sizeof(OptixInstance));
        jit_memcpy(JitBackend::CUDA, d_instance, &instance, sizeof(OptixInstance));

        OptixBuildInput instance_input = {};
        instance_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        instance_input.instanceArray.numInstances = 1;
        instance_input.instanceArray.instances = (CUdeviceptr)d_instance;

        OptixAccelBuildOptions accel_options = {};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_NONE;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;

        OptixAccelBufferSizes ias_buffer_sizes;
        jit_optix_check(optixAccelComputeMemoryUsage(context_, &accel_options, &instance_input, 1, &ias_buffer_sizes));

        void *d_temp_buffer = jit_malloc(AllocType::Device, ias_buffer_sizes.tempSizeInBytes);
        cudaMalloc(&ias_buffer_, ias_buffer_sizes.outputSizeInBytes);
        // ias_buffer_ = jit_malloc(AllocType::Device, ias_buffer_sizes.outputSizeInBytes);

        jit_optix_check(optixAccelBuild(context_, 0, &accel_options, &instance_input, 1,
                                        (CUdeviceptr)d_temp_buffer, ias_buffer_sizes.tempSizeInBytes,
                                        (CUdeviceptr)ias_buffer_, ias_buffer_sizes.outputSizeInBytes,
                                        &ias_handle_, nullptr, 0));
        if (d_temp_buffer)
            jit_free(d_temp_buffer);
        if (d_instance)
            jit_free(d_instance);

        spdlog::info("IAS built successfully");
        spdlog::debug("IAS Handle: {}", ias_handle_);
        spdlog::debug("IAS references GAS Handle: {}", gas_handle_);
    }

    void OptixJitScene::build_sbt()
    {
        typedef OptixResult (*OptixSbtRecordPackHeaderFn)(OptixProgramGroup, void *);
        OptixSbtRecordPackHeaderFn optixSbtRecordPackHeader =
            (OptixSbtRecordPackHeaderFn)jit_optix_lookup("optixSbtRecordPackHeader");

        size_t sbt_size = sizeof(SbtRecord) * NUM_PROGRAM_GROUPS;
        void *sbt_host_buffer = jit_malloc(AllocType::HostPinned, sbt_size);

        memset(sbt_host_buffer, 0, sbt_size);
        SbtRecord *sbt_host = (SbtRecord *)sbt_host_buffer;

        // if (vertices_aos_buffer_.index())
        //     jit_var_inc_ref(vertices_aos_buffer_.index());
        // if (faces_aos_buffer_.index())
        //     jit_var_inc_ref(faces_aos_buffer_.index());

        // dr::eval(vertices_aos_buffer_, faces_aos_buffer_);
        // dr::sync_thread();

        // spdlog::debug("NUM_PROGRAM_GROUPS: {}", NUM_PROGRAM_GROUPS);

        // SbtRecord *sbt_host = (SbtRecord *)sbt_host_buffer;
        for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i)
        {
            jit_optix_check(optixSbtRecordPackHeader(program_groups_[i], &sbt_host[i]));

            spdlog::debug("SBT Record [{}] header packed:", i);
            spdlog::debug(" First 8 bytes:");
            for (int j = 0; j < 8; j++)
            {
                spdlog::debug("  byte[{}]: {:02x}", j, (unsigned char)sbt_host[i].header[j]);
                // printf("%02x ", (unsigned char)sbt_host[i].header[j]);
            }

            if (i == PG_PRIMARY_HIT || i == PG_SHADOW_ANYHIT)
            {
                // sbt_host[i].data.vertices = (const float3 *)vertices_aos_buffer_.data();
                sbt_host[i].data.vertices = (const float3 *)d_vertices_static;
                // sbt_host[i].data.faces = (const uint3 *)faces_aos_buffer_.data();
                sbt_host[i].data.faces = (const uint3 *)d_faces_static;

                spdlog::debug("SBT Record [{}] geometry data:", i);
                spdlog::debug("  vertices pointer: {}", (void *)sbt_host[i].data.vertices);
                spdlog::debug("  faces pointer: {}", (void *)sbt_host[i].data.faces);
            }
            // if (i == PG_SHADOW_ANYHIT)
            // {
            //     // sbt_host[i].data.vertices = (const float3 *)vertices_aos_buffer_.data();
            //     sbt_host[i].data.vertices = (const float3 *)d_vertices_static;
            //     // sbt_host[i].data.faces = (const uint3 *)faces_aos_buffer_.data();
            //     sbt_host[i].data.faces = (const uint3 *)d_faces_static;
            // }
        }

        // move to device memory
        // sbt_buffer_ = jit_malloc(AllocType::Device, sbt_size);
        cudaMalloc(&sbt_buffer_, sbt_size);
        cudaMemcpy(sbt_buffer_, sbt_host_buffer, sbt_size, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            throw std::runtime_error(
                std::string("CUDA error after SBT copy: ") +
                cudaGetErrorString(err));
        }
        // jit_memcpy(JitBackend::CUDA, sbt_buffer_, sbt_host_buffer, sbt_size);

        SbtRecord verify_record;
        cudaMemcpy(&verify_record,
                   (char *)sbt_buffer_ + sizeof(SbtRecord) * PG_PRIMARY_HIT,
                   sizeof(SbtRecord), cudaMemcpyDeviceToHost);
        cudaDeviceSynchronize();
        spdlog::info("SBT Verification:");
        spdlog::info("  PG_PRIMARY_HIT vertices: {} (expected: {})",
                     (void *)verify_record.data.vertices, d_vertices_static);
        spdlog::info("  PG_PRIMARY_HIT faces: {} (expected: {})",
                     (void *)verify_record.data.faces, d_faces_static);

        if (verify_record.data.vertices != (const float3 *)d_vertices_static ||
            verify_record.data.faces != (const uint3 *)d_faces_static)
        {
            throw std::runtime_error("SBT verification failed: pointer mismatch!");
        }

        // if (verify_record.data.vertices == (const float3 *)vertices_aos_buffer_.data() &&
        //     verify_record.data.faces == (const uint3 *)faces_aos_buffer_.data())
        // {
        //     spdlog::debug("  SBT data pointers: MATCH");
        // }
        // else
        // {
        //     spdlog::error("  SBT data pointers: MISMATCH - This is a problem!");
        // }
        // spdlog::debug("=== END SBT VERIFICATION ===");

        if (sbt_host_buffer)
            jit_free(sbt_host_buffer); // Free host memory immediately after copy

        uintptr_t sbt_base = reinterpret_cast<uintptr_t>(sbt_buffer_);

        sbt_.raygenRecord = 0;
        sbt_.missRecordBase = reinterpret_cast<CUdeviceptr>(sbt_base + sizeof(SbtRecord) * PG_PRIMARY_MISS);
        sbt_.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(sbt_base + sizeof(SbtRecord) * PG_PRIMARY_HIT);
        sbt_.exceptionRecord = 0;

        sbt_.missRecordStrideInBytes = sizeof(SbtRecord);
        sbt_.missRecordCount = 1;
        sbt_.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
        sbt_.hitgroupRecordCount = 1;
        sbt_.callablesRecordBase = 0;
        sbt_.callablesRecordStrideInBytes = 0;
        sbt_.callablesRecordCount = 0;

        shadow_sbt.raygenRecord = 0;
        shadow_sbt.missRecordBase = reinterpret_cast<CUdeviceptr>(sbt_base + sizeof(SbtRecord) * PG_SHADOW_MISS);
        shadow_sbt.hitgroupRecordBase = reinterpret_cast<CUdeviceptr>(sbt_base + sizeof(SbtRecord) * PG_SHADOW_ANYHIT);
        shadow_sbt.exceptionRecord = 0;

        shadow_sbt.missRecordStrideInBytes = sizeof(SbtRecord);
        shadow_sbt.missRecordCount = 1;
        shadow_sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
        shadow_sbt.hitgroupRecordCount = 1;
        shadow_sbt.callablesRecordBase = 0;
        shadow_sbt.callablesRecordStrideInBytes = 0;
        shadow_sbt.callablesRecordCount = 0;

        sbt_handle_ = jit_optix_configure_sbt(
            &sbt_, pipeline_handle_);
        // jit_var_inc_ref(sbt_handle_);

        shadow_sbt_handle_ = jit_optix_configure_sbt(
            &shadow_sbt, pipeline_handle_);
        // jit_var_inc_ref(shadow_sbt_handle_);

        // jit_var_dec_ref(sbt_handle_);
        // jit_var_dec_ref(shadow_sbt_handle_);

        // sbt_buffer_ = nullptr;

        spdlog::info("SBT configured with Drjit-core handles");
    }

    void OptixJitScene::cleanup()
    {
        if (is_cleaned_up_)
            return;
        spdlog::info("Starting cleanup...");

        cudaDeviceSynchronize();
        dr::sync_thread();
        jit_sync_thread();
        cudaDeviceSynchronize();

        if (pipeline_handle_ != 0)
        {
            // jit_var_dec_ref(pipeline_handle_);
            pipeline_handle_ = 0;
        }
        if (sbt_handle_ != 0)
        {
            // jit_var_dec_ref(sbt_handle_);
            sbt_handle_ = 0;
        }
        if (shadow_sbt_handle_ != 0)
        {
            // jit_var_dec_ref(shadow_sbt_handle_);
            shadow_sbt_handle_ = 0;
        }

        // 4. Destroy native OptiX objects
        typedef OptixResult (*OptixProgramGroupDestroyFn)(OptixProgramGroup);
        typedef OptixResult (*OptixModuleDestroyFn)(OptixModule);

        OptixProgramGroupDestroyFn optixProgramGroupDestroy =
            (OptixProgramGroupDestroyFn)jit_optix_lookup("optixProgramGroupDestroy");
        OptixModuleDestroyFn optixModuleDestroy =
            (OptixModuleDestroyFn)jit_optix_lookup("optixModuleDestroy");

        for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i)
        {
            if (program_groups_[i])
            {
                spdlog::info("Destroying program group {}", i);
                optixProgramGroupDestroy(program_groups_[i]);
                program_groups_[i] = nullptr;
            }
        }

        if (module_)
        {
            spdlog::info("Destroying module");
            optixModuleDestroy(module_);
            module_ = nullptr;
        }

        cudaDeviceSynchronize();

        spdlog::info("Step 3: Freeing SBT buffer");
        if (sbt_buffer_)
        {
            spdlog::info("Freeing sbt_buffer via cudaFree");
            cudaFree(sbt_buffer_);
            sbt_buffer_ = nullptr;
        }
        if (ias_buffer_)
        {
            spdlog::info("Freeing IAS buffer");
            cudaFree(ias_buffer_);
            ias_buffer_ = nullptr;
        }

        if (gas_buffer_)
        {
            spdlog::info("Freeing GAS buffer");
            cudaFree(gas_buffer_);
            gas_buffer_ = nullptr;
        }

        if (d_vertices_static)
        {
            spdlog::info("Freeing static vertices buffer");
            cudaFree(d_vertices_static);
            d_vertices_static = nullptr;
            cudaDeviceSynchronize();
        }

        if (d_faces_static)
        {
            spdlog::info("Freeing static faces buffer");
            cudaFree(d_faces_static);
            d_faces_static = nullptr;
            cudaDeviceSynchronize();
        }

        cudaDeviceSynchronize();

        // spdlog::info("Step 4: Clearing DrJit arrays");
        // // 1. Release all Dr.Jit variables and handles first
        // vertices_ = Vector3fP();
        // faces_ = Vector3uP();
        // face_material_ids_ = UInt32P();
        // vertices_aos_buffer_ = FloatP();
        // faces_aos_buffer_ = UInt32P();
        // materials_.absorption = Float();
        // materials_.scattering = Float();
        dr::sync_thread();
        jit_flush_malloc_cache();
        // jit_optix_context();

        // if (sbt_handle_ != 0)
        // {
        //     std::cout << "Releasing sbt_handle_: " << sbt_handle_ << std::endl;
        //     jit_var_dec_ref(sbt_handle_);
        //     sbt_handle_ = 0;
        // }

        // if (shadow_sbt_handle_ != 0)
        // {
        //     std::cout << "Releasing shadow_sbt_handle_: " << shadow_sbt_handle_ << std::endl;
        //     jit_var_dec_ref(shadow_sbt_handle_);
        //     shadow_sbt_handle_ = 0;
        // }

        // if (pipeline_handle_ != 0)
        // {
        //     std::cout << "Releasing pipeline_handle_: " << pipeline_handle_ << std::endl;
        //     jit_var_dec_ref(pipeline_handle_);
        //     pipeline_handle_ = 0;
        // }

        // if (gas_handle_)
        // {
        //     std::cout << "Releasing gas_handle_" << std::endl;
        //     jit_var_dec_ref(gas_handle_);
        //     gas_handle_ = 0;
        // }

        // if (ias_handle_)
        // {
        //     std::cout << "Releasing ias_handle_" << std::endl;
        //     jit_var_dec_ref(ias_handle_);
        //     ias_handle_ = 0;
        // }

        // 2. Sync to ensure Dr.Jit's garbage collector runs
        // dr::sync_thread();
        // jit_flush_malloc_cache();

        // 3. Free raw memory buffers allocated via jit_malloc
        // if (sbt_buffer_)
        // {
        //     spdlog::info("Freeing sbt_buffer: {}", sbt_buffer_);
        //     jit_free(sbt_buffer_);
        //     sbt_buffer_ = nullptr;
        // }
        // if (ias_buffer_)
        // {
        //     spdlog::info("Freeing ias_buffer: {}", ias_buffer_);
        //     jit_free(ias_buffer_);
        //     ias_buffer_ = nullptr;
        // }
        // if (gas_buffer_)
        // {
        //     spdlog::info("Freeing gas_buffer: {}", gas_buffer_);
        //     jit_free(gas_buffer_);
        //     gas_buffer_ = nullptr;
        // }

        // dr::sync_thread();
        jit_flush_malloc_cache();

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            spdlog::error("CUDA error during cleanup: {}", cudaGetErrorString(err));
        }

        is_cleaned_up_ = true;

        spdlog::info("Cleanup completed successfully");
    }

    Hit OptixJitScene::trace(const Ray<Vector3f> &ray)
    {
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess)
        {
            spdlog::error("CUDA error BEFORE trace: {}", cudaGetErrorString(err));
            return Hit();
        }

        size_t n_rays = dr::width(ray.o);

        if (ias_handle_ == 0)
        {
            throw std::runtime_error("IAS handle is invalid (0)");
        }
        if (!d_vertices_static)
        {
            throw std::runtime_error("Static vertices buffer is null");
        }
        if (!d_faces_static)
        {
            throw std::runtime_error("Static faces buffer is null");
        }

        static bool first_trace = true;
        if (first_trace)
        {
            spdlog::debug("=== TRACE DIAGNOSTIC ===");
            spdlog::debug("Number of rays: {}", n_rays);
            spdlog::debug("IAS handle for trace: {}", ias_handle_);
            spdlog::debug("Pipeline handle: {}", pipeline_handle_);
            spdlog::debug("SBT handle: {}", sbt_handle_);
        }

        // // use drjit-core for ray-trace
        Float ox = ray.o.x(), oy = ray.o.y(), oz = ray.o.z();
        Float dx = ray.d.x(), dy = ray.d.y(), dz = ray.d.z();
        // Float mint = 0.001f, maxt = ray.maxt, time = 0.0f;

        // UInt64 handle = dr::opaque<UInt64>(ias_handle_);
        // UInt32 ray_mask(255), ray_flags(0), sbt_offset(0), sbt_stride(1), miss_sbt_index(0);

        // // Initilize the payloads
        // UInt32 payload_0(0), payload_1(0), payload_2(0), payload_3(0), payload_4(0);
        // Mask mask = true;
        Mask mask = dr::full<Mask>(true, n_rays);

        Float mint = dr::full<Float>(0.001f, n_rays);
        Float maxt = dr::full<Float>(1e16f, n_rays);

        Float time = dr::zeros<Float>(n_rays);

        // UInt64 handle = dr::opaque<UInt64>(ias_handle_);
        uint64_t ias_handle_value = ias_handle_;
        UInt64 handle = UInt64(ias_handle_value);
        // UInt64 handle = dr::load<UInt64>(&ias_handle_);

        UInt32 ray_mask = dr::full<UInt32>(255, n_rays);
        UInt32 ray_flags = dr::zeros<UInt32>(n_rays);
        UInt32 sbt_offset = dr::zeros<UInt32>(n_rays);
        UInt32 sbt_stride = dr::full<UInt32>(1, n_rays);
        UInt32 miss_sbt_index = dr::zeros<UInt32>(n_rays);

        UInt32 payload_0 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_1 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_2 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_3 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_4 = dr::zeros<UInt32>(n_rays);

        // Construct Drjit-core ray trace arrays
        uint32_t trace_args[] = {
            handle.index(),
            ox.index(), oy.index(), oz.index(),
            dx.index(), dy.index(), dz.index(),
            mint.index(), maxt.index(), time.index(),
            ray_mask.index(), ray_flags.index(),
            sbt_offset.index(), sbt_stride.index(),
            miss_sbt_index.index(),
            payload_0.index(), payload_1.index(), payload_2.index(),
            payload_3.index(), payload_4.index()
            // t_hit.index(), prim_id.index(),
            // normal_x.index(), normal_y.index(), normal_z.index()
        };

        // Apply drjit-core API
        jit_optix_ray_trace(
            sizeof(trace_args) / sizeof(uint32_t), // n_args
            trace_args,                            // args
            0,                                     // n_hit_object_field
            nullptr,                               // hit_object_fields
            nullptr,                               // hit_object_out
            false,                                 // reorder
            0,                                     // reorder_hint
            0,                                     // reorder_hint_num_bits
            true,                                  // invoke
            mask.index(),                          // mask
            pipeline_handle_,                      // pipeline
            sbt_handle_                            // sbt
        );

        if (first_trace)
        {
            // DIAGNOSTIC: Check returned payload values BEFORE stealing
            spdlog::debug("=== DETAILED TRACE DIAGNOSTIC ===");

            // 1. Check trace_args changes
            spdlog::debug("Trace args after ray trace:");
            spdlog::debug("  arg[15] (payload_0): {}", trace_args[15]);
            spdlog::debug("  arg[16] (payload_1): {}", trace_args[16]);

            // 2. Check the trace_args via temp variable
            UInt32 temp_p0 = UInt32::borrow(trace_args[15]);
            UInt32 temp_p1 = UInt32::borrow(trace_args[16]);

            dr::eval(temp_p0, temp_p1);
            dr::sync_thread();

            spdlog::debug("Payload values before steal:");
            spdlog::debug("  payload_0[0]: {}", temp_p0[0]);
            spdlog::debug("  payload_1[0]: {}", temp_p1[0]);

            // 3. Check more rays
            spdlog::debug("First 5 payload_0 values: ");
            for (int i = 0; i < 5; i++)
            {
                spdlog::debug("  payload_0[{}]: {}", i, temp_p0[i]);
            }

            // 4. Gather non-zero vector
            Mask non_zero_mask = temp_p0 != 0u;
            UInt32 non_zero_count = dr::sum(UInt32(non_zero_mask));
            dr::eval(non_zero_count);
            dr::sync_thread();
            spdlog::debug("Number of non-zero payloads: {} / {}", (uint32_t)non_zero_count[0], n_rays);

            spdlog::debug("=== END DETAILED DIAGNOSTIC ===");
        }

        // Recover from trace_args
        Hit hit;
        hit.t = dr::reinterpret_array<Float>(UInt32::steal(trace_args[15]));
        hit.prim_id = UInt32::steal(trace_args[16]);
        hit.normal = Vector3f(
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[17])),
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[18])),
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[19])));

        if (first_trace)
        {
            // DIAGNOSTIC: Evaluate and check first hit
            dr::eval(hit.t, hit.prim_id, hit.normal);
            dr::sync_thread();
            spdlog::debug("After stealing - first hit.t: {}", hit.t[0]);
            spdlog::debug("After stealing - first hit.prim_id: {}", hit.prim_id[0]);
            spdlog::debug("After stealing - first hit.normal: ({}, {}, {})",
                          hit.normal.x()[0], hit.normal.y()[0], hit.normal.z()[0]);
            spdlog::debug("=== END TRACE DIAGNOSTIC ===");
            first_trace = false;
        }

        return hit;
    }


    Hit OptixJitScene::trace_fast(const Ray<Vector3f> &ray)
    {
        size_t n_rays = dr::width(ray.o);
        Float ox = ray.o.x(), oy = ray.o.y(), oz = ray.o.z();
        Float dx = ray.d.x(), dy = ray.d.y(), dz = ray.d.z();
        Mask mask = dr::full<Mask>(true, n_rays);
        Float mint = dr::full<Float>(0.001f, n_rays);
        Float maxt = dr::full<Float>(1e16f, n_rays);
        Float time = dr::zeros<Float>(n_rays);
        uint64_t ias_handle_value = ias_handle_;
        UInt64 handle = UInt64(ias_handle_value);
        UInt32 ray_mask = dr::full<UInt32>(255, n_rays);
        UInt32 ray_flags = dr::zeros<UInt32>(n_rays);
        UInt32 sbt_offset = dr::zeros<UInt32>(n_rays);
        UInt32 sbt_stride = dr::full<UInt32>(1, n_rays);
        UInt32 miss_sbt_index = dr::zeros<UInt32>(n_rays);
        UInt32 payload_0 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_1 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_2 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_3 = dr::zeros<UInt32>(n_rays);
        UInt32 payload_4 = dr::zeros<UInt32>(n_rays);
        uint32_t trace_args[] = {
            handle.index(),
            ox.index(), oy.index(), oz.index(),
            dx.index(), dy.index(), dz.index(),
            mint.index(), maxt.index(), time.index(),
            ray_mask.index(), ray_flags.index(),
            sbt_offset.index(), sbt_stride.index(),
            miss_sbt_index.index(),
            payload_0.index(), payload_1.index(), payload_2.index(),
            payload_3.index(), payload_4.index()};
        jit_optix_ray_trace(sizeof(trace_args) / sizeof(uint32_t), trace_args, 0, nullptr, nullptr,
                            false, 0, 0, true, mask.index(), pipeline_handle_, sbt_handle_);
        Hit hit;
        hit.t = dr::reinterpret_array<Float>(UInt32::steal(trace_args[15]));
        hit.prim_id = UInt32::steal(trace_args[16]);
        hit.normal = Vector3f(
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[17])),
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[18])),
            dr::reinterpret_array<Float>(UInt32::steal(trace_args[19])));
        return hit;
    }

    Mask OptixJitScene::trace_any(const Ray<Vector3f> &ray)
    {
        size_t n_rays = dr::width(ray.o);

        Float ox = ray.o.x(), oy = ray.o.y(), oz = ray.o.z();
        Float dx = ray.d.x(), dy = ray.d.y(), dz = ray.d.z();
        Float mint = 0.001f, maxt = ray.maxt, time = 0.0f;

        // UInt64 handle = dr::opaque<UInt64>(ias_handle_);
        // UInt64 handle = dr::load<UInt64>(&ias_handle_);
        uint64_t ias_handle_value = ias_handle_;
        UInt64 handle = UInt64(ias_handle_value);
        // UInt32 ray_mask(255), ray_flags(OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT);
        UInt32 ray_mask(255);
        UInt32 ray_flags(static_cast<uint32_t>(OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT));

        UInt32 sbt_offset(0), sbt_stride(1), miss_sbt_index(0);
        UInt32 payload_0(0);
        Mask mask = true;

        uint32_t trace_args[] = {
            handle.index(),
            ox.index(), oy.index(), oz.index(),
            dx.index(), dy.index(), dz.index(),
            mint.index(), maxt.index(), time.index(),
            ray_mask.index(), ray_flags.index(),
            sbt_offset.index(), sbt_stride.index(),
            miss_sbt_index.index(),
            payload_0.index()};

        // Apply drjit-core API
        jit_optix_ray_trace(
            sizeof(trace_args) / sizeof(uint32_t), // n_args
            trace_args,                            // args
            0,                                     // n_hit_object_field
            nullptr,                               // hit_object_fields
            nullptr,                               // hit_object_out
            false,                                 // reorder
            0,                                     // reorder_hint
            0,                                     // reorder_hint_num_bits
            true,                                  // invoke
            mask.index(),                          // mask
            pipeline_handle_,                      // pipeline
            shadow_sbt_handle_                     // sbt
        );

        UInt32 occluded = UInt32::steal(trace_args[15]);
        return occluded != 0;
    }

}
