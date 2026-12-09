#pragma once

#include <drjit/autodiff.h>
#include <drjit/tensor.h>
#include <drjit/python.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
// #include <optix.h>
#include <vector_types.h>

namespace nb = nanobind;
namespace dr = drjit;

namespace art
{
    // Forward declarations
    template <typename Vector3f>
    struct Ray;
    struct Hit;

    // Use differentiable types as primary types
    using Float = dr::DiffArray<JitBackend::CUDA, float>;
    using UInt32 = dr::DiffArray<JitBackend::CUDA, uint32_t>;
    using UInt64 = dr::DiffArray<JitBackend::CUDA, uint64_t>;

    using FloatD = dr::DiffArray<JitBackend::CUDA, float>;
    using UInt32D = dr::DiffArray<JitBackend::CUDA, uint32_t>;

    // Non-differentiable types for OptiX interaction
    using FloatP = dr::CUDAArray<float>;
    using UInt32P = dr::CUDAArray<uint32_t>;
    using MaskP = dr::mask_t<FloatP>;

    using Vector3fD = dr::Array<FloatD, 3>;
    using Mask = dr::mask_t<Float>;

    // vector and matrix types
    using Vector2f = dr::Array<Float, 2>;
    using Vector3f = dr::Array<Float, 3>;
    using Vector4f = dr::Array<Float, 4>;
    using Vector2u = dr::Array<UInt32, 2>;
    using Vector3u = dr::Array<UInt32, 3>;
    using Matrix4f = dr::Matrix<Float, 4>;

    // non-differentiable vector and matrix types
    using Vector2fP = dr::Array<FloatP, 2>;
    using Vector3fP = dr::Array<FloatP, 3>;
    using Vector4fP = dr::Array<FloatP, 4>;
    using Vector3uP = dr::Array<UInt32P, 3>;
    using Matrix4fP = dr::Matrix<FloatP, 4>;

    // Ray and Hit types
    using Ray3f = art::Ray<Vector3f>;
    using Ray3fP = art::Ray<Vector3fP>;

    // Forward declaration for the main tracing function
    dr::Array<float> trace_paths(const nb::dict &scene_config);
}