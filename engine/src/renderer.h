#pragma once

#include "scene_jit.h"
#include <art/core.h>
#include <art/ray.h>
#include <memory>
#include "shaders/device_types.h"

namespace art
{

    class OptixJitScene;

    // struct PathSegment
    // {
    //     Vector3fP start;
    //     Vector3fP end;
    //     FloatP energy;
    //     UInt32P bounce_idx;
    // };

    struct PathSegment
    {
        float start[3];
        float end[3];
        float energy;
        uint32_t bounce_idx;
    };

    /**
     * @brief The core differentiable rendering engine.
     *
     * This class contains the main ray tracing loop, implemented entirely with the
     * Dr.Jit C++ API to ensure end-to-end differentiability. It takes an already
     * built OptixScene and performs the simulation.
     */
    class Renderer
    {
    public:
        Renderer(std::shared_ptr<OptixJitScene> scene, const nb::dict &config);
        Renderer(const nb::dict &config);

        /// Render and return the impulse response as a NumPy array.
        nb::dict render(const nb::dict &sources, const nb::dict &listeners);

        /// Render and return the impulse response as a Dr.Jit array.
        ///
        /// Copying the response into NumPy severs it from the autodiff graph that
        /// produced it. This variant hands back the live array instead, so a loss built
        /// on it can be propagated to whatever gradient-enabled inputs the scene holds.
        nb::dict render_ad(const nb::dict &sources, const nb::dict &listeners);

        /// All octave bands in one trace (differentiable-scattering estimator, no host
        /// syncs per bounce, face-forward normals). absorption/scattering are
        /// [num_bands * num_materials] (band-major); returns [num_bands, L, T].
        nb::dict render_bands(const nb::dict &sources, const nb::dict &listeners,
                              nb::ndarray<float, nb::ndim<1>, nb::c_contig> absorption,
                              nb::ndarray<float, nb::ndim<1>, nb::c_contig> scattering,
                              uint32_t num_bands);

    private:
        /// Outcome of one simulation, before it is converted for a particular caller.
        struct RenderOutput
        {
            Float ir; ///< Flat, laid out as num_listeners consecutive blocks of ir_size.
            size_t num_listeners = 0;
            size_t ir_size = 0;
            nb::dict path_info;
            bool has_path_info = false;
        };

        RenderOutput render_impl(const nb::dict &sources, const nb::dict &listeners);

        nb::dict config_;
        std::shared_ptr<OptixJitScene> scene_;
        uint32_t num_rays_ = 0;
        uint32_t max_bounces_ = 0;
        float sound_speed_ = 343.f;
        float ir_duration_ = 1.f;
        uint32_t ir_samplerate_ = 44100;
        bool use_russian_roulette_ = true;
        bool differentiable_scattering_ = false;
        float scattering_proposal_ = 0.5f;

        bool enable_path_record_ = false;
        uint32_t max_paths_record_ = 100;
        bool hemisphere_sampling_ = false;
    };

} // namespace art
