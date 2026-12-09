
#include <drjit/tensor.h>
#include <drjit/random.h>
#include <drjit/transform.h>
#include <drjit/math.h>
#include <drjit/matrix.h>
#include <cuda_runtime.h>
#include "device_types.h"
#include <memory>
#include <nanobind/ndarray.h>
#include <tuple>
#include <iostream>
#include <drjit-core/jit.h>
#include <vector>
#include <spdlog/spdlog.h>
#include "progress_manager.h"

#ifdef USING_DRJIT_CORE_OPTIX
#define OptixScene OptixJitScene
#endif

#include "renderer.h"
namespace art
{

    // Helper function to create a local coordinate system from a normal vector.
    // This is a robust implementation based on the one in the Dr.Jit library.
    std::pair<Vector3f, Vector3f> coordinate_system(const Vector3f &n)
    {
        Vector3f s, t;
        Float z = n.z();

        Float sign = dr::select(z >= 0.f, 1.f, -1.f);
        Float a = -1.f / (1.f + dr::abs(z));
        Float b = n.x() * n.y() * a;

        s = Vector3f(1.f + n.x() * n.x() * a, b, -n.x() * sign);
        t = Vector3f(b, 1.f + n.y() * n.y() * a, -n.y() * sign);

        return {s, t};
    }

    // A simple vector reflection function using Dr.Jit types
    // TODO: Validate reflection mode
    DRJIT_INLINE Vector3f reflect(const Vector3f &i, const Vector3f &n)
    {
        return i - 2.f * dr::dot(i, n) * n;
    }

    Renderer::Renderer(std::shared_ptr<OptixJitScene> scene, const nb::dict &config) : scene_(std::move(scene)), config_(config)
    {

        num_rays_ = nb::cast<uint32_t>(config["num_rays"]);

        max_bounces_ = nb::cast<uint32_t>(config["max_bounces"]);
        sound_speed_ = nb::cast<float>(config["sound_speed"]);
        ir_duration_ = nb::cast<float>(config["ir_duration"]);
        ir_samplerate_ = nb::cast<uint32_t>(config["ir_samplerate"]);

        spdlog::info("num_rays: {}", num_rays_);
        spdlog::info("max_bounces: {}", max_bounces_);
        spdlog::info("ir_durations: {}", ir_duration_);
        spdlog::info("ir_samplerate: {}", ir_samplerate_);
        if (config.contains("hemisphere_sampling"))
        {
            hemisphere_sampling_ = nb::cast<bool>(config["hemisphere_sampling"]);
        }
        if (config.contains("use_russian_roulette"))
        {
            use_russian_roulette_ = nb::cast<bool>(config["use_russian_roulette"]);
        }
        if (config.contains("differentiable_scattering"))
        {
            differentiable_scattering_ =
                nb::cast<bool>(config["differentiable_scattering"]);
        }
        if (config.contains("scattering_proposal"))
        {
            scattering_proposal_ = nb::cast<float>(config["scattering_proposal"]);
        }
        if (!(scattering_proposal_ > 0.f && scattering_proposal_ < 1.f))
        {
            throw std::runtime_error(
                "scattering_proposal must be strictly between 0 and 1.");
        }

        if (config.contains("enable_path_recording"))
        {
            enable_path_record_ = nb::cast<bool>(config["enable_path_recording"]);
        }

        if (config.contains("max_paths_recording"))
        {
            spdlog::info("Max paths recording set to: {}",
                         nb::cast<uint32_t>(config["max_paths_recording"]));
            max_paths_record_ = nb::cast<uint32_t>(config["max_paths_recording"]);
        }

        if (enable_path_record_)
        {
            spdlog::info("Path Recording enabled. Will record up to {} paths.", max_paths_record_);
        }
    }

    Renderer::Renderer(const nb::dict &config) : config_(config)
    {
        scene_ = std::make_shared<OptixJitScene>(
            nb::cast<nb::dict>(config_["geometry"]),
            nb::cast<nb::dict>(config_["materials"]));
        num_rays_ = nb::cast<uint32_t>(config["num_rays"]);
        max_bounces_ = nb::cast<uint32_t>(config["max_bounces"]);
        sound_speed_ = nb::cast<float>(config["sound_speed"]);
        ir_duration_ = nb::cast<float>(config["ir_duration"]);
        ir_samplerate_ = nb::cast<uint32_t>(config["ir_samplerate"]);

        spdlog::info("num_rays: {}", num_rays_);
        spdlog::info("max_bounces: {}", max_bounces_);
        spdlog::info("ir_durations: {}", ir_duration_);
        spdlog::info("ir_samplerate: {}", ir_samplerate_);

        if (config.contains("hemisphere_sampling"))
        {
            hemisphere_sampling_ = nb::cast<bool>(config["hemisphere_sampling"]);
        }

        if (config.contains("use_russian_roulette"))
        {
            use_russian_roulette_ = nb::cast<bool>(config["use_russian_roulette"]);
        }
        if (config.contains("differentiable_scattering"))
        {
            differentiable_scattering_ =
                nb::cast<bool>(config["differentiable_scattering"]);
        }
        if (config.contains("scattering_proposal"))
        {
            scattering_proposal_ = nb::cast<float>(config["scattering_proposal"]);
        }
        if (!(scattering_proposal_ > 0.f && scattering_proposal_ < 1.f))
        {
            throw std::runtime_error(
                "scattering_proposal must be strictly between 0 and 1.");
        }

        if (config.contains("enable_path_recording"))
        {
            enable_path_record_ = nb::cast<bool>(config["enable_path_recording"]);
        }

        if (config.contains("max_paths_recording"))
        {
            spdlog::info("Max paths recording set to: {}",
                         nb::cast<uint32_t>(config["max_paths_recording"]));
            max_paths_record_ = nb::cast<uint32_t>(config["max_paths_recording"]);
        }

        if (enable_path_record_)
        {
            spdlog::info("Path Recording enabled. Will record up to {} paths.", max_paths_record_);
        }
    }

    Renderer::RenderOutput Renderer::render_impl(const nb::dict &sources, const nb::dict &listeners)
    {
        if (!scene_ || scene_->pipeline_handle() == 0)
            throw std::runtime_error("render(): the scene pipeline is invalid.");

        // Gradient tracking is the caller's decision: it is switched on by handing the
        // scene a gradient-enabled material array, not by the renderer itself.

        spdlog::info("Scene diagnostics:");
        spdlog::info("  Number of vertices: {}", dr::width(scene_->vertices().x()));
        spdlog::info("  Number of faces: {}", dr::width(scene_->faces().x()));
        spdlog::info("  Number of materials: {}", dr::width(scene_->materials().absorption));

        // 2. Dr.Jit Type Aliases (now using differentiable versions from core.h)
        using PCG32 = dr::PCG32<UInt32>;

        // 3. Parse sources and listeners
        spdlog::info("Parsing sources and listeners");
        auto py_source_pos = nb::cast<nb::ndarray<>>(sources["position"]);
        if (py_source_pos.ndim() != 1 || py_source_pos.shape(0) != 3)
        {
            throw std::runtime_error("Source position must be a 1D array with 3 elements");
        }
        // Load as regular float pointer, then construct Vector3f
        const float *pos_data = static_cast<const float *>(py_source_pos.data());

        spdlog::info("Source position from Python: ({}, {}, {})", pos_data[0], pos_data[1], pos_data[2]);

        Vector3f source_pos(pos_data[0], pos_data[1], pos_data[2]);

        // spdlog::info("Source pos: ({}, {}, {})", source_pos.x(), source_pos.y(), source_pos.z());
        spdlog::info("Source pos: ({}, {}, {})",
                     (float)source_pos.x()[0],
                     (float)source_pos.y()[0],
                     (float)source_pos.z()[0]);

        auto py_source_dir = nb::cast<nb::ndarray<>>(sources["direction"]);
        if (py_source_dir.ndim() != 1 || py_source_dir.shape(0) != 3)
        {
            throw std::runtime_error("Source direction must be a 1D array with 3 elements");
        }
        const float *dir_data = static_cast<const float *>(py_source_dir.data());
        Vector3f source_dir = dr::normalize(Vector3f(dir_data[0], dir_data[1], dir_data[2]));

        auto py_listener_pos = nb::cast<nb::ndarray<float, nb::shape<-1, 3>, nb::c_contig>>(listeners["position"]);
        size_t num_listeners = py_listener_pos.shape(0);

        const float *cpu_listener_ptr = static_cast<const float *>(py_listener_pos.data());

        // Dr.Jit cannot load directly into a Vector3fP. We must load into a flat array
        // and then gather the components.
        FloatP listener_pos_flat = dr::load<FloatP>(py_listener_pos.data(), num_listeners * 3);
        Vector3fP listener_pos;
        UInt32P listener_idx_p = dr::arange<UInt32P>(num_listeners);
        listener_pos.x() = dr::gather<FloatP>(listener_pos_flat, listener_idx_p * 3 + 0, true);
        listener_pos.y() = dr::gather<FloatP>(listener_pos_flat, listener_idx_p * 3 + 1, true);
        listener_pos.z() = dr::gather<FloatP>(listener_pos_flat, listener_idx_p * 3 + 2, true);

        // 4. Initialize Impulse Response (IR) buffer
        // This MUST be a differentiable array to accumulate gradients.
        size_t ir_size = (size_t)(ir_duration_ * ir_samplerate_);
        Float ir = dr::zeros<Float>(ir_size * num_listeners);

        // 5. Initialize Rays with directional source
        PCG32 rng;
        rng.seed(dr::arange<UInt32>(num_rays_));
        auto [t, s] = coordinate_system(source_dir);
        auto n = source_dir;
        auto transform = dr::transpose(dr::Matrix<Float, 3>(t, s, n));

        Ray3f ray;

        if (hemisphere_sampling_)
        {
            // Sample a cosine-weighted hemisphere
            Vector2f sample = rng.next_float<Vector2f>();
            Float r = dr::sqrt(sample.x());
            Float phi = 2.f * dr::Pi<Float> * sample.y();
            auto [sin_phi, cos_phi] = dr::sincos(phi);
            Vector3f local_dir(r * cos_phi, r * sin_phi, dr::sqrt(1.f - sample.x()));
            ray.d = dr::normalize(transform * local_dir);
        }
        else
        {
            // sample uniform sphere
            Vector2f sample = rng.next_float<Vector2f>();
            Float z = 1.f - 2.f * sample.x(); // z ∈ [-1, 1]
            Float r = dr::sqrt(dr::maximum(0.f, 1.f - z * z));
            Float phi = 2.f * dr::Pi<Float> * sample.y();
            auto [sin_phi, cos_phi] = dr::sincos(phi);

            // ray.o = source_pos;
            // ray.o.x() = dr::repeat(source_pos.x(), num_rays_);
            // ray.o.y() = dr::repeat(source_pos.y(), num_rays_);
            // ray.o.z() = dr::repeat(source_pos.z(), num_rays_);
            ray.d = dr::normalize(Vector3f(
                r * cos_phi,
                r * sin_phi,
                z));
        }

        ray.o = Vector3f(
            dr::repeat(source_pos.x(), num_rays_),
            dr::repeat(source_pos.y(), num_rays_),
            dr::repeat(source_pos.z(), num_rays_));

        dr::eval(ray.o, ray.d);

        Float time = dr::zeros<Float>(num_rays_);
        // The source power is split across the rays that carry it, so the impulse
        // response describes the room rather than the ray budget used to sample it.
        const float initial_ray_energy = 1.f / (float) num_rays_;
        Float energy = dr::full<Float>(initial_ray_energy, num_rays_);
        Mask active = dr::full<Mask>(true, num_rays_);

        // Allocate a device buffer for OptiX payloads for the main ray tracing.
        // The payload consists of: {t_hit, primitive_id, normal.x, normal.y, normal.z}
        // We use a UInt32 buffer which can be reinterpreted as float or uint32.
        constexpr size_t payload_size_dwords = 5;
        UInt32P payload_buffer = dr::empty<UInt32P>(num_rays_ * payload_size_dwords);
        FloatP payload_buffer_f = dr::reinterpret_array<FloatP>(payload_buffer);

        // new: record the path
        std::vector<PathSegment> all_path_segments;

        // record how many segments per path
        std::vector<uint32_t> path_segment_counts;

        // compute the rays to be recorded
        std::vector<uint32_t> rays_to_record;

        if (enable_path_record_)
        {
            uint32_t num_to_record = std::min(max_paths_record_, num_rays_);
            // compute the sampling stride
            uint32_t stride = std::max(1u, (num_rays_ + num_to_record - 1) / num_to_record);

            // fill the computed index
            for (auto i = 0; i < num_rays_ && rays_to_record.size() < num_to_record; i += stride)
            {
                rays_to_record.push_back(i);
            }

            // size_t estimated_segements = rays_to_record.size() * max_bounces_;
            size_t estimated_segements = rays_to_record.size() * max_bounces_ * (1 + num_listeners);
            ; // +1 for listener segment
            all_path_segments.reserve(estimated_segements);

            path_segment_counts.resize(rays_to_record.size(), 0);

            spdlog::info("Recording {} paths with stride = {}", rays_to_record.size(), stride);
            spdlog::info("Allocated space for #{} segments with stride = {}", estimated_segements, stride);
        }

        // add direct sound
        if (num_listeners > 0)
        {
            spdlog::info("Computing Direct Sound...");

            // 1. Calculate vector from Source to Listeners
            // source_pos is Vector3f (single), listener_pos is Vector3fP (array)
            Vector3f p_to_l = listener_pos - source_pos;
            Float dist_sq = dr::squared_norm(p_to_l);
            Float dist = dr::sqrt(dist_sq);
            Vector3f dir = p_to_l / dist;

            // 2. Trace visibility (Source -> Listener)
            // We use source_pos broadcasted to match the number of listeners
            Vector3f batch_source_pos;
            batch_source_pos.x() = dr::zeros<Float>(num_listeners) + source_pos.x();
            batch_source_pos.y() = dr::zeros<Float>(num_listeners) + source_pos.y();
            batch_source_pos.z() = dr::zeros<Float>(num_listeners) + source_pos.z();

            // Create ray with maxt = distance
            Ray<Vector3f> direct_ray(batch_source_pos, dir, dist * 0.999f);
            Mask is_occluded = scene_->trace_any(direct_ray);

            // 3. Calculate Energy: intensity of an isotropic point source, P / (4 pi r^2)
            Float direct_energy =
                1.f / (4.f * dr::Pi<Float> * dr::maximum(1e-3f, dist_sq));

            // 4. Calculate Time Bin
            Float direct_time = dist / sound_speed_;
            UInt32 time_bin = UInt32(dr::floor(direct_time * ir_samplerate_));

            Mask valid = (!is_occluded) && (time_bin < ir_size);

            // 5. Accumulate to IR
            UInt32 listener_indices = dr::arange<UInt32>(num_listeners);
            UInt32 ir_idx = listener_indices * (uint32_t)ir_size + time_bin;

            dr::scatter_add(ir, direct_energy, ir_idx, valid);
        }

        // 6. The main render loop
        ProgressManager progress("Rendering", max_bounces_);
        for (int depth = 0; depth < max_bounces_; ++depth)
        {

            // std::cout << "Bounce " << depth + 1 << "/" << max_bounces_ << std::endl;
            progress.update(1, fmt::format("Bounce {}/{}", depth + 1, max_bounces_));
            // Intersect rays with the scene
            Hit hit = scene_->trace(ray);
            Mask hit_mask = (hit.t < ray.maxt) & (hit.prim_id != 0xFFFFFFFFu);
            // Mask hit_mask = (hit.prim_id != 0xFFFFFFFFu);
            active &= hit_mask;

            // Update ray properties on hit
            Vector3f hit_point = ray.o + ray.d * hit.t;

            if (depth == 0)
            {
                dr::eval(hit.t, hit_point);
                dr::sync_thread();

                UInt32 hit_count = dr::sum(UInt32(hit_mask));
                spdlog::debug("Rays that hit: {} / {}", (uint32_t)hit_count[0], num_rays_);
                spdlog::debug("  First hit.t: {}", hit.t[0]);
                spdlog::debug("  First hit_mask: {}", (hit_mask[0] ? "true" : "false"));
                spdlog::debug("  First ray.maxt: {}", ray.maxt[0]);
                spdlog::debug("  First hit_point: ({}, {}, {})", hit_point.x()[0], hit_point.y()[0], hit_point.z()[0]);
                spdlog::debug("  First hit.prim_id: {}", hit.prim_id[0]);
                spdlog::debug("  First hit.normal: ({}, {}, {})", hit.normal.x()[0], hit.normal.y()[0], hit.normal.z()[0]);
            }

            time += hit.t / sound_speed_;

            // UInt32 material_id = dr::gather<UInt32>(
            //     UInt32(scene_->face_material_ids()),
            //     dr::select(active, hit.prim_id, UInt32(0)),
            //     // dr::select(hit_mask, hit.prim_id, UInt32(0)),
            //     active);

            // auto materials = scene_->materials();
            // Float absorption = dr::gather<Float>(
            //     materials.absorption,
            //     material_id,
            //     active);

            // Float scattering = dr::gather<Float>(
            //     materials.scattering,
            //     material_id,
            //     active);
            UInt32 safe_prim_id = dr::select(active, hit.prim_id, UInt32(0));

            UInt32 material_id = dr::gather<UInt32>(
                UInt32(scene_->face_material_ids()),
                safe_prim_id,
                active);

            auto materials = scene_->materials();

            UInt32 safe_material_id = dr::select(active, material_id, UInt32(0));

            Float absorption = dr::gather<Float>(
                materials.absorption,
                safe_material_id,
                active);

            Float scattering = dr::gather<Float>(
                materials.scattering,
                safe_material_id,
                active);

            // // Material interaction
            // UInt32P prim_ids_p = UInt32P::borrow(dr::detach(hit.prim_id).index());
            // // MaskP detached_active = dr::load<MaskP>(dr::detach(active).data(), dr::width(active));
            // // UInt32 active_uint = UInt32(active);                         // Mask -> UInt32
            // // UInt32 active_detached = dr::detach(active_uint);            // remove gradiants
            // // UInt32P active_p = UInt32P::borrow(active_detached.index()); // transform to normal types
            // // MaskP detached_active = active_p != 0;

            // MaskP detached_active = MaskP::borrow(dr::detach(active).index());
            // UInt32P material_ids_p = dr::gather<UInt32P>(scene_->face_material_ids(), prim_ids_p, detached_active);
            // UInt32 material_ids = UInt32(material_ids_p);

            // auto materials = scene_->materials();
            // Float absorption = dr::gather<Float>(materials.absorption, material_ids, detached_active);
            // auto scattering = dr::gather<Float>(materials.scattering, material_ids, detached_active);

            energy *= (1.f - absorption);

            // Get hit normals (convert from plain to differentiable)
            Vector3f hit_normals = hit.normal;

            // Create a local coordinate system around the normal
            Vector3f s, t;
            std::tie(s, t) = coordinate_system(hit_normals);

            // Generate new ray direction (simple diffuse reflection for now)
            // TODO: diffuse reflection
            Vector2f sample2 = rng.next_float<Vector2f>();
            Float r_hemi = dr::sqrt(sample2.x());
            Float phi_hemi = 2.f * dr::Pi<Float> * sample2.y();
            Vector3f diffuse_dir(r_hemi * dr::cos(phi_hemi), r_hemi * dr::sin(phi_hemi), dr::sqrt(1.f - sample2.x()));
            diffuse_dir = s * diffuse_dir.x() + t * diffuse_dir.y() + hit_normals * diffuse_dir.z();

            // Choose between the diffuse and specular lobes.
            //
            // The ordinary estimator samples the physical Bernoulli(scattering)
            // distribution. Its comparison has zero pathwise derivative with respect
            // to scattering. The differentiable estimator instead samples from a
            // parameter-independent proposal q and carries p/q as path throughput.
            // Its expectation is unchanged, while scattering now appears in smooth
            // arithmetic that autodiff can follow. The weight is applied after the
            // current listener connection because it belongs to the continuation ray.
            Float r = rng.next_float<Float>();
            Mask scatter_mask;
            Float scattering_weight = 1.f;
            if (differentiable_scattering_)
            {
                const Float proposal = scattering_proposal_;
                scatter_mask = r < proposal;
                scattering_weight = dr::select(
                    scatter_mask,
                    scattering / proposal,
                    (1.f - scattering) / (1.f - proposal));
            }
            else
            {
                scatter_mask = r < scattering;
            }

            // Specular reflection
            Vector3f specular_dir = reflect(ray.d, hit_normals);

            ray.d = dr::select(scatter_mask, diffuse_dir, specular_dir);

            uint32_t *active_cpu = new uint32_t[active.size()];
            dr::store(active_cpu, UInt32(active));

            // update the record
            if (enable_path_record_)
            {
                dr::eval(ray.o, hit_point, energy, active);
                dr::sync_thread();

                // std::cout << "  Recording path segments for bounce " << (depth + 1) << "..." << std::endl;
                // std::cout << "rays_to_record size: " << rays_to_record.size() << std::endl;
                // std::cout << "active size: " << dr::compress(active).size() << std::endl;

                std::vector<uint32_t> active_record_rays;
                std::vector<size_t> active_record_path_idx;

                for (size_t path_idx = 0; path_idx < rays_to_record.size(); ++path_idx)
                {
                    uint32_t ray_idx = rays_to_record[path_idx];
                    if (active_cpu[ray_idx])
                    {
                        active_record_rays.push_back(ray_idx);
                        active_record_path_idx.push_back(path_idx);
                    }
                }

                if (!active_record_rays.empty())
                {
                    // copy to CPU
                    size_t n_rays = dr::width(ray.o);
                    float *ray_o_x_cpu = new float[n_rays];
                    float *ray_o_y_cpu = new float[n_rays];
                    float *ray_o_z_cpu = new float[n_rays];
                    float *hit_x_cpu = new float[n_rays];
                    float *hit_y_cpu = new float[n_rays];
                    float *hit_z_cpu = new float[n_rays];
                    float *energy_cpu = new float[n_rays];

                    dr::store(ray_o_x_cpu, ray.o.x());
                    dr::store(ray_o_y_cpu, ray.o.y());
                    dr::store(ray_o_z_cpu, ray.o.z());
                    dr::store(hit_x_cpu, hit_point.x());
                    dr::store(hit_y_cpu, hit_point.y());
                    dr::store(hit_z_cpu, hit_point.z());
                    dr::store(energy_cpu, energy);

                    //
                    for (size_t i = 0; i < active_record_rays.size(); ++i)
                    {
                        uint32_t ray_idx = active_record_rays[i];
                        size_t path_idx = active_record_path_idx[i];

                        PathSegment outbound_seg;
                        outbound_seg.start[0] = ray_o_x_cpu[ray_idx];
                        outbound_seg.start[1] = ray_o_y_cpu[ray_idx];
                        outbound_seg.start[2] = ray_o_z_cpu[ray_idx];
                        outbound_seg.end[0] = hit_x_cpu[ray_idx];
                        outbound_seg.end[1] = hit_y_cpu[ray_idx];
                        outbound_seg.end[2] = hit_z_cpu[ray_idx];
                        outbound_seg.energy = energy_cpu[ray_idx];
                        outbound_seg.bounce_idx = depth;

                        all_path_segments.push_back(outbound_seg);
                        path_segment_counts[path_idx]++;

                        for (uint32_t l = 0; l < (uint32_t)num_listeners; ++l)
                        {
                            PathSegment listener_seg;
                            listener_seg.start[0] = outbound_seg.end[0];
                            listener_seg.start[1] = outbound_seg.end[1];
                            listener_seg.start[2] = outbound_seg.end[2];
                            listener_seg.end[0] = cpu_listener_ptr[l * 3 + 0];
                            listener_seg.end[1] = cpu_listener_ptr[l * 3 + 1];
                            listener_seg.end[2] = cpu_listener_ptr[l * 3 + 2];
                            listener_seg.energy = energy_cpu[ray_idx];
                            listener_seg.bounce_idx = depth; // indicate it's a listener segment

                            all_path_segments.push_back(listener_seg);
                            path_segment_counts[path_idx]++;
                        }
                    }

                    delete[] ray_o_x_cpu;
                    delete[] ray_o_y_cpu;
                    delete[] ray_o_z_cpu;
                    delete[] hit_x_cpu;
                    delete[] hit_y_cpu;
                    delete[] hit_z_cpu;
                    delete[] energy_cpu;

                    spdlog::debug("  Recorded {} segments for bounce {}", active_record_rays.size(), (depth + 1));
                }
            }

            delete[] active_cpu;

            dr::eval(hit_point, hit_normals, ray.d, energy);

            // 6. Listener contribution
            if (num_listeners > 0)
            {
                // Get the indices of rays that are still active.
                // Since 'active' is a differentiable Mask, the resulting indices must also be a differentiable array.
                UInt32 active_ray_indices = dr::compress(active);
                size_t n_active = dr::width(active_ray_indices);
                if (n_active > 0)
                {
                    spdlog::debug("  Tracing shadow rays for {} active rays to {} listeners.", n_active, num_listeners);
                    // Gather properties of active rays
                    Vector3f active_hit_point = dr::gather<Vector3f>(hit_point, active_ray_indices, true);
                    Float active_energy = dr::gather<Float>(energy, active_ray_indices, true);
                    Float active_time = dr::gather<Float>(time, active_ray_indices, true);

                    // !!! IMPORTANT: We also need the Normal vector at the hit point for Cosine law !!!
                    Vector3f active_normal = dr::gather<Vector3f>(hit_normals, active_ray_indices, true);

                    // --- Tiling properties for listeners ---
                    // Origin of shadow ray is the wall hit point
                    Vector3f shadow_ray_o;
                    shadow_ray_o.x() = dr::repeat(active_hit_point.x(), num_listeners);
                    shadow_ray_o.y() = dr::repeat(active_hit_point.y(), num_listeners);
                    shadow_ray_o.z() = dr::repeat(active_hit_point.z(), num_listeners);

                    // Repeat normal for cosine calc
                    Vector3f tiled_normal;
                    tiled_normal.x() = dr::repeat(active_normal.x(), num_listeners);
                    tiled_normal.y() = dr::repeat(active_normal.y(), num_listeners);
                    tiled_normal.z() = dr::repeat(active_normal.z(), num_listeners);

                    Float shadow_ray_base_energy = dr::repeat(active_energy, num_listeners); // Ray energy
                    Float shadow_ray_path_len = dr::repeat(active_time, num_listeners);

                    // Tile listener indices
                    UInt32 listener_indices = dr::arange<UInt32>(num_listeners);
                    UInt32 shadow_ray_listener_idx = dr::tile(listener_indices, n_active);

                    // Tile listener positions
                    Vector3fP tiled_listener_pos_p;
                    tiled_listener_pos_p.x() = dr::tile(listener_pos.x(), n_active);
                    tiled_listener_pos_p.y() = dr::tile(listener_pos.y(), n_active);
                    tiled_listener_pos_p.z() = dr::tile(listener_pos.z(), n_active);
                    Vector3f tiled_listener_pos = tiled_listener_pos_p;

                    // --- Geometric Calculations ---
                    Vector3f p_to_l = tiled_listener_pos - shadow_ray_o;
                    Float dist_sq = dr::squared_norm(p_to_l);
                    Float dist = dr::sqrt(dist_sq);
                    Vector3f p_to_l_dir = p_to_l / dist;

                    // Trace occlusion
                    Ray<Vector3f> shadow_ray(shadow_ray_o, p_to_l_dir, dist * 0.999f);
                    Mask is_occluded = scene_->trace_any(shadow_ray);

                    // 1. Cosine Term (Lambert's Law): dot(Normal, Direction_to_Listener)
                    Float cos_theta = dr::dot(tiled_normal, p_to_l_dir);
                    cos_theta = dr::maximum(0.f, cos_theta); // Clamp negative values (back of wall)

                    // 2. Distance Term: 1 / r^2
                    Float geom_spreading = 1.f / dr::maximum(1e-3f, dist_sq);

                    // 3. Final Contribution
                    // A Lambertian patch of power W reradiates with radiance W / (pi A),
                    // so the irradiance reaching the listener is W cos(theta) / (pi r^2).
                    // The absorption of this bounce is already folded into the ray energy.
                    Float contribution = shadow_ray_base_energy * cos_theta *
                                         geom_spreading / dr::Pi<Float>;

                    // Time binning
                    Float total_time = shadow_ray_path_len + dist / sound_speed_;
                    UInt32 time_bin = UInt32(dr::floor(total_time * ir_samplerate_));
                    Mask valid_time_bin = time_bin < ir_size;

                    Mask visible = !is_occluded && valid_time_bin;

                    // Accumulate
                    UInt32 ir_offset = shadow_ray_listener_idx * (uint32_t)ir_size + time_bin;
                    dr::scatter_add(ir, contribution, ir_offset, visible);

                    dr::eval(ir);
                }
            }

            if (differentiable_scattering_)
            {
                // Weight only future bounces. The next-event estimate above describes
                // energy arriving at this hit and was independent of the lobe selected
                // for the continuation ray in the original estimator.
                energy *= scattering_weight;
            }

            spdlog::debug("Active rays: {}", dr::width(dr::compress(active)));

            // 7. Russian Roulette Path Termination
            // After a few bounces, we use Russian Roulette to probabilistically
            // terminate rays with low energy. This avoids bias from a hard cutoff
            // while improving performance by not tracing insignificant rays.
            if (differentiable_scattering_)
            {
                // Keep path existence independent of material parameters. Both the
                // hard energy cutoff and energy-based roulette otherwise introduce
                // discrete events whose derivative is invisible to autodiff.
            }
            else if (use_russian_roulette_)
            {
                constexpr int min_bounces_for_rr = 50;
                if (depth >= min_bounces_for_rr)
                {
                    spdlog::debug("  Applying Russian Roulette to {} active rays.", dr::width(active));
                    // Survival probability 'q' is based on energy, capped to ensure termination.
                    // For inactive rays, q is 0, ensuring they remain terminated.
                    Float q = dr::select(active, dr::minimum(energy, 0.95f), 0.f);

                    // Generate a random number to decide survival.
                    Mask survived = rng.next_float<Float>() < q;

                    // Boost the energy of survivors to maintain an unbiased estimate.
                    // This is only applied to surviving rays, preventing division by zero.
                    dr::masked(energy, survived) /= q;

                    // Update the active mask. Non-survivors are terminated.
                    active &= survived;
                }
            }
            else
            {
                // Terminate once a ray has decayed 40 dB below the energy it started
                // with. The threshold has to track the initial energy, otherwise it
                // depends on how many rays the source power was split across.
                active &= energy > 1e-4f * initial_ray_energy;
            }

            ray.o = hit_point + hit_normals * 1e-4f;

            dr::eval(ray.o, ray.d, energy, active, time);
        }

        progress.complete();

        spdlog::info("Render complete. Gathering results...");

        spdlog::info("IR width: {}", dr::width(ir));
        spdlog::info("Expected size: {}", (num_listeners * ir_size));

        RenderOutput output;
        output.num_listeners = num_listeners;
        output.ir_size = ir_size;

        // Evaluate the queued kernels, which leaves any autodiff graph intact.
        dr::eval(ir);
        dr::sync_thread();

        output.ir = ir;

        // save recorded_path
        if (enable_path_record_ && !all_path_segments.empty())
        {
            uint32_t total_segments = 0;
            for (auto count : path_segment_counts)
            {
                total_segments += count;
            }

            spdlog::info("Sum of segment counts: {}", total_segments);

            for (auto &seg : all_path_segments)
            {
                dr::eval(seg.start, seg.end, seg.energy, seg.bounce_idx);
            }
            dr::sync_thread();

            size_t n_segments = all_path_segments.size();
            spdlog::info("Number of recorded path segments: {}", n_segments);

            // segments: (N, 6) - [start_x, start_y, start_z, end_x, end_y, end_z]
            // energies: (N, )
            // bounce_indices: (N, )
            // path_segment_counts: (N, )

            float *segment_buf = new float[n_segments * 6];
            float *energies_buf = new float[n_segments];
            uint32_t *bounce_indices_buf = new uint32_t[n_segments];

            for (auto i = 0; i < n_segments; ++i)
            {
                const PathSegment &seg = all_path_segments[i];

                // TODO: DEBUG
                // Start
                segment_buf[i * 6 + 0] = seg.start[0];
                segment_buf[i * 6 + 1] = seg.start[1];
                segment_buf[i * 6 + 2] = seg.start[2];

                // End
                segment_buf[i * 6 + 3] = seg.end[0];
                segment_buf[i * 6 + 4] = seg.end[1];
                segment_buf[i * 6 + 5] = seg.end[2];

                energies_buf[i] = seg.energy;
                bounce_indices_buf[i] = seg.bounce_idx;
            }

            uint32_t *counts_buf = new uint32_t[path_segment_counts.size()];
            std::copy(path_segment_counts.begin(), path_segment_counts.end(), counts_buf);

            // create Numpy array
            auto seg_capsule = nb::capsule(segment_buf,
                                           [](void *p) noexcept
                                           { delete[] static_cast<float *>(p); });
            nb::ndarray<nb::numpy, float> segments_out(
                segment_buf,
                {n_segments, 6},
                seg_capsule);

            auto energy_capsule = nb::capsule(energies_buf,
                                              [](void *p) noexcept
                                              { delete[] static_cast<float *>(p); });
            nb::ndarray<nb::numpy, float> energies_out(
                energies_buf,
                {n_segments},
                energy_capsule);

            auto bounce_capsule = nb::capsule(bounce_indices_buf,
                                              [](void *p) noexcept
                                              { delete[] static_cast<uint32_t *>(p); });
            nb::ndarray<nb::numpy, uint32_t> bounce_out(
                bounce_indices_buf,
                {n_segments},
                bounce_capsule);

            auto counts_capsule = nb::capsule(counts_buf,
                                              [](void *p) noexcept
                                              { delete[] static_cast<uint32_t *>(p); });
            nb::ndarray<nb::numpy, uint32_t> counts_out(
                counts_buf,
                {path_segment_counts.size()},
                counts_capsule);

            nb::dict path_data;
            path_data["segments"] = std::move(segments_out);          // (N, 6)
            path_data["energies"] = std::move(energies_out);          // (N,)
            path_data["bounce_indices"] = std::move(bounce_out);      // (N,)
            path_data["path_segment_counts"] = std::move(counts_out); // (M,)

            spdlog::info("Path visualization data prepared:");
            spdlog::info("  segments shape: ({}, 6)", n_segments);
            spdlog::info("  energies shape: ({},)", n_segments);
            spdlog::info("  bounce_indices shape: ({},)", n_segments);
            spdlog::info("  path_segment_counts shape: ({},)", path_segment_counts.size());
            output.path_info = std::move(path_data);
            output.has_path_info = true;
        }

        return output;
    }

    nb::dict Renderer::render(const nb::dict &sources, const nb::dict &listeners)
    {
        RenderOutput output = render_impl(sources, listeners);

        size_t total_size = output.num_listeners * output.ir_size;
        float *buffer = new float[total_size];
        dr::store(buffer, output.ir);

        // Hand ownership of the buffer to Python along with the array viewing it.
        auto capsule = nb::capsule(buffer, [](void *p) noexcept
                                   { delete[] static_cast<float *>(p); });

        nb::ndarray<nb::numpy, float> ir_out(
            buffer,
            {output.num_listeners, output.ir_size},
            capsule);

        nb::dict result;
        result["impulse_response"] = std::move(ir_out);
        if (output.has_path_info)
            result["path_info"] = output.path_info;

        return result;
    }

    nb::dict Renderer::render_ad(const nb::dict &sources, const nb::dict &listeners)
    {
        RenderOutput output = render_impl(sources, listeners);

        nb::dict result;
        // Flat rather than shaped, because the shape belongs to the response layout and
        // reshaping here would add a graph node the caller did not ask for.
        result["impulse_response"] = output.ir;
        result["num_listeners"] = output.num_listeners;
        result["ir_size"] = output.ir_size;
        if (output.has_path_info)
            result["path_info"] = output.path_info;

        return result;
    }

    // ------------------------------------------------------------------------------
    // Multi-band rendering (sim2real): one trace for all octave bands.
    //
    // With the differentiable-scattering estimator the sampled paths do not depend on
    // the materials (the lobe is drawn from a fixed proposal q and the material enters
    // only through the weights s/q, (1-s)/(1-q) and (1-alpha)), so every band can be
    // carried on the same rays as its own energy and accumulated into its own IR. This
    // is exactly what rendering the bands one by one with set_absorption/set_scattering
    // computes (same seeds, same paths), at the cost of one trace.
    //
    // Besides that, this path avoids every per-bounce host synchronisation: listener
    // connections are traced for all rays with a mask instead of compressing the active
    // set, no path recording, no roulette and no energy cutoff (as in the
    // differentiable mode), rays past ir_duration are retired by the mask, and the
    // surface normal is turned towards the incoming ray (face-forward), so a ray that
    // hits a back-facing triangle is reflected instead of entering the object.
    // ------------------------------------------------------------------------------
    nb::dict Renderer::render_bands(const nb::dict &sources, const nb::dict &listeners,
                                    nb::ndarray<float, nb::ndim<1>, nb::c_contig> absorption,
                                    nb::ndarray<float, nb::ndim<1>, nb::c_contig> scattering,
                                    uint32_t num_bands)
    {
        if (!scene_ || scene_->pipeline_handle() == 0)
            throw std::runtime_error("render_bands(): the scene pipeline is invalid.");
        const size_t B = num_bands;
        if (B == 0 || absorption.shape(0) % B != 0 || scattering.shape(0) != absorption.shape(0))
            throw std::runtime_error("render_bands(): absorption/scattering must be [num_bands * num_materials]");
        const uint32_t M = (uint32_t)(absorption.shape(0) / B);
        using PCG32 = dr::PCG32<UInt32>;

        auto py_source_pos = nb::cast<nb::ndarray<>>(sources["position"]);
        const float *pos_data = static_cast<const float *>(py_source_pos.data());
        Vector3f source_pos(pos_data[0], pos_data[1], pos_data[2]);

        auto py_listener_pos = nb::cast<nb::ndarray<float, nb::shape<-1, 3>, nb::c_contig>>(listeners["position"]);
        const uint32_t L = (uint32_t)py_listener_pos.shape(0);
        FloatP listener_pos_flat = dr::load<FloatP>(py_listener_pos.data(), L * 3);
        Vector3fP listener_pos;
        UInt32P lidx = dr::arange<UInt32P>(L);
        listener_pos.x() = dr::gather<FloatP>(listener_pos_flat, lidx * 3 + 0, true);
        listener_pos.y() = dr::gather<FloatP>(listener_pos_flat, lidx * 3 + 1, true);
        listener_pos.z() = dr::gather<FloatP>(listener_pos_flat, lidx * 3 + 2, true);

        Float abs_all = Float(dr::load<FloatP>(absorption.data(), B * M));
        Float scat_all = Float(dr::load<FloatP>(scattering.data(), B * M));

        const uint32_t T = (uint32_t)(ir_duration_ * ir_samplerate_);
        Float ir = dr::zeros<Float>((size_t)B * L * T);

        PCG32 rng;
        rng.seed(dr::arange<UInt32>(num_rays_));
        const uint32_t N = num_rays_;

        Ray3f ray;
        {
            Vector2f sample = rng.next_float<Vector2f>();
            Float z = 1.f - 2.f * sample.x();
            Float r = dr::sqrt(dr::maximum(0.f, 1.f - z * z));
            Float phi = 2.f * dr::Pi<Float> * sample.y();
            auto [sin_phi, cos_phi] = dr::sincos(phi);
            ray.d = dr::normalize(Vector3f(r * cos_phi, r * sin_phi, z));
            ray.o = Vector3f(dr::repeat(source_pos.x(), N), dr::repeat(source_pos.y(), N),
                             dr::repeat(source_pos.z(), N));
        }
        Float time = dr::zeros<Float>(N);
        const float e0 = 1.f / (float)N;
        std::vector<Float> energy(B);
        for (size_t b = 0; b < B; ++b)
            energy[b] = dr::full<Float>(e0, N);
        Mask active = dr::full<Mask>(true, N);

        // Direct sound, identical in every band (air absorption is applied by the caller).
        {
            Vector3f lp = listener_pos;
            Vector3f p_to_l = lp - source_pos;
            Float dist_sq = dr::squared_norm(p_to_l);
            Float dist = dr::sqrt(dist_sq);
            Vector3f dir = p_to_l / dist;
            Vector3f src_b(dr::zeros<Float>(L) + source_pos.x(), dr::zeros<Float>(L) + source_pos.y(),
                           dr::zeros<Float>(L) + source_pos.z());
            Ray<Vector3f> direct_ray(src_b, dir, dist * 0.999f);
            Mask occluded = scene_->trace_any(direct_ray);
            dr::eval(occluded);
            Float e = 1.f / (4.f * dr::Pi<Float> * dr::maximum(1e-3f, dist_sq));
            UInt32 bin = UInt32(dr::floor(dist / sound_speed_ * ir_samplerate_));
            Mask valid = (!occluded) && (bin < T);
            UInt32 l = dr::arange<UInt32>(L);
            for (size_t b = 0; b < B; ++b)
                dr::scatter_add(ir, e, (UInt32((uint32_t)b) * L + l) * T + bin, valid);
        }

        const float q = scattering_proposal_;
        Vector3f tiled_listener(dr::tile(Float(listener_pos.x()), N), dr::tile(Float(listener_pos.y()), N),
                                dr::tile(Float(listener_pos.z()), N));
        UInt32 shadow_l = dr::tile(dr::arange<UInt32>(L), N);
        dr::eval(ray.o, ray.d, ir, tiled_listener, shadow_l);

        for (uint32_t depth = 0; depth < max_bounces_; ++depth)
        {
            Hit hit = scene_->trace_fast(ray);
            // one shader binding table per kernel: materialise the hit before the
            // shadow rays (a launch, not a host sync)
            dr::eval(hit.t, hit.prim_id, hit.normal);
            Mask hit_mask = (hit.t < 1e15f) & (hit.prim_id != 0xFFFFFFFFu);
            active &= hit_mask;
            Float t_safe = dr::select(active, hit.t, 0.f);
            Vector3f hit_point = ray.o + ray.d * t_safe;
            time += t_safe / sound_speed_;
            active &= time < ir_duration_;

            UInt32 prim = dr::select(active, hit.prim_id, UInt32(0));
            UInt32 mid = dr::gather<UInt32>(UInt32(scene_->face_material_ids()), prim, active);
            mid = dr::select(active, mid, UInt32(0));

            // face-forward normal
            Vector3f n = hit.normal;
            n = dr::select(dr::dot(ray.d, n) > 0.f, -n, n);
            n = dr::select(active, n, Vector3f(0.f, 1.f, 0.f));

            auto [s_ax, t_ax] = coordinate_system(n);
            Vector2f u2 = rng.next_float<Vector2f>();
            Float r_h = dr::sqrt(u2.x());
            Float ph = 2.f * dr::Pi<Float> * u2.y();
            Vector3f diffuse_dir(r_h * dr::cos(ph), r_h * dr::sin(ph), dr::sqrt(1.f - u2.x()));
            diffuse_dir = s_ax * diffuse_dir.x() + t_ax * diffuse_dir.y() + n * diffuse_dir.z();
            Float ur = rng.next_float<Float>();
            Mask scatter_mask = ur < q;
            Vector3f specular_dir = reflect(ray.d, n);

            // listener connections for all rays (masked)
            Vector3f so(dr::repeat(hit_point.x(), L), dr::repeat(hit_point.y(), L), dr::repeat(hit_point.z(), L));
            Vector3f sn(dr::repeat(n.x(), L), dr::repeat(n.y(), L), dr::repeat(n.z(), L));
            Mask sactive = dr::repeat(active, L);
            Float stime = dr::repeat(time, L);
            Vector3f p_to_l = tiled_listener - so;
            Float d2 = dr::squared_norm(p_to_l);
            Float d = dr::sqrt(d2);
            Vector3f pdir = p_to_l / dr::maximum(d, 1e-6f);
            Float cos_t = dr::maximum(0.f, dr::dot(sn, pdir));
            Mask sv = sactive & (cos_t > 0.f);
            Ray<Vector3f> shadow(dr::select(sv, so, Vector3f(0.f)), dr::select(sv, pdir, Vector3f(0.f, 1.f, 0.f)),
                                 dr::select(sv, d * 0.999f, 2e-3f));
            Mask occl = scene_->trace_any(shadow);
            dr::eval(occl);
            Float geo = cos_t / (dr::Pi<Float> * dr::maximum(1e-3f, d2));
            UInt32 bin = UInt32(dr::floor((stime + d / sound_speed_) * ir_samplerate_));
            Mask ok = sv & (!occl) & (bin < T);

            for (size_t b = 0; b < B; ++b)
            {
                UInt32 key = UInt32((uint32_t)(b * M)) + mid;
                Float a_b = dr::gather<Float>(abs_all, key, active);
                Float s_b = dr::gather<Float>(scat_all, key, active);
                energy[b] *= (1.f - a_b);
                Float contrib = dr::repeat(energy[b], L) * geo;
                dr::scatter_add(ir, contrib, (UInt32((uint32_t)b) * L + shadow_l) * T + bin, ok);
                Float w = dr::select(scatter_mask, s_b / q, (1.f - s_b) / (1.f - q));
                energy[b] *= w;
            }

            ray.d = dr::select(scatter_mask, diffuse_dir, specular_dir);
            ray.o = dr::select(active, hit_point + n * 1e-4f, ray.o);
            dr::eval(ray.o, ray.d, time, active, ir, rng.state);
            for (size_t b = 0; b < B; ++b)
                dr::eval(energy[b]);
        }

        dr::eval(ir);
        dr::sync_thread();
        float *buffer = new float[(size_t)B * L * T];
        dr::store(buffer, ir);
        auto capsule = nb::capsule(buffer, [](void *p) noexcept { delete[] static_cast<float *>(p); });
        nb::ndarray<nb::numpy, float> ir_out(buffer, {(size_t)B, (size_t)L, (size_t)T}, capsule);
        nb::dict result;
        result["impulse_response"] = std::move(ir_out);
        return result;
    }

}
