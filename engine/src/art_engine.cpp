#include <art/core.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/shared_ptr.h>
#include "renderer.h"
#include "scene_jit.h"
#include <spdlog/spdlog.h>

namespace nb = nanobind;


// C++ function that returns the backend name
std::string get_backend_name()
{
     // Returns a string identifying the backend engine.
     // This is useful for testing and for users to verify which backend is in use.
     return "OptiX + Dr.Jit Backend";
}

NB_MODULE(art_engine, m)
{
     nb::class_<art::Renderer>(m, "Renderer")
         .def(nb::init<const nb::dict &>())
         .def(nb::init<std::shared_ptr<art::OptixJitScene>, const nb::dict &>(),
              nb::arg("scene"), nb::arg("config"),
              "Initialize the renderer with a scene and configuration.")
         .def("render", &art::Renderer::render,
              nb::arg("sources"), nb::arg("listeners"),
              "Render the impulse response as a NumPy array of shape "
              "(num_listeners, ir_size).")
         .def("render_ad", &art::Renderer::render_ad,
              nb::arg("sources"), nb::arg("listeners"),
              "Render the impulse response as a flat Dr.Jit array that stays attached "
              "to the autodiff graph, so that dr.backward() on a loss built from it "
              "reaches the scene's gradient-enabled materials.")
         .def("render_bands", &art::Renderer::render_bands,
              nb::arg("sources"), nb::arg("listeners"), nb::arg("absorption"),
              nb::arg("scattering"), nb::arg("num_bands"),
              "All octave bands in one trace: absorption/scattering are band-major "
              "[num_bands * num_materials]; returns impulse_response [num_bands, L, T]. "
              "Requires differentiable_scattering (paths independent of materials).");
     m.def("get_backend_name", &get_backend_name, "Returns the name of the backend engine.");
     nb::class_<art::OptixJitScene>(m, "OptixScene")
         .def(nb::init<const nb::dict &, const nb::dict &>(),
              nb::arg("geometry"), nb::arg("materials"),
              "Initialize OptixScene with geometry and materials")
         .def("handle", &art::OptixJitScene::handle,
              "Get OptiX traversable handle")
         .def("vertices_for_renderer", &art::OptixJitScene::vertices_for_renderer,
              "Get vertices in differentiable format")
         .def("face_material_ids_for_renderer", &art::OptixJitScene::face_material_ids_for_renderer,
              "Get face material IDs in differentiable format")
         .def("absorption", &art::OptixJitScene::absorption,
              "Per-material absorption coefficients, as a Dr.Jit array.")
         .def("scattering", &art::OptixJitScene::scattering,
              "Per-material scattering coefficients, as a Dr.Jit array.")
         .def("set_absorption", &art::OptixJitScene::set_absorption,
              nb::arg("absorption"),
              "Replace the absorption coefficients. Passing a gradient-enabled array "
              "is what makes render_ad() differentiable with respect to it.")
         .def("set_scattering", &art::OptixJitScene::set_scattering,
              nb::arg("scattering"),
              "Replace the scattering coefficients. Passing a gradient-enabled array "
              "with differentiable_scattering=True in the renderer config makes "
              "render_ad() differentiable with respect to scattering.");
}
