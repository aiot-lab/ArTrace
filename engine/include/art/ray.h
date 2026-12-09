#pragma once

#include <art/core.h>
#include <drjit/autodiff.h>
#include <drjit/array.h>
#include <limits>

namespace art
{

    template <typename Vector3f_>
    struct Ray
    {
        using Float = dr::value_t<Vector3f_>;
        Vector3f_ o;
        Vector3f_ d;
        Float mint = 1e-4f;
        Float maxt = dr::Infinity<Float>;

        Ray() = default;

        Ray(const Vector3f_ &o, const Vector3f_ &d, const Float &maxt = dr::Infinity<Float>)
            : o(o), d(d), maxt(maxt) {}
    };

    // struct Hit
    // {
    //     FloatP t = dr::Infinity<FloatP>;
    //     UInt32P prim_id = (unsigned int)-1;
    //     UInt32P inst_id = (unsigned int)-1;
    //     Vector2fP uv;
    //     Vector3fP normal;

    //     DRJIT_STRUCT(Hit,
    //                  t,       // Intersection distance
    //                  prim_id, // Primitive index
    //                  inst_id, // Instance index
    //                  uv,      // Barycentric coordinates
    //                  normal   // Surface normal
    //     )
    // };
    struct Hit
    {
        Float t = dr::Infinity<Float>;
        UInt32 prim_id = (unsigned int)-1;
        UInt32 inst_id = (unsigned int)-1;
        Vector2f uv;
        Vector3f normal;

        DRJIT_STRUCT(Hit,
                     t,       // Intersection distance
                     prim_id, // Primitive index
                     inst_id, // Instance index
                     uv,      // Barycentric coordinates
                     normal   // Surface normal
        )
    };

} // namespace art
