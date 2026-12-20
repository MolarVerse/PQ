#ifndef CVS__CV__CV_CACHE_TYPES_HPP
#define CVS__CV__CV_CACHE_TYPES_HPP

#include <vector>

#include "units/quantity.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    /**
     * @struct GyrationRadiusResult
     *
     * @brief Holds the result of the radius of gyration calculation, including
     * the center result and the calculated radius.
     */
    struct GyrationRadiusResult
    {
        std::vector<Pos3D>    displacements;
        std::vector<Quantity> weights;
        Distance              radius;
    };
}   // namespace cv

#endif   // CVS__CV__CV_CACHE_TYPES_HPP
