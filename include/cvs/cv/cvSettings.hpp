#ifndef CVS__CV__CV_SETTINGS_HPP
#define CVS__CV__CV_SETTINGS_HPP

#include <variant>

#include "enums/cv.hpp"

namespace cv
{
    /**
     * @brief Settings for the gyration radius collective variable
     *
     * @details Specifies whether the gyration radius should be mass-weighted.
     */
    struct GyrationRadiusSettings
    {
        bool massWeighted = false;
    };

    using CVSettings = std::variant<std::monostate, GyrationRadiusSettings>;

    [[nodiscard]]
    CVSettings makeCVSettings(CVType type);

    void setMassWeighting(CVSettings &settings, bool massWeighted);

}   // namespace cv

#endif   // CVS__CV__CV_SETTINGS_HPP
