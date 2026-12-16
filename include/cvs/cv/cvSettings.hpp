#ifndef CVS__CV__CV_SETTINGS_HPP
#define CVS__CV__CV_SETTINGS_HPP

#include <variant>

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

}   // namespace cv

#endif   // CVS__CV__CV_SETTINGS_HPP
