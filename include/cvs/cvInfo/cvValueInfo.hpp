#ifndef CVS__CV_INFO__CV_VALUE_INFO_HPP
#define CVS__CV_INFO__CV_VALUE_INFO_HPP

#include <optional>

#include "enums/cv.hpp"

namespace cv
{
    /**
     * @brief Information about a CV value
     *
     * @details Stores the type of the CV value and whether it is periodic.
     */
    struct CVValueInfo
    {
        CVValueType valueType;
        bool        isPeriodic;

        static std::optional<CVValueInfo> create(CVType type);
    };

}   // namespace cv

#endif   // CVS__CV_INFO__CV_VALUE_INFO_HPP
