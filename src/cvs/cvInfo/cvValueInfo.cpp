#include "cvs/cvInfo/cvValueInfo.hpp"

namespace cv
{
    /**
     * @brief Creates a CVValueInfo object for the given CVType
     *
     * @param type The type of the CV
     * @return An optional containing the CVValueInfo if the type is recognized,
     * std::nullopt otherwise
     */
    std::optional<CVValueInfo> CVValueInfo::create(CVType type)
    {
        switch (type)
        {
            case CVType::Distance:
            case CVType::GyrationRadius:
                return CVValueInfo{CVValueType::Distance, false};
            case CVType::Angle: return CVValueInfo{CVValueType::Angle, false};
            case CVType::Dihedral: return CVValueInfo{CVValueType::Angle, true};
            case CVType::DifferenceCV: return std::nullopt;
        }
        std::unreachable();
    }
}   // namespace cv
