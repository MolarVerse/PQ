#include "cvs/cv/cvSettings.hpp"

#include <mstd/error.hpp>
#include <utility>

#include "exceptions.hpp"

namespace cv
{
    /**
     * @brief Create CVSettings for the specified CVType
     *
     * @param type The type of collective variable
     * @return CVSettings corresponding to the specified type
     */
    CVSettings makeCVSettings(CVType type)
    {
        switch (type)
        {
            case CVType::GyrationRadius: return GyrationRadiusSettings{};
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral: return std::monostate{};
        }

        std::unreachable();
    }

    /**
     * @brief Set mass weighting for the gyration radius settings
     *
     * @param settings The CVSettings object to modify
     * @param massWeighted Whether to enable mass weighting
     *
     * @note This function only applies to GyrationRadiusSettings. For other
     *       types, a compile-time error will be triggered.
     */
    void setMassWeighting(CVSettings &settings, bool massWeighted)
    {
        std::visit(
            [&](auto &setting)
            {
                using T = std::decay_t<decltype(setting)>;
                if constexpr (std::is_same_v<T, GyrationRadiusSettings>)
                {
                    setting.massWeighted = massWeighted;
                }
                else if constexpr (std::is_same_v<T, std::monostate>)
                {
                    throw exc::InternalException(
                        "Mass weighting cannot be applied to CV type that does "
                        "not support settings"
                    );
                }
                else
                {
                    static_assert(
                        mstd::always_false<T>{},
                        "Mass weighting is not applicable for the specified "
                        "CVSettings type"
                    );
                }
            },
            settings
        );
    }
}   // namespace cv
