#include "unitAwareOutput.hpp"

namespace out
{
    /**
     * @brief Construct a new Unit Aware Output object
     *
     * @param filename The name of the output file
     * @param unitSettings The unit settings to be used for formatted output
     */
    UnitAwareOutput::UnitAwareOutput(
        std::string         filename,
        const UnitSettings& unitSettings
    )
        : Output(std::move(filename)), _unitSettings(unitSettings)
    {
    }
}   // namespace out
