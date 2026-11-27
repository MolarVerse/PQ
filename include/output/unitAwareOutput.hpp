#ifndef OUTPUT__UNIT_AWARE_OUTPUT_HPP
#define OUTPUT__UNIT_AWARE_OUTPUT_HPP

#include <mstd/types.hpp>
#include <mstd/utils/members.hpp>

#include "output.hpp"

class UnitSettings;

namespace out
{
    /**
     * @brief Output class that is aware of unit settings and can utilize them
     * for formatted output.
     *
     * This class extends the basic Output class and adds the capability to
     * consider unit settings when generating output, ensuring that all
     * measurements and values are presented according to the specified units.
     *
     */
    class UnitAwareOutput : public Output
    {
        mstd::ConstRef<UnitSettings> _unitSettings;

       public:
        UnitAwareOutput(std::string filename, const UnitSettings& unitSettings);

       protected:
        INTERNAL_CONST_MSTD_CONST_REF_GETTER(_unitSettings);
    };
}   // namespace out

#endif   // OUTPUT__UNIT_AWARE_OUTPUT_HPP
