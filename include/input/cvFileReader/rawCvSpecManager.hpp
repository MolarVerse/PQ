#ifndef INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP
#define INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP

#include "strongTypes.hpp"

namespace input::cv
{
    struct RawCVSpec;

    /**
     * @brief Manager for raw collective variable (CV) specifications
     *
     * This class provides functionality to store and retrieve raw CV
     * specifications before they are resolved into concrete types.
     */
    class RawCVSpecManager
    {
       private:
        std::vector<RawCVSpec> _cvs;

       public:
        void add(const RawCVSpec &cv);

        [[nodiscard]]
        const std::vector<RawCVSpec> &getCVs() const;

        [[nodiscard]]
        bool contains(const CVLabel &label) const;

        [[nodiscard]]
        const RawCVSpec *find(const CVLabel &label) const;
    };
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__RAW_CV_SPEC_MANAGER_HPP
