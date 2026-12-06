#ifndef INPUT__CV_FILE_READER__UTILS_HPP
#define INPUT__CV_FILE_READER__UTILS_HPP

#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "strongTypes.hpp"

namespace input::cv
{
    /**
     * @brief Raw specification for a harmonic bias
     *
     * This structure defines the properties of a harmonic bias before it is
     * resolved into a concrete type. It includes the collective variable it
     * acts on, the target value, and the force constant.
     */
    struct RawHarmonicSpec
    {
        CVLabel cv;
        double  target;
        double  k;
        size_t  lineNumber;
    };

    using RawBiasSpec = std::variant<RawHarmonicSpec>;

    /**
     * @brief Manager for raw bias specifications
     *
     * This class provides functionality to store and retrieve raw bias
     * specifications before they are resolved into concrete types.
     */
    class RawBiasSpecManager
    {
       private:
        std::vector<RawBiasSpec> _specs;

       public:
        void add(const RawBiasSpec &spec) { _specs.emplace_back(spec); }

        [[nodiscard]]
        const std::vector<RawBiasSpec> &getSpecs() const
        {
            return _specs;
        }
    };

    std::unordered_map<std::string, std::string> parseKeyValueLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    );
}   // namespace input::cv

#endif   // INPUT__CV_FILE_READER__UTILS_HPP
