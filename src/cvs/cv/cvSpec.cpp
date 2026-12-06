#include "cvs/cv/cvSpec.hpp"

namespace cv
{
    /**
     * @brief Adds a new collective variable specification to the manager
     *
     * @param spec The collective variable specification to add
     */
    void CVSpecManager::addCVSpec(const CVSpec &spec)
    {
        _specs.at(spec.label) = spec;
    }

    /**
     * @brief Retrieves a collective variable specification by its label
     *
     * @param label The label of the collective variable specification to
     * retrieve
     * @return An optional containing the CVSpec if found, or std::nullopt if
     * not found
     */
    std::optional<CVSpec> CVSpecManager::getCVSpec(const CVLabel &label) const
    {
        if (_specs.contains(label))
            return _specs.at(label);

        return std::nullopt;
    }
}   // namespace cv
