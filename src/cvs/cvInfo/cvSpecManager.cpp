#include "cvs/cvInfo/cvSpecManager.hpp"

#include "cvs/cvInfo/cvSpec.hpp"

namespace cv
{
    /**
     * @brief Adds a new collective variable specification to the manager
     *
     * @details a specification with the same label is replaced and keeps its
     * place in the order
     *
     * @param spec The collective variable specification to add
     */
    void CVSpecManager::addCVSpec(const CVSpec &spec)
    {
        const auto existing =
            std::ranges::find(_specs, spec.label, &CVSpec::label);

        if (existing != _specs.end())
        {
            *existing = spec;
        }
        else
        {
            _specs.push_back(spec);
        }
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
        const auto existing = std::ranges::find(_specs, label, &CVSpec::label);

        if (existing == _specs.end())
        {
            return std::nullopt;
        }

        return *existing;
    }
}   // namespace cv
