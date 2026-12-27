#include "input/cvFileReader/cvFileCvsSection.hpp"

#include "exceptions.hpp"
#include "input/cvFileReader/utils.hpp"
#include "strongTypes.hpp"

namespace input::cv
{
    /**
     * @brief Parses the dependent CVs for a given raw CV specification.
     *
     * This function takes a raw CV specification and a string containing
     * dependent CV names separated by commas. It splits the string,
     * converts each name to a CVLabel, and updates the raw CV's dependent
     * CVs accordingly.
     *
     * @param rawCV The raw CV specification to update with dependent CVs.
     * @param value The string containing dependent CV names, separated by
     * commas.
     */
    void CVFileCvsSection::parseDependentCVs(
        RawCVSpec         &rawCV,
        const std::string &value
    )
    {
        std::vector<CVLabel> dependentCVNames;
        std::stringstream    stream(value);
        std::string          name;

        while (std::getline(stream, name, ','))
        {
            if (!name.empty())
                dependentCVNames.emplace_back(name);
        }

        rawCV.dependentCVs.setByUser(dependentCVNames);
    }

    /**
     * @brief Checks the dependent CVs for a given raw CV specification.
     *
     * This function performs various checks on the dependent CVs associated
     * with a raw CV, including verifying the number of dependent CVs and
     * ensuring that each dependent CV exists in the registry.
     *
     * @param rawCV The raw CV specification to check.
     * @param registry The registry containing all known raw CV specifications.
     */
    void CVFileCvsSection::checkDependentCVs(
        const RawCVSpec        &rawCV,
        const RawCVSpecManager &registry
    )
    {
        switch (rawCV.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
                if (rawCV.dependentCVs.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: dependent CVs specified for CV {} of "
                            "type {} where it is not applicable",
                            rawCV.lineNumber,
                            rawCV.label.toString(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                break;
            case CVType::DifferenceCV:
                if (!rawCV.massWeighted.isSetBySomeone())
                {
                    throw exc::CVFileException(
                        std::format(
                            "Line {}: mass weighting not specified for CV {} "
                            "of "
                            "type {} where it is required",
                            rawCV.lineNumber,
                            rawCV.label.toString(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                _checkNumberOfDependentCVs(rawCV, rawCV.dependentCVs.get());
                _checkDependentCVs(rawCV, rawCV.dependentCVs.get(), registry);
                _checkCyclicDependencies(rawCV, registry);
                break;
        }
    }

    /**
     * @brief Checks the number of dependent CVs for a given raw CV
     * specification.
     *
     * This function verifies that the number of dependent CVs specified for a
     * raw CV matches the expected count based on the CV type. It throws an
     * exception if the number of dependent CVs is incorrect.
     *
     * @param rawCV The raw CV specification to check.
     * @param dependentCVNames The list of dependent CV names to validate.
     */
    void CVFileCvsSection::_checkNumberOfDependentCVs(
        const RawCVSpec            &rawCV,
        const std::vector<CVLabel> &dependentCVNames
    )
    {
        switch (rawCV.type)
        {
            case CVType::Distance:
            case CVType::Angle:
            case CVType::Dihedral:
            case CVType::GyrationRadius:
                throw exc::InternalException(
                    std::format(
                        "Line {}: dependent CVs specified for CV {} of "
                        "type {} where it is not applicable",
                        rawCV.lineNumber,
                        rawCV.label.toString(),
                        CVTypeMeta::toString(rawCV.type)
                    )
                );
                break;
            case CVType::DifferenceCV:
                if (dependentCVNames.size() != 2)
                {
                    throw exc::InternalException(
                        std::format(
                            "Line {}: dependent CVs for CV {} of type {} must "
                            "contain exactly 2 entries",
                            rawCV.lineNumber,
                            rawCV.label.toString(),
                            CVTypeMeta::toString(rawCV.type)
                        )
                    );
                }
                break;
        }
    }

    /**
     * @brief Checks the existence of dependent CVs in the registry for a given
     * raw CV.
     *
     * This function iterates through the list of dependent CV names and
     * verifies that each one exists in the provided registry. It throws an
     * exception if any dependent CV is not found.
     *
     * @param rawCV The raw CV specification to check.
     * @param dependentCVNames The list of dependent CV names to validate.
     * @param registry The registry containing all known raw CV specifications.
     */
    void CVFileCvsSection::_checkDependentCVs(
        const RawCVSpec            &rawCV,
        const std::vector<CVLabel> &dependentCVNames,
        const RawCVSpecManager     &registry
    )
    {
        for (const auto &cvName : dependentCVNames)
        {
            if (!registry.contains(cvName))
            {
                throw exc::CVFileException(
                    std::format(
                        "Line {}: dependent CV {} for CV {} of type {} not "
                        "found in registry",
                        rawCV.lineNumber,
                        cvName.toString(),
                        rawCV.label.toString(),
                        CVTypeMeta::toString(rawCV.type)
                    )
                );
            }
        }
    }

    /**
     * @brief Checks for cyclic dependencies for a given raw CV using the
     * registry.
     *
     * This function initializes the necessary data structures and delegates
     * the actual cyclic dependency check to the registry.
     *
     * @param rawCV The raw CV specification to check.
     * @param registry The registry containing all known raw CV specifications.
     */
    void CVFileCvsSection::_checkCyclicDependencies(
        const RawCVSpec        &rawCV,
        const RawCVSpecManager &registry
    )
    {
        std::unordered_set<CVLabel> done;
        std::vector<CVLabel>        path;
        registry.checkCyclicDependencies(rawCV, done, path);
    }
}   // namespace input::cv
