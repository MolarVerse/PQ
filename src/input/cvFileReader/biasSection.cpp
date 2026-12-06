#include "input/cvFileReader/biasSection.hpp"

#include "cvs/bias/biasSpec.hpp"
#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "input/cvFileReader/utils.hpp"
#include "stringUtilities.hpp"

namespace input::cv
{
    /**
     * Constructor for BiasSection.
     *
     * @param fileName The name of the file being processed.
     * @param registry Reference to the BiasSpecManager registry.
     */
    BiasSection::BiasSection(
        std::string            fileName,
        ::cv::BiasSpecManager &registry
    )
        : BeginEndSection<ExceptionType::CVFileError>(std::move(fileName)),
          _registry(registry)
    {
    }

    /**
     * Returns the title of the section.
     *
     * @return The title of the section as a string.
     */
    std::string BiasSection::getTitle() const { return "bias"; }

    void BiasSection::_processSection(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    ) const
    {
        if (lineElements.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Empty line encountered in bias section at line {}",
                    lineNumber
                )
            );
        }

        const auto biasOpt =
            BiasTypeMeta::from_stringCaseInsensitive(lineElements[0]);

        if (!biasOpt)
        {
            throw exc::CVFileException(
                std::format(
                    "Invalid bias type '{}' encountered in bias section at "
                    "line {}",
                    lineElements[0],
                    lineNumber
                )
            );
        }

        const auto &keyValueMap = parseKeyValueLine(
            std::vector<std::string>(
                lineElements.begin() + 1,
                lineElements.end()
            ),
            lineNumber
        );

        switch (*biasOpt)
        {
            case BiasType::Harmonic:
                _parseHarmonicBias(keyValueMap, lineNumber);
                break;
        }
    }

    void BiasSection::_parseHarmonicBias(
        std::unordered_map<std::string, std::string> keyValueMap,
        size_t                                       lineNumber
    ) const
    {
        const auto *cvLabelKey = "cv";
        if (!keyValueMap.contains(cvLabelKey))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for harmonic bias",
                    lineNumber,
                    cvLabelKey
                )
            );
        }
        const auto &cvLabelValue = CVLabel{keyValueMap.at(cvLabelKey)};
        keyValueMap.erase(cvLabelKey);

        const auto *targetValueKey = "target";
        if (!keyValueMap.contains(targetValueKey))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for harmonic bias",
                    lineNumber,
                    targetValueKey
                )
            );
        }
        const auto &targetValueStr = keyValueMap.at(targetValueKey);
        keyValueMap.erase(targetValueKey);

        double targetValue = 0;

        try
        {
            targetValue = std::stod(targetValueStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid target value '{}' for harmonic bias",
                    lineNumber,
                    targetValueStr
                )
            );
        }

        const auto *forceConstantKey = "k";
        if (!keyValueMap.contains(forceConstantKey))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for harmonic bias",
                    lineNumber,
                    forceConstantKey
                )
            );
        }
        const auto &forceConstantStr = keyValueMap.at(forceConstantKey);
        keyValueMap.erase(forceConstantKey);

        double forceConstant = 0;
        try
        {
            forceConstant = std::stod(forceConstantStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid force constant '{}' for harmonic bias",
                    lineNumber,
                    forceConstantStr
                )
            );
        }

        if (!keyValueMap.empty())
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: unexpected keys found in harmonic bias "
                    "specification: {}",
                    lineNumber,
                    utilities::toString(keyValueMap)
                )
            );
        }

        _registry->add(
            ::cv::RawHarmonicSpec{cvLabelValue, targetValue, forceConstant}
        );
    }
}   // namespace input::cv
