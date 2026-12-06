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
    BiasSection::BiasSection(std::string fileName, RawBiasSpecManager &registry)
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

    template <>
    std::string BiasSection::_getKeyValueAndErase(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        if (!keyValueMap.contains(key))
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: missing required key '{}' for {}",
                    lineNumber,
                    key,
                    context
                )
            );
        }
        const auto &value = keyValueMap.at(key);
        keyValueMap.erase(key);
        return value;
    }

    template <>
    double BiasSection::_getKeyValueAndErase(
        std::unordered_map<std::string, std::string> &keyValueMap,
        const std::string                            &key,
        const std::string                            &context,
        size_t                                        lineNumber
    ) const
    {
        const auto valueStr = _getKeyValueAndErase<std::string>(
            keyValueMap,
            key,
            context,
            lineNumber
        );
        try
        {
            return std::stod(valueStr);
        }
        catch (const std::exception &)
        {
            throw exc::CVFileException(
                std::format(
                    "Line {}: invalid value '{}' for {}",
                    lineNumber,
                    valueStr,
                    context
                )
            );
        }
    }

    void BiasSection::_parseHarmonicBias(
        std::unordered_map<std::string, std::string> keyValueMap,
        size_t                                       lineNumber
    ) const
    {
        const auto *context = "harmonic bias";
        const auto  cvLabel = CVLabel{_getKeyValueAndErase<std::string>(
            keyValueMap,
            "cv",
            context,
            lineNumber
        )};

        const auto target = _getKeyValueAndErase<double>(
            keyValueMap,
            "target",
            context,
            lineNumber
        );

        const auto forceConstant =
            _getKeyValueAndErase<double>(keyValueMap, "k", context, lineNumber);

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
            RawHarmonicSpec{
                .cv         = cvLabel,
                .target     = target,
                .k          = forceConstant,
                .lineNumber = lineNumber
            }
        );
    }
}   // namespace input::cv
