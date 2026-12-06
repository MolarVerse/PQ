#include "input/cvFileReader/utils.hpp"

#include "exceptions.hpp"
#include "stringUtilities.hpp"

namespace input::cv
{
    /**
     * Parses a line of key-value pairs separated by '='.
     *
     * @param lineElements The elements of the line to parse.
     * @param lineNumber The line number for error reporting.
     * @return A map of key-value pairs.
     * @throws std::runtime_error if any element does not contain '='.
     */
    std::unordered_map<std::string, std::string> parseKeyValueLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    )
    {
        std::unordered_map<std::string, std::string> result;
        for (const auto &element : lineElements)
        {
            const auto pos = element.find('=');
            if (pos == std::string::npos)
            {
                throw exc::CVFileException(
                    std::format(
                        "Invalid key-value pair '{}' at line {}",
                        element,
                        lineNumber
                    )
                );
            }
            const auto key =
                utilities::toLowerAndReplaceDashesCopy(element.substr(0, pos));
            const auto value = element.substr(pos + 1);

            if (key.empty())
            {
                throw exc::CVFileException(
                    std::format(
                        "Empty key in key-value pair '{}' at line {}",
                        element,
                        lineNumber
                    )
                );
            }

            if (result.contains(key))
            {
                throw exc::CVFileException(
                    std::format(
                        "Duplicate key '{}' in key-value pair '{}' at line {}",
                        key,
                        element,
                        lineNumber
                    )
                );
            }

            result[key] = value;
        }
        return result;
    }
}   // namespace input::cv
