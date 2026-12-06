#ifndef INPUT__CV_FILE_READER__UTILS_HPP
#define INPUT__CV_FILE_READER__UTILS_HPP

#include <string>
#include <unordered_map>
#include <vector>

namespace input::cv
{
    std::unordered_map<std::string, std::string> parseKeyValueLine(
        const std::vector<std::string> &lineElements,
        size_t                          lineNumber
    );
}

#endif   // INPUT__CV_FILE_READER__UTILS_HPP
