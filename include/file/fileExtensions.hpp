#ifndef FILE__FILE_EXTENSIONS_HPP
#define FILE__FILE_EXTENSIONS_HPP

#include <string>

#include "fileInfo.hpp"

/**
 * @brief struct containing all default file names
 *
 */
class DefaultFiles
{
   public:
    static constexpr auto prefix = "default";

    [[nodiscard]]
    static std::string getExtension(const FileInfo &file);

    [[nodiscard]]
    static std::string getDefaultFileName(const FileInfo &file);
};

#endif   // FILE__FILE_EXTENSIONS_HPP
