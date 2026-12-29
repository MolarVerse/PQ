#include "fileInfo.hpp"

/**
 * @brief Constructs an EnergyLikeFileInfo object with the specified file
 * classification and RPMD flag.
 *
 * @param fileClassification_ The classification of the energy-like file.
 * @param rpmd_ Indicates whether the file is related to RPMD.
 */
EnergyLikeFileInfo::EnergyLikeFileInfo(
    EnergyLikeFile fileClassification_,
    bool           rpmd_
)
    : FileInfoBase{}, fileClassification(fileClassification_), rpmd(rpmd_)
{
}

/**
 * @brief Constructs a TrajFileInfo object with the specified trajectory format,
 * content, and RPMD flag.
 *
 * @param trajFormat_ The format of the trajectory file.
 * @param content_ The content type of the trajectory file.
 * @param rpmd_ Indicates whether the file is related to RPMD.
 */
TrajFileInfo::TrajFileInfo(
    TrajectoryFormat trajFormat_,
    Content          content_,
    bool             rpmd_
)
    : FileInfoBase{}, trajFormat(trajFormat_), content(content_), rpmd(rpmd_)
{
}

/**
 * @brief Constructs a RestartFileInfo object with the specified RPMD flag.
 *
 * @param rpmd_ Indicates whether the file is related to RPMD.
 */
RestartFileInfo::RestartFileInfo(bool rpmd_) : FileInfoBase{}, rpmd(rpmd_) {}

/**
 * @brief retrieves the file type of the given file info
 *
 * @param fileInfo the file info whose file type is to be retrieved
 * @return the file type associated with the file info
 */
const mstd::FileType& getFileType(const FileInfo& fileInfo)
{
    return std::visit(
        [](const auto& info) -> const mstd::FileType& { return info.fileType; },
        fileInfo
    );
}
