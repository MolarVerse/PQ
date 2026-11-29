#ifndef SETTINGS__OUTPUT_FILE_SETTINGS_TPP
#define SETTINGS__OUTPUT_FILE_SETTINGS_TPP

#include "outputFileSettings.hpp"

/**
 * @brief Default constructor for FileSetting
 *
 * Registers the file with the FileSettingsManager
 */
template <mstd::Tag Name>
FileSetting<Name>::FileSetting()
{
    FileSettingsManager::get().registerFile(this);
}

/**
 * @brief Constructor for FileSetting that takes a file as input
 *
 * Registers the file with the FileSettingsManager
 */
template <mstd::Tag Name>
FileSetting<Name>::FileSetting(const mstd::File &file)
    : Setting<mstd::File, Name>(file)
{
    FileSettingsManager::get().registerFile(this);
}

/**
 * @brief Destructor for FileSetting
 *
 * Ensures proper cleanup and deregistration if necessary.
 */
template <mstd::Tag Name>
FileSetting<Name>::~FileSetting()
{
    FileSettingsManager::get().unregisterFile(this);
}

/**
 * @brief Retrieves the file if it has been set
 *
 * @return std::optional containing the file if set, std::nullopt otherwise
 */
template <mstd::Tag Name>
std::optional<mstd::File> FileSetting<Name>::getIfSet() const
{
    if (this->isSetBySomeone())
    {
        return this->get();
    }

    return std::nullopt;
}

#endif   // SETTINGS__OUTPUT_FILE_SETTINGS_TPP
