/*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
******************************************************************************/

#include "output.hpp"

#include <filesystem>
#include <format>
#include <fstream>

#include "exceptions.hpp"

namespace out
{

    /**
     * @brief Construct a new Output object
     *
     * @param filename name of the output file
     */
    Output::Output(std::string filename) : _fileName(std::move(filename)) {}

    /**
     * @brief Destroy the Output object
     *
     * Closes the output file if it is open.
     */
    Output::~Output() { close(); }

    /**
     * @brief Get the file pointer and open the file if it is not already open
     *
     * @return reference to the file pointer
     *
     * @throw InputFileException if the file cannot be opened
     */
    std::ofstream &Output::_getFilePointerAndOpen()
    {
        if (!_fp.is_open())
            _openFile();
        return _fp;
    }

    /**
     * @brief whether the output file is currently open
     *
     * @return true if the file is open
     */
    bool Output::_isOpen() const { return _fp.is_open(); }

    /**
     * @brief Opens the output file
     *
     * @throw InputFileException if file cannot be opened
     *
     */
    void Output::_openFile()
    {
        _fp.open(_fileName);

        if (!_fp.is_open())
            throw exc::InputFileException(
                "Could not open file - filename = " + _fileName
            );
    }

    /**
     * @brief replace the whole file with content, so that it is either the
     * old or the new file even if PQ stops while writing
     *
     * @details content is written to the file name plus ".tmp", which is
     * renamed over the file; a rename within one directory is atomic
     *
     * @param content
     *
     * @throw InputFileException if the temporary file cannot be written
     */
    void Output::_replaceFile(std::string_view content)
    {
        const auto tmpName = _fileName + ".tmp";

        _fp.close();

        {
            std::ofstream tmp(tmpName);
            tmp << content;
            tmp.close();

            if (!tmp)
                throw exc::InputFileException(
                    "Could not write file - filename = " + tmpName
                );
        }

        std::filesystem::rename(tmpName, _fileName);
    }

    /**
     * @brief Write the shared trajectory frame comment
     *
     * @param step simulation step
     * @param includeMetadata whether to include metadata in the comment
     */
    void Output::_writeComment(size_t step, bool includeMetadata)
    {
        if (includeMetadata)
            _fp << std::format("# step = {}\n", step);
        else
            _fp << '\n';
    }

    /**
     * @brief Write the shared trajectory force comment
     *
     * @param step simulation step
     * @param totalForce total force acting on the system
     * @param includeMetadata whether to include metadata in the comment
     */
    void Output::_writeForceComment(
        size_t step,
        double totalForce,
        bool   includeMetadata
    )
    {
        _fp << _formatForceComment(step, totalForce, includeMetadata);
    }

    /**
     * @brief Formats the shared trajectory force comment
     *
     * @param step simulation step
     * @param totalForce total force acting on the system
     * @param includeMetadata whether to include metadata in the formatted
     * comment
     * @return formatted force comment
     */
    std::string Output::_formatForceComment(
        size_t step,
        double totalForce,
        bool   includeMetadata
    )
    {
        const auto stepMetadata =
            includeMetadata ? std::format("step = {}; ", step) : "";

        return format(
            "# {}Total force = {:.5e} kcal/mol/Angstrom\n",
            stepMetadata,
            totalForce
        );
    }

    /**
     * @brief Closes the output file
     *
     */
    void Output::close() { _fp.close(); }

    /**
     * @brief get filename
     *
     * @return string
     */
    std::string Output::getFilename() const { return _fileName; }

}   // namespace out
