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

#ifndef INPUT__INPUT_FILE_PARSER__FILES_INPUT_PARSER_HPP
#define INPUT__INPUT_FILE_PARSER__FILES_INPUT_PARSER_HPP

#include <mstd/types.hpp>

#include "inputFileParser.hpp"

class FileSettings;
class GeneralSettings;

namespace input
{
    /**
     * @brief FilesInputParser inherits from InputFileParser
     *
     * @details Parses all input file commands related to input files
     *
     */
    class FilesInputParser : public InputFileParser
    {
        bool                       _validateFilePaths;
        mstd::Ref<FileSettings>    _fileSettings;
        mstd::Ref<GeneralSettings> _generalSettings;

       public:
        explicit FilesInputParser(
            bool             validateFilePaths,
            FileSettings&    fileSettings,
            GeneralSettings& generalSettings
        );

        void addIntraNonBondedFileKey();
        void addTopologyFileKey();
        void addParameterFileKey();
        void addStartFileKey();
        void addRingPolymerStartFileKey();
        void addMoldescriptorFileKey();
        void addGuffDatFileKey();
        void addGuffPathKey();
        void addMShakeFileKey();
        void addDFTBFileKey();
        void addTMFileKey();
        void addOrcaFileKey();
        void addCp2kFileKey();
        void addCVFileKey();
    };

}   // namespace input

#endif   // INPUT__INPUT_FILE_PARSER__FILES_INPUT_PARSER_HPP
