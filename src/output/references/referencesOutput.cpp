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

#include "referencesOutput.hpp"

#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "executablePath.hpp"
#include "referenceSettings.hpp"

#define REFERENCES_PATH_ _REFERENCES_PATH_

namespace references
{

    namespace
    {
        std::filesystem::path referenceFilesPath()
        {
            auto installedPath = utilities::installedDataPath("references");
            if (std::filesystem::is_directory(installedPath))
                return installedPath;

            const auto buildPath = std::filesystem::path(REFERENCES_PATH_);
            if (std::filesystem::is_directory(buildPath))
                return buildPath;

            throw std::runtime_error("PQ reference data could not be found");
        }

        void renderReferenceFile(
            const std::filesystem::path &path,
            std::ostream                &output
        )
        {
            if (!std::filesystem::is_regular_file(path))
            {
                throw std::runtime_error(
                    std::format(
                        "PQ reference file \"{}\" could not be found",
                        path.string()
                    )
                );
            }

            std::ifstream referenceFile(path);
            if (!referenceFile.is_open())
            {
                throw std::runtime_error(
                    std::format(
                        "Could not open PQ reference file \"{}\"",
                        path.string()
                    )
                );
            }

            std::string line;
            while (getline(referenceFile, line)) output << line << '\n';

            if (referenceFile.bad())
            {
                throw std::runtime_error(
                    std::format(
                        "Could not read PQ reference file \"{}\"",
                        path.string()
                    )
                );
            }

            output << "\n\n";
        }
    }   // namespace

    /**
     * @brief constructs a ReferencesOutput object with the given reference
     * settings
     *
     */
    ReferencesOutput::ReferencesOutput(
        const ReferenceSettings &referenceSettings
    )
        : _referenceSettings(referenceSettings)
    {
    }

    /**
     * @brief writes the references file
     *
     */
    void ReferencesOutput::writeReferencesFile(
        const std::string &referenceFileName
    ) const
    {
        const auto sourceDirectory = referenceFilesPath();

        std::ostringstream rendered;

        std::string text = R"(
########################################################################
#                                                                      #
#  This file contains all references to the software and theory used.  #
#                                                                      #
########################################################################
)";
        rendered << text << '\n';

        renderReferenceFile(
            sourceDirectory / ReferenceFiles::PQ_FILE,
            rendered
        );
        for (const auto &refFileName :
             _referenceSettings->get_referenceFileNames())
            renderReferenceFile(sourceDirectory / refFileName, rendered);

        text = R"(
########################################################################
#                                                                      #
#                            BIBTEX ENTRIES                            #
#                                                                      #
########################################################################
)";
        rendered << '\n' << text << '\n';

        renderReferenceFile(
            sourceDirectory /
                (static_cast<std::string>(ReferenceFiles::PQ_FILE) + ".bib"),
            rendered
        );
        for (const auto &bibFileName :
             _referenceSettings->get_bibtexFileNames())
            renderReferenceFile(sourceDirectory / bibFileName, rendered);

        std::ofstream output(referenceFileName);
        if (!output.is_open())
        {
            throw std::runtime_error(
                std::format(
                    "Could not open reference output file \"{}\"",
                    referenceFileName
                )
            );
        }

        output << rendered.str();
        output.close();
        if (!output)
        {
            throw std::runtime_error(
                std::format(
                    "Could not write reference output file \"{}\"",
                    referenceFileName
                )
            );
        }
    }

}   // namespace references
