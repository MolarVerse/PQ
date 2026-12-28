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

#ifndef SETUP__OUTPUT_FILES_SETUP_HPP
#define SETUP__OUTPUT_FILES_SETUP_HPP

#include <mstd/types.hpp>
namespace engine
{
    class EngineOutput;   // forward declaration
}   // namespace engine

struct Settings;   // forward declaration

namespace setup
{
    void setupOutputFiles(
        const Settings       &settings,
        engine::EngineOutput &engineOutput
    );

    /**
     * @class OutputFilesSetup
     *
     * @brief Class to setup the output file names
     *
     */
    class OutputFilesSetup
    {
       private:
        mstd::ConstRef<Settings>        _settings;
        mstd::Ref<engine::EngineOutput> _engineOutput;

       public:
        explicit OutputFilesSetup(
            const Settings       &settings,
            engine::EngineOutput &engineOutput
        );

        void setup();
    };

}   // namespace setup

#endif   // SETUP__OUTPUT_FILES_SETUP_HPP
