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

#ifndef INPUT__M_SHAKE_READER_HPP
#define INPUT__M_SHAKE_READER_HPP

#include <cstddef>
#include <fstream>
#include <mstd/types.hpp>
#include <string>
#include <vector>

namespace constraints
{
    class MShakeReference;   // forward declaration
    class Constraints;       // forward declaration
}   // namespace constraints

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

struct Settings;   // forward declaration

namespace input::mShake
{
    void readMShake(
        const Settings           &settings,
        constraints::Constraints &constraints,
        molsys::SimulationBox    &simulationBox
    );

    /**
     * @class MShakeReader
     *
     * @brief Reads a mShake file
     *
     */
    class MShakeReader
    {
       private:
        size_t        _lineNumber = 0;
        std::string   _fileName;
        std::ifstream _fp;

        mstd::ConstRef<Settings>            _settings;
        mstd::Ref<constraints::Constraints> _constraints;
        mstd::Ref<molsys::SimulationBox>    _simulationBox;

       public:
        explicit MShakeReader(
            const Settings           &settings,
            constraints::Constraints &constraints,
            molsys::SimulationBox    &simulationBox,
            std::string               fileName
        );

        void read();
        void processCommentLine(
            std::string                  &line,
            constraints::MShakeReference &mShakeReference
        );
        void processAtomLines(
            std::vector<std::string>     &lines,
            constraints::MShakeReference &mShakeReference
        );

        [[nodiscard]] std::string getFileName() const;
    };
}   // namespace input::mShake

#endif   // INPUT__M_SHAKE_READER_HPP
