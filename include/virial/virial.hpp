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

#ifndef VIRIAL__VIRIAL_HPP
#define VIRIAL__VIRIAL_HPP

#include "units/unit_types.hpp"

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

class ManostatSettings;   // forward declaration

namespace virial
{
    [[nodiscard]]
    VirialPerMol calculateQMVirial(const molsys::SimulationBox&);

    [[nodiscard]]
    VirialPerMol calculateVirial(molsys::SimulationBox&);

    [[nodiscard]]
    VirialPerMol intraMolecularVirialCorrection(
        const molsys::SimulationBox&,
        const ManostatSettings&
    );
}   // namespace virial

#endif   // VIRIAL__VIRIAL_HPP
