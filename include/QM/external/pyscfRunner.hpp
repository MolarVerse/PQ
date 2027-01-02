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

#ifndef QM__EXTERNAL__PYSCF_RUNNER_HPP
#define QM__EXTERNAL__PYSCF_RUNNER_HPP

#include "externalQMRunner.hpp"

namespace QM
{
    /**
     * @class PySCFRunner
     *
     * @brief class for running PySCF inheriting from ExternalQMRunner
     *
     */
    class PySCFRunner : public ExternalQMRunner
    {
       public:
        using ExternalQMRunner::ExternalQMRunner;
        void execute(
            const molsys::SimulationBox &simulationBox,
            const FileSettings          &fileSettings,
            const HybridSettings        &hybridSettings
        ) override;

        [[nodiscard]] bool hasStress() const override;

       private:
        void _writeCoordsFile(
            const molsys::SimulationBox &simulationBox
        ) override;
    };

}   // namespace QM

#endif   // QM__EXTERNAL__PYSCF_RUNNER_HPP
