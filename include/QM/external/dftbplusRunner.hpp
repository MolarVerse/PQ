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

#ifndef QM__EXTERNAL__DFTBPLUS_RUNNER_HPP
#define QM__EXTERNAL__DFTBPLUS_RUNNER_HPP

#include "externalQMRunner.hpp"

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

namespace molsys
{
    class Box;   // forward declaration
}   // namespace molsys

class FileSettings;   // forward declaration

namespace QM
{
    /**
     * @class DFTBPlusRunner
     *
     * @brief class for running DFTB+ inheriting from ExternalQMRunner
     *
     */
    class DFTBPlusRunner : public ExternalQMRunner
    {
       private:
        bool _isFirstExecution = true;
        bool _usePointCharges  = false;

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

        void _writePointChargeFile(
            const molsys::SimulationBox &simulationBox,
            const std::string           &pointChargeFileName
        ) override;

        void _readStressTensor(
            const molsys::Box          &box,
            physicalData::PhysicalData &physicalData,
            const std::string          &stressFileName
        ) override;
    };
}   // namespace QM

#endif   // QM__EXTERNAL__DFTBPLUS_RUNNER_HPP
