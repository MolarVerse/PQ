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

#ifndef QM__ASE__ASE_QM_RUNNER_HPP
#define QM__ASE__ASE_QM_RUNNER_HPP

#include <mstd/units.hpp>

#include "qmRunner.hpp"

namespace pybind11
{
    class object;
}   // namespace pybind11

namespace QM
{
    /**
     * @brief AseQMRunner inherits from QMRunner
     *
     */
    class AseQMRunner : public QMRunner
    {
       private:
        mstd::quantity<mstd::units::eV> _energy;

        struct AseInterface;
        std::unique_ptr<AseInterface> _ase;

       public:
        explicit AseQMRunner(const QMSettings &settings);
        ~AseQMRunner() override;

        void run(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            molsys::Periodicity         per,
            const FileSettings & /*fileSettings*/,
            const HybridSettings & /*hybridSettings*/
        ) override;

        [[nodiscard]] bool hasStress() const override;

        void buildAseAtoms(const molsys::SimulationBox &);
        void execute();

        void collectData(
            molsys::SimulationBox &,
            physicalData::PhysicalData &
        ) const;
        void collectForces(molsys::SimulationBox &) const;
        void collectEnergy(physicalData::PhysicalData &) const;
        void collectStress(
            const molsys::SimulationBox &,
            physicalData::PhysicalData &
        ) const;

       protected:
        void _setAseCalculator(const pybind11::object &calculator);
    };

}   // namespace QM

#endif   // QM__ASE__ASE_QM_RUNNER_HPP
