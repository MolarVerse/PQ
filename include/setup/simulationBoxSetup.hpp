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

#ifndef SETUP__SIMULATION_BOX_SETUP_HPP
#define SETUP__SIMULATION_BOX_SETUP_HPP

#include <mstd/types.hpp>

namespace physicalData
{
    class PhysicalData;   // forward declaration
}   // namespace physicalData

struct Settings;

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

namespace setup
{
    void setupSimulationBox(
        const Settings             &settings,
        physicalData::PhysicalData &physicalData,
        molsys::SimulationBox      &simulationBox
    );

    /**
     * @class SetupSimulationBox
     *
     * @brief Setup simulation box
     *
     */
    class SimulationBoxSetup
    {
       private:
        mstd::ConstRef<Settings>              _settings;
        mstd::Ref<molsys::SimulationBox>      _simulationBox;
        mstd::Ref<physicalData::PhysicalData> _physicalData;
        static inline bool                    _zeroVelocities = false;

       public:
        explicit SimulationBoxSetup(
            const Settings             &settings,
            physicalData::PhysicalData &physicalData,
            molsys::SimulationBox      &simulationBox
        );

        void setup();

        void setAtomNames();
        void setAtomTypes();
        void setExternalVDWTypes();
        void setPartialCharges();

        void setAtomMasses();
        void setAtomicNumbers();

        void calculateTotalCharge();

        void checkBoxSettings();
        void checkRcCutoff();

        void checkZeroVelocities();
        void initVelocities();

        void writeSetupInfo() const;

        /***************************
         * standard setter methods *
         ***************************/

        static void setZeroVelocities(bool zeroVelocities);

        /***************************
         * standard getter methods *
         ***************************/

        [[nodiscard]] static bool getZeroVelocities();
    };

}   // namespace setup

#endif   // SETUP__SIMULATION_BOX_SETUP_HPP
