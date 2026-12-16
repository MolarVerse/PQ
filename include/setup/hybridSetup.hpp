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

#ifndef SETUP__HYBRID_SETUP_HPP
#define SETUP__HYBRID_SETUP_HPP

#include <mstd/types.hpp>

#include "enums/qm.hpp"
namespace engine
{
    class Engine;   // forward declaration
}   // namespace engine

namespace molsys
{
    class SimulationBox;   // forward declaration
}   // namespace molsys

struct Settings;   // forward declaration
namespace setup
{
    void setupHybrid(
        const Settings        &settings,
        molsys::SimulationBox &simulationBox
    );

    /**
     * @class HybridSetup
     *
     * @brief Setup Hybrid calculations e.g. QM/MM
     *
     */
    class HybridSetup
    {
       private:
        mstd::ConstRef<Settings>         _settings;
        mstd::Ref<molsys::SimulationBox> _simulationBox;

       public:
        explicit HybridSetup(
            const Settings        &settings,
            molsys::SimulationBox &simulationBox
        );

        void        setup();
        static void validateQMMethod(QMMethod qmMethod);
        void        setupInnerRegionCenter();
        void        setupForcedCoreList();
        void        setupForcedLayerList();
        void        setupForcedOuterList();
        void        checkZoneRadii();
        void        validateQMChargeSettings();
        void        validateQMReferenceEnergies();
        void        setupWriteInfo() const;
    };

}   // namespace setup

#endif   // SETUP__HYBRID_SETUP_HPP
