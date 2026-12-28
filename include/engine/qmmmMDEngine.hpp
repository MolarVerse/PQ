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

#ifndef ENGINE__QMMM_MD_ENGINE_HPP
#define ENGINE__QMMM_MD_ENGINE_HPP

#include "hybridMDEngine.hpp"
#include "randomNumberGenerator.hpp"

class QMMMEnergiesTest;   // forward declaration for friend

namespace molsys
{
    class Molecule;   // forward declaration
}   // namespace molsys

namespace engine
{
    /**
     * @brief class QMMMMDEngine
     *
     * @details This class is a class that inherits from HybridMDEngine
     * and is used to implement the QM/MM MD engine.
     *
     */
    class QMMMMDEngine : public HybridMDEngine
    {
       private:
        rng::RandomNumberGenerator                  _rng;
        std::unique_ptr<physicalData::PhysicalData> _qmmmPhysicalData;

       public:
        explicit QMMMMDEngine(
            const Settings      &settings,
            EngineData          &engineData,
            MDEngineData        &mdEngineData,
            QMCapableEngineData &qmCapableEngineData
        );

        ~QMMMMDEngine() override;

        void calculateForces() override;

       private:
        void _applySmoothing();
        void _applyExactSmoothing();
        void _applyHotspotSmoothing();

        void _moltypeCheck();
        void _setNumberOfQMAtoms();
        void _calculateQMReferenceEnergy();

        void _scaleAndAccumulateEnergies(double globalSmF);
        void _moveEnergiesToPhysicalData();

        void _calculateQMMMForces();

        friend class ::QMMMEnergiesTest;   // for testing private methods

        void _distributeSmoothingMolQMForces();

        [[nodiscard]]
        std::vector<double> _getRandomWeights(
            const std::vector<std::reference_wrapper<molsys::Molecule>>
                &recipientMolecules
        );
    };

}   // namespace engine

#endif   // ENGINE__QMMM_MD_ENGINE_HPP
