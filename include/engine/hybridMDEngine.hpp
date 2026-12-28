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

#ifndef ENGINE__HYBRID_MD_ENGINE_HPP
#define ENGINE__HYBRID_MD_ENGINE_HPP

#include <unordered_set>

#include "mdEngine.hpp"
#include "qmCapableEngine.hpp"

namespace molsys
{
    class Atom;
}   // namespace molsys

namespace engine
{
    /**
     * @brief HybridMDEngine
     *
     * @details This class is a pure virtual class that inherits from MDEngine
     * and QMCapableEngine and is used to implement the Hybrid MD engine
     * backbone that can run in general combinations of MM and QM engines.
     *
     */
    class HybridMDEngine : public MDEngine, public QMCapableEngine
    {
       public:
        explicit HybridMDEngine(
            const Settings&      settings,
            EngineData&          engineData,
            MDEngineData&        mdEngineData,
            QMCapableEngineData& qmCapableEngineData
        );

        ~HybridMDEngine() override;

        void calculateForces() override = 0;

       protected:
        void _combineInnerOuterForces();

        void _addCurrentForcesToInnerAndReset(
            std::vector<std::shared_ptr<molsys::Atom>>& atoms
        );
        void _addScaledCurrentForcesToInnerAndReset(
            std::vector<std::shared_ptr<molsys::Atom>>& atoms,
            double                                      globalSmF
        );

        void _addCurrentForcesToOuterAndReset(
            std::vector<std::shared_ptr<molsys::Atom>>& atoms
        );
        void _addScaledCurrentForcesToOuterAndReset(
            std::vector<std::shared_ptr<molsys::Atom>>& atoms,
            double                                      globalSmF
        );

        void _scaleSmoothingMoleculeForcesInner();
        void _scaleSmoothingMoleculeForcesOuter();

        [[nodiscard]]
        static std::unordered_set<size_t> _generateInactiveSmoothingMoleculeSet(
            size_t bitPattern,
            size_t totalMolecules
        );

        [[nodiscard]]
        static size_t _numberOfSmoothingConfigurations(
            size_t nSmoothingMolecules
        );

        [[nodiscard]]
        double _calculateGlobalSmoothingFactor(
            const std::unordered_set<size_t>& inactiveForInnerCalcMolecules
        ) const;
    };

}   // namespace engine

#endif   // ENGINE__HYBRID_MD_ENGINE_HPP
