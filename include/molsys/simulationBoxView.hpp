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

#ifndef MOLSYS__SIMULATION_BOX_VIEW_HPP
#define MOLSYS__SIMULATION_BOX_VIEW_HPP

#include "molView.hpp"
#include "molecule.hpp"
#include "views.hpp"

namespace molsys
{
    /**
     * @class SimulationBoxView
     *
     * @brief CRTP based class for all kind of views on atoms, molecules, and
     * other components within a simulation box.
     *
     */
    template <typename Derived>
    class SimulationBoxView
    {
       public:
        [[nodiscard]] decltype(auto) getActiveAtoms();
        [[nodiscard]] decltype(auto) getActiveAtoms() const;

        [[nodiscard]] decltype(auto) getActiveAtomicNumbers() const;

        [[nodiscard]] auto getMolViews();
        [[nodiscard]] auto getMolViews() const;

        [[nodiscard]] auto getActiveMolecules();
        [[nodiscard]] auto getActiveMolecules() const;

        [[nodiscard]] auto getMoleculesInsideZone(HybridZone zone) const;
        [[nodiscard]] auto getMoleculesInsideZone(HybridZone zone);

        [[nodiscard]] auto getMoleculesOutsideZone(HybridZone zone) const;
        [[nodiscard]] auto getMoleculesOutsideZone(HybridZone zone);

        [[nodiscard]] auto getInactiveMolecules();
        [[nodiscard]] auto getInactiveMolecules() const;

        [[nodiscard]] auto getWaterTypeMolViews();
        [[nodiscard]] auto getWaterTypeMolViews() const;

        [[nodiscard]] auto getAtomsNew();
        [[nodiscard]] auto getAtomsNew() const;

       private:
        [[nodiscard]] auto& _getMolecules() const;
        [[nodiscard]] auto& _getMolecules();

        [[nodiscard]] auto _getWaterTypeMolecules();
        [[nodiscard]] auto _getWaterTypeMolecules() const;
    };

    /**
     * @brief Get the Atoms vector reference
     *
     * @return const auto& a reference to the atoms vector
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getAtomsNew()
    {
        // return a view of atoms that is compatible with the old getAtoms()
        // function
        return std::views::transform(
            static_cast<Derived&>(*this)._atoms,
            [](const auto& atomPtr) -> Atom& { return *atomPtr; }
        );
    }

    /**
     * @brief Get the Atoms vector reference
     *
     * @return const auto& a reference to the atoms vector
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getAtomsNew() const
    {
        // return a view of atoms that is compatible with the old getAtoms()
        // function
        return std::views::transform(
            static_cast<const Derived&>(*this)._atoms,
            [](const auto& atomPtr) -> Atom& { return *atomPtr; }
        );
    }

    /**
     * @brief Get the Molecules vector reference
     *
     * @return const auto& a reference to the molecules vector
     */
    template <typename Derived>
    auto& SimulationBoxView<Derived>::_getMolecules() const
    {
        return static_cast<const Derived&>(*this)._get_molecules();
    }

    /**
     * @brief Get the Molecules vector reference
     *
     * @return auto& a reference to the molecules vector
     */
    template <typename Derived>
    auto& SimulationBoxView<Derived>::_getMolecules()
    {
        return static_cast<Derived&>(*this)._get_molecules();
    }

    /**
     * @brief Get all molecule views
     *
     * @return a view/iterator of all molecules
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViews()
    {
        return _getMolecules() |
               pqviews::transform([](auto& molPtr) { return MolView{molPtr}; });
    }

    /**
     * @brief Get all molecule views (const version)
     *
     * @return a view/iterator of all molecules
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViews() const
    {
        return _getMolecules() |
               pqviews::transform([](const auto& molPtr)
                                  { return ConstMolView{molPtr}; });
    }

    /**
     * @brief get all active atoms using range-based filtering
     *
     * @return a view/iterator of active atoms filtered from all atoms
     *
     * @details This function returns a range-based view that filters atoms
     *          from _atoms based on whether they are designated as QM
     * atoms.
     */
    template <typename Derived>
    decltype(auto) SimulationBoxView<Derived>::getActiveAtoms()
    {
        return getAtomsNew() | pqviews::filter([](const auto& atom)
                                               { return atom.get_isActive(); });
    }

    /**
     * @brief get all active atoms using range-based filtering
     *
     * @return a view/iterator of active atoms filtered from all atoms
     *
     * @details This function returns a range-based view that filters atoms
     *          from _atoms based on whether they are designated as active
     * atoms.
     */
    template <typename Derived>
    decltype(auto) SimulationBoxView<Derived>::getActiveAtoms() const
    {
        return getAtomsNew() | pqviews::filter([](const auto& atom)
                                               { return atom.get_isActive(); });
    }

    /**
     * @brief get all active atomic numbers using range-based filtering
     *
     * @return a view/iterator of active atomic numbers
     */
    template <typename Derived>
    decltype(auto) SimulationBoxView<Derived>::getActiveAtomicNumbers() const
    {
        return getActiveAtoms() |
               pqviews::transform([](const auto& atom)
                                  { return atom.get_atomicNumber(); });
    }

    /**
     * @brief get all MM molecules using range-based filtering
     *
     * @return a view/iterator of MM molecules filtered from all molecules
     *
     * @details This function returns a range-based view that filters molecules
     *          from _molecules based on whether they are designated as
     * molecular mechanics (MM) molecules. The classification depends on the job
     * type:
     *          - MM-only simulations: all molecules are MM molecules
     *          - QM-only simulations: no molecules are MM molecules
     *          - Hybrid QM/MM simulations: active molecules are MM molecules
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveMolecules()
    {
        return _getMolecules() |
               pqviews::filter([](const auto& mol)
                               { return mol.get_isActive(); });
    }

    /**
     * @brief get all active molecules using range-based filtering
     *
     * @return a view/iterator of active molecules filtered from all molecules
     *
     * @details This function returns a range-based view that filters molecules
     *          from _molecules based on whether they are designated as
     *          from _molecules based on whether they are designated as active
     * molecules. The classification depends on the job type:
     *          - MM-only simulations: all molecules are active
     *          - QM-only simulations: no molecules are active
     *          - Hybrid QM/MM simulations: active molecules are active
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveMolecules() const
    {
        return _getMolecules() |
               pqviews::filter([](const auto& mol)
                               { return mol.get_isActive(); });
    }

    /**
     * @brief get all molecules in the specified hybrid zone using range-based
     * filtering
     *
     * @return a view/iterator of molecules in the specified zone filtered from
     * all molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are in the specified HybridZone
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMoleculesInsideZone(HybridZone zone)
    {
        return _getMolecules() |
               pqviews::filter([zone](auto& mol)
                               { return mol.get_hybridZone() == zone; });
    }

    /**
     * @brief get all molecules in the specified hybrid zone using range-based
     * filtering
     *
     * @return a view/iterator of molecules in the specified zone filtered from
     * all molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are in the specified HybridZone
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMoleculesInsideZone(
        HybridZone zone
    ) const
    {
        return _getMolecules() |
               pqviews::filter([zone](const auto& mol)
                               { return mol.get_hybridZone() == zone; });
    }

    /**
     * @brief get all molecules outside the specified hybrid zone using
     * range-based filtering
     *
     * @return a view/iterator of molecules outside the specified zone filtered
     * from all molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are outside the specified
     * HybridZone
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMoleculesOutsideZone(HybridZone zone)
    {
        return _getMolecules() |
               pqviews::filter([zone](auto& mol)
                               { return mol.get_hybridZone() != zone; });
    }

    /**
     * @brief get all molecules outside the specified hybrid zone using
     * range-based filtering
     *
     * @return a view/iterator of molecules outside the specified zone filtered
     * from all molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are outside the specified
     * HybridZone
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMoleculesOutsideZone(
        HybridZone zone
    ) const
    {
        return _getMolecules() |
               pqviews::filter([zone](const auto& mol)
                               { return mol.get_hybridZone() != zone; });
    }

    /**
     * @brief get all inactive molecules using range-based filtering
     *
     * @return a view/iterator of inactive molecules filtered from all
     * molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are inactive (i.e., not active).
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getInactiveMolecules()
    {
        return _getMolecules() |
               pqviews::filter([](auto& mol) { return !mol.get_isActive(); });
    }

    /**
     * @brief get all inactive molecules using range-based filtering
     *
     * @return a view/iterator of inactive molecules filtered from all
     * molecules
     *
     * @details This function returns a range-based view that filters molecules
     * from _molecules based on whether they are inactive (i.e., not active).
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getInactiveMolecules() const
    {
        return _getMolecules() |
               pqviews::filter([](const auto& mol)
                               { return !mol.get_isActive(); });
    }

    /**
     * @brief Get molecules of the configured water type.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules whose moltype matches the water type configured on the derived
     * simulation box view.
     *
     * @return A filtered view containing only molecules of the configured
     * water type.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::_getWaterTypeMolecules()
    {
        return _getMolecules() |
               pqviews::filter(
                   [waterType =
                        static_cast<Derived&>(*this).get_waterType()](auto& mol)
                   {
                       return waterType && mol.get_moltype() == *waterType &&
                              mol.get_isActive();
                   }
               );
    }

    /**
     * @brief Get molecules of the configured water type.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules whose moltype matches the water type configured on the derived
     * simulation box view.
     *
     * @return A filtered view containing only molecules of the configured
     * water type.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::_getWaterTypeMolecules() const
    {
        return _getMolecules() |
               pqviews::filter(
                   [waterType =
                        static_cast<const Derived&>(*this).get_waterType(
                        )](const auto& mol)
                   {
                       return waterType && mol.get_moltype() == *waterType &&
                              mol.get_isActive();
                   }
               );
    }

    /**
     * @brief Get molecule views of the configured water type.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules whose moltype matches the water type configured on the derived
     * simulation box view.
     *
     * @return A filtered view containing only molecule views of the configured
     * water type.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getWaterTypeMolViews() const
    {
        return _getWaterTypeMolecules() |
               pqviews::transform([](const auto& mol)
                                  { return ConstMolView{mol}; });
    }

    /**
     * @brief Get constant molecule views of the configured water type.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules whose moltype matches the water type configured on the derived
     * simulation box view.
     *
     * @return A filtered view containing only constant molecule views of the
     * configured water type.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getWaterTypeMolViews()
    {
        return _getWaterTypeMolecules() |
               pqviews::transform([](auto& mol) { return MolView{mol}; });
    }

}   // namespace molsys

#endif   // MOLSYS__SIMULATION_BOX_VIEW_HPP
