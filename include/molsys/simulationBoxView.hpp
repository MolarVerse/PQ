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

#include "atomView.hpp"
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

        [[nodiscard]] auto getAtomViews();
        [[nodiscard]] auto getAtomViews() const;

        [[nodiscard]] auto getActiveAtomViews();
        [[nodiscard]] auto getActiveAtomViews() const;

        [[nodiscard]] auto getMolViews();
        [[nodiscard]] auto getMolViews() const;

        [[nodiscard]] auto getWaterTypeMolViews();
        [[nodiscard]] auto getWaterTypeMolViews() const;

        [[nodiscard]] auto getActiveMolViews();
        [[nodiscard]] auto getActiveMolViews() const;

        [[nodiscard]] auto getInactiveMolViews();
        [[nodiscard]] auto getInactiveMolViews() const;

        [[nodiscard]] auto getMolViewsInsideZone(HybridZone zone) const;
        [[nodiscard]] auto getMolViewsInsideZone(HybridZone zone);

        [[nodiscard]] auto getMolViewsOutsideZone(HybridZone zone) const;
        [[nodiscard]] auto getMolViewsOutsideZone(HybridZone zone);

        [[nodiscard]]
        auto getAtoms(const std::vector<GlobalAtomIndex>& indices) const;

        [[nodiscard]] ConstAtomView getAtomView(GlobalAtomIndex index) const;
        [[nodiscard]] AtomView      getAtomView(GlobalAtomIndex index);

        [[nodiscard]] ConstMolView getMolView(MoleculeIndex index) const;
        [[nodiscard]] MolView      getMolView(MoleculeIndex index);

       private:
        [[nodiscard]] auto&       _getAtoms();
        [[nodiscard]] const auto& _getAtoms() const;

        [[nodiscard]] auto&       _getMolecules();
        [[nodiscard]] const auto& _getMolecules() const;

        [[nodiscard]] auto _getWaterTypeMolecules();
        [[nodiscard]] auto _getWaterTypeMolecules() const;

        [[nodiscard]] auto _getActiveMolecules();
        [[nodiscard]] auto _getActiveMolecules() const;

        [[nodiscard]] auto _getMoleculesInsideZone(HybridZone zone) const;
        [[nodiscard]] auto _getMoleculesInsideZone(HybridZone zone);

        [[nodiscard]] auto _getMoleculesOutsideZone(HybridZone zone) const;
        [[nodiscard]] auto _getMoleculesOutsideZone(HybridZone zone);

        [[nodiscard]] auto _getInactiveMolecules();
        [[nodiscard]] auto _getInactiveMolecules() const;
    };

    /**
     * @brief Get the Atoms vector reference
     *
     * @return auto& a reference to the atoms vector
     */
    template <typename Derived>
    auto& SimulationBoxView<Derived>::_getAtoms()
    {
        return static_cast<Derived&>(*this)._atoms;
    }

    /**
     * @brief Get the Atoms vector reference
     *
     * @return const auto& a reference to the atoms vector
     */
    template <typename Derived>
    const auto& SimulationBoxView<Derived>::_getAtoms() const
    {
        return static_cast<const Derived&>(*this)._atoms;
    }

    /**
     * @brief Get the Molecules vector reference
     *
     * @return const auto& a reference to the molecules vector
     */
    template <typename Derived>
    const auto& SimulationBoxView<Derived>::_getMolecules() const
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
        std::span<Atom> atoms = _getAtoms();

        return _getMolecules() | pqviews::transform(
                                     [atoms](auto& mol)
                                     {
                                         return MolView{
                                             mol,
                                             atoms.subspan(
                                                 mol.get_firstAtomIndex().get(),
                                                 mol.get_numberOfAtoms()
                                             )
                                         };
                                     }
                                 );
    }

    /**
     * @brief Get all molecule views (const version)
     *
     * @return a view/iterator of all molecules
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViews() const
    {
        std::span<const Atom> atoms = _getAtoms();

        return _getMolecules() | pqviews::transform(
                                     [atoms](const auto& mol)
                                     {
                                         return ConstMolView{
                                             mol,
                                             atoms.subspan(
                                                 mol.get_firstAtomIndex().get(),
                                                 mol.get_numberOfAtoms()
                                             )
                                         };
                                     }
                                 );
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
        return _getAtoms() | pqviews::filter([](const auto& atom)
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
        return _getAtoms() | pqviews::filter([](const auto& atom)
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
     * @brief get a view of every atom
     *
     * @return a range of AtomView, one per atom in the order of the box
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getAtomViews()
    {
        return _getAtoms() |
               pqviews::transform([](auto& atom) { return AtomView{atom}; });
    }

    /**
     * @brief get a const view of every atom
     *
     * @return a range of ConstAtomView, one per atom in the order of the box
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getAtomViews() const
    {
        return _getAtoms() |
               pqviews::transform([](const auto& atom)
                                  { return ConstAtomView{atom}; });
    }

    /**
     * @brief get a view of every active atom
     *
     * @return a range of AtomView, one per active atom in the order of the box
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveAtomViews()
    {
        return getActiveAtoms() |
               pqviews::transform([](auto& atom) { return AtomView{atom}; });
    }

    /**
     * @brief get a const view of every active atom
     *
     * @return a range of ConstAtomView, one per active atom in the order of
     * the box
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveAtomViews() const
    {
        return getActiveAtoms() |
               pqviews::transform([](const auto& atom)
                                  { return ConstAtomView{atom}; });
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
    auto SimulationBoxView<Derived>::_getActiveMolecules()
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
    auto SimulationBoxView<Derived>::_getActiveMolecules() const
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
    auto SimulationBoxView<Derived>::_getMoleculesInsideZone(HybridZone zone)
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
    auto SimulationBoxView<Derived>::_getMoleculesInsideZone(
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
    auto SimulationBoxView<Derived>::_getMoleculesOutsideZone(HybridZone zone)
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
    auto SimulationBoxView<Derived>::_getMoleculesOutsideZone(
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
    auto SimulationBoxView<Derived>::_getInactiveMolecules()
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
    auto SimulationBoxView<Derived>::_getInactiveMolecules() const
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
        std::span<const Atom> atoms = _getAtoms();

        return _getWaterTypeMolecules() |
               pqviews::transform(
                   [atoms](const auto& mol)
                   {
                       return ConstMolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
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
        std::span<Atom> atoms = _getAtoms();

        return _getWaterTypeMolecules() |
               pqviews::transform(
                   [atoms](auto& mol)
                   {
                       return MolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get molecule views inside the specified hybrid zone.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are inside the specified hybrid zone.
     *
     * @param zone The hybrid zone to filter molecules by.
     *
     * @return A filtered view containing only molecule views inside the
     * specified hybrid zone.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViewsInsideZone(
        HybridZone zone
    ) const
    {
        std::span<const Atom> atoms = _getAtoms();

        return _getMoleculesInsideZone(zone) |
               pqviews::transform(
                   [atoms](const auto& mol)
                   {
                       return ConstMolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get molecule views inside the specified hybrid zone.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are inside the specified hybrid zone.
     *
     * @param zone The hybrid zone to filter molecules by.
     *
     * @return A filtered view containing only molecule views inside the
     * specified hybrid zone.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViewsInsideZone(HybridZone zone)
    {
        std::span<Atom> atoms = _getAtoms();
        return _getMoleculesInsideZone(zone) |
               pqviews::transform(
                   [atoms](auto& mol)
                   {
                       return MolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get molecule views outside the specified hybrid zone.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are outside the specified hybrid zone.
     *
     * @param zone The hybrid zone to filter molecules by.
     *
     * @return A filtered view containing only molecule views outside the
     * specified hybrid zone.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViewsOutsideZone(
        HybridZone zone
    ) const
    {
        std::span<const Atom> atoms = _getAtoms();
        return _getMoleculesOutsideZone(zone) |
               pqviews::transform(
                   [atoms](const auto& mol)
                   {
                       return ConstMolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get molecule views outside the specified hybrid zone.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are outside the specified hybrid zone.
     *
     * @param zone The hybrid zone to filter molecules by.
     *
     * @return A filtered view containing only molecule views outside the
     * specified hybrid zone.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getMolViewsOutsideZone(HybridZone zone)
    {
        std::span<Atom> atoms = _getAtoms();
        return _getMoleculesOutsideZone(zone) |
               pqviews::transform(
                   [atoms](auto& mol)
                   {
                       return MolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get active molecule views.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are active.
     *
     * @return A filtered view containing only active molecule views.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveMolViews() const
    {
        std::span<const Atom> atoms = _getAtoms();

        return _getActiveMolecules() |
               pqviews::transform(
                   [atoms](const auto& mol)
                   {
                       return ConstMolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get active molecule views.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are active.
     *
     * @return A filtered view containing only active molecule views.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getActiveMolViews()
    {
        std::span<Atom> atoms = _getAtoms();

        return _getActiveMolecules() |
               pqviews::transform(
                   [atoms](auto& mol)
                   {
                       return MolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get inactive molecule views.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are inactive.
     *
     * @return A filtered view containing only inactive molecule views.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getInactiveMolViews() const
    {
        std::span<const Atom> atoms = _getAtoms();

        return _getInactiveMolecules() |
               pqviews::transform(
                   [atoms](const auto& mol)
                   {
                       return ConstMolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get inactive molecule views.
     *
     * @details Returns a filtered view over all molecules and keeps only the
     * molecules that are inactive.
     *
     * @return A filtered view containing only inactive molecule views.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getInactiveMolViews()
    {
        std::span<Atom> atoms = _getAtoms();

        return _getInactiveMolecules() |
               pqviews::transform(
                   [atoms](auto& mol)
                   {
                       return MolView{
                           mol,
                           atoms.subspan(
                               mol.get_firstAtomIndex().get(),
                               mol.get_numberOfAtoms()
                           )
                       };
                   }
               );
    }

    /**
     * @brief Get atoms by their global indices.
     *
     * @details Returns a view over the atoms corresponding to the specified
     * global atom indices.
     *
     * @param indices A vector of global atom indices.
     *
     * @return A view over the atoms corresponding to the specified indices.
     */
    template <typename Derived>
    auto SimulationBoxView<Derived>::getAtoms(
        const std::vector<GlobalAtomIndex>& indices
    ) const
    {
        return indices |
               std::views::transform(
                   [this](GlobalAtomIndex index) -> const Atom&
                   {
                       return static_cast<Derived const&>(*this).get_atoms(
                           index
                       );
                   }
               );
    }

    /**
     * @brief Get a molecule view by its index.
     *
     * @param index The index of the molecule.
     *
     * @return A view of the specified molecule.
     */
    template <typename Derived>
    MolView SimulationBoxView<Derived>::getMolView(MoleculeIndex index)
    {
        auto& mol = static_cast<Derived&>(*this)._get_molecules(index);
        std::span<Atom> atoms = _getAtoms();
        return MolView{
            mol,
            atoms.subspan(
                mol.get_firstAtomIndex().get(),
                mol.get_numberOfAtoms()
            )
        };
    }

    /**
     * @brief Get a const molecule view by its index.
     *
     * @param index The index of the molecule.
     *
     * @return A const view of the specified molecule.
     */
    template <typename Derived>
    ConstMolView SimulationBoxView<Derived>::getMolView(
        MoleculeIndex index
    ) const
    {
        const auto& mol =
            static_cast<Derived const&>(*this)._get_molecules(index);
        std::span<const Atom> atoms = _getAtoms();
        return ConstMolView{
            mol,
            atoms.subspan(
                mol.get_firstAtomIndex().get(),
                mol.get_numberOfAtoms()
            )
        };
    }

    /**
     * @brief Get an atom view by its global index.
     *
     * @param index The global index of the atom.
     *
     * @return A view of the specified atom.
     */
    template <typename Derived>
    AtomView SimulationBoxView<Derived>::getAtomView(GlobalAtomIndex index)
    {
        return AtomView{_getAtoms()[index.get()]};
    }

    /**
     * @brief Get a const atom view by its global index.
     *
     * @param index The global index of the atom.
     *
     * @return A const view of the specified atom.
     */
    template <typename Derived>
    ConstAtomView SimulationBoxView<Derived>::getAtomView(
        GlobalAtomIndex index
    ) const
    {
        return ConstAtomView{_getAtoms()[index.get()]};
    }

}   // namespace molsys

#endif   // MOLSYS__SIMULATION_BOX_VIEW_HPP
