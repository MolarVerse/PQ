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

#ifndef MOLSYS__MOLSYS_UTILS_TPP
#define MOLSYS__MOLSYS_UTILS_TPP

#include "atom.hpp"
#include "box.hpp"
#include "molsysUtils.hpp"
#include "units/unit_types.hpp"

namespace molsys
{

    namespace detail
    {
        // Primary template (deliberately undefined to catch invalid CenterType)
        template <CenterType type, bool UsePBC>
        struct CenterCalculator;

        /**
         * @brief Specialization for calculating the geometrical center of a
         * group of atoms
         *
         * @tparam UsePBC Whether the distances are minimum-imaged in the box
         */
        template <bool UsePBC>
        struct CenterCalculator<CenterType::GeometricalCenter, UsePBC>
        {
            template <AtomRange Range>
            static Pos3D calc(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            );

            template <AtomRange Range>
            static CenterResult calcFullBlown(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            );
        };

        /**
         * @brief Specialization for calculating the center of mass of a
         * group of atoms
         *
         * @tparam UsePBC Whether the distances are minimum-imaged in the box
         */
        template <bool UsePBC>
        struct CenterCalculator<CenterType::CenterOfMass, UsePBC>
        {
            template <AtomRange Range>
            static Pos3D calc(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            );

            template <AtomRange Range>
            static Pos3D calc(
                const Range               &atoms,
                const Box                 &box,
                const Pos3D               &referencePoint,
                const std::optional<Mass> &knownTotalMass
            );

            template <AtomRange Range>
            static CenterResult calcFullBlown(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            );

           private:
            template <bool MassKnown, AtomRange Range>
            static Pos3D _calc(
                const Range               &atoms,
                const Box                 &box,
                const Pos3D               &referencePoint,
                const std::optional<Mass> &knownTotalMass
            );
        };

        /**
         * @brief Calculate the geometrical center of the group of atoms
         *
         * @param atoms The group of atoms to calculate the center for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @return Pos3D The calculated geometrical center position
         */
        template <bool UsePBC>
        template <AtomRange Range>
        Pos3D CenterCalculator<CenterType::GeometricalCenter, UsePBC>::calc(
            const Range &atoms,
            const Box   &box,
            const Pos3D &referencePoint
        )
        {
            Pos3D center = Pos3D::zero();

            for (const auto &atom : atoms)
            {
                auto displacement = atom.get_position();

                if constexpr (UsePBC)
                {
                    displacement = displacement - referencePoint;
                    box.applyPBC(displacement);
                }

                center += displacement;
            }

            center = center / static_cast<double>(atoms.size());

            if constexpr (UsePBC)
            {
                center = center + referencePoint;
                box.applyPBC(center);
            }

            return center;
        }

        /**
         * @brief Calculate the center of mass of the group of atoms, summing
         * up the total mass
         *
         * @param atoms The group of atoms to calculate the center of mass for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @return Pos3D The calculated center of mass position
         */
        template <bool UsePBC>
        template <AtomRange Range>
        Pos3D CenterCalculator<CenterType::CenterOfMass, UsePBC>::calc(
            const Range &atoms,
            const Box   &box,
            const Pos3D &referencePoint
        )
        {
            return calc(atoms, box, referencePoint, std::nullopt);
        }

        /**
         * @brief Calculate the center of mass of the group of atoms
         *
         * @param atoms The group of atoms to calculate the center of mass for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @param knownTotalMass The total mass of the atoms, summed up if it
         * is not given
         * @return Pos3D The calculated center of mass position
         */
        template <bool UsePBC>
        template <AtomRange Range>
        Pos3D CenterCalculator<CenterType::CenterOfMass, UsePBC>::calc(
            const Range               &atoms,
            const Box                 &box,
            const Pos3D               &referencePoint,
            const std::optional<Mass> &knownTotalMass
        )
        {
            if (knownTotalMass.has_value())
            {
                return _calc<true>(atoms, box, referencePoint, knownTotalMass);
            }

            return _calc<false>(atoms, box, referencePoint, knownTotalMass);
        }

        /**
         * @brief Calculate the center of mass of the group of atoms
         *
         * @tparam MassKnown Whether the total mass is given, so that it does
         * not have to be summed up in the loop
         *
         * @param atoms The group of atoms to calculate the center of mass for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @param knownTotalMass The total mass of the atoms, if known
         * @return Pos3D The calculated center of mass position
         */
        template <bool UsePBC>
        template <bool MassKnown, AtomRange Range>
        Pos3D CenterCalculator<CenterType::CenterOfMass, UsePBC>::_calc(
            const Range               &atoms,
            const Box                 &box,
            const Pos3D               &referencePoint,
            const std::optional<Mass> &knownTotalMass
        )
        {
            PosMass3D centerHelper = PosMass3D::zero();
            Mass      totalMass    = knownTotalMass.value_or(Mass::zero());

            for (const auto &atom : atoms)
            {
                const Atom &atomRef = [&atom]() -> const Atom &
                {
                    if constexpr (isAtomPointerRange<Range>)
                    {
                        return *atom;
                    }
                    else
                    {
                        return atom;
                    }
                }();

                const auto mass         = atomRef.get_mass();
                auto       displacement = atomRef.get_position();
                if constexpr (UsePBC)
                {
                    displacement = displacement - referencePoint;
                    box.applyPBC(displacement);
                }
                centerHelper += mass * displacement;
                if constexpr (!MassKnown)
                {
                    totalMass += mass;
                }
            }

            Pos3D center = centerHelper / totalMass;
            if constexpr (UsePBC)
            {
                center = center + referencePoint;
                box.applyPBC(center);
            }

            return center;
        }

        /**
         * @brief Calculate the center (geometrical or center of mass) of the
         * group of atoms and return additional information
         *
         * @param atoms The group of atoms to calculate the center for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @return CenterResult The result structure containing displacements,
         * weights, and the calculated center position
         */
        template <bool UsePBC>
        template <AtomRange Range>
        CenterResult CenterCalculator<CenterType::GeometricalCenter, UsePBC>::
            calcFullBlown(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            )
        {
            CenterResult result;

            result.displacements.reserve(atoms.size());
            result.weights.reserve(atoms.size());
            // fill all weights with 1 / atoms.size()
            result.weights.assign(
                atoms.size(),
                1.0 / static_cast<double>(atoms.size())
            );

            for (const auto &atom : atoms)
            {
                Pos3D displacement;
                if constexpr (isAtomPointerRange<Range>)
                    displacement = atom->get_position();
                else
                    displacement = atom.get_position();

                if constexpr (UsePBC)
                {
                    displacement = displacement - referencePoint;
                    box.applyPBC(displacement);
                }
                result.displacements.push_back(displacement);
                result.center += displacement;
            }
            result.center = result.center / static_cast<double>(atoms.size());
            if constexpr (UsePBC)
            {
                result.center = result.center + referencePoint;
                box.applyPBC(result.center);
            }

            return result;
        }

        /**
         * @brief Calculate the center of mass of the group of atoms and return
         * additional information
         *
         * @param atoms The group of atoms to calculate the center of mass for
         * @param box The simulation box containing the atoms
         * @param referencePoint The reference point for applying periodic
         * boundary conditions
         * @return CenterResult The result structure containing displacements,
         * weights, and the calculated center position
         */
        template <bool UsePBC>
        template <AtomRange Range>
        CenterResult CenterCalculator<CenterType::CenterOfMass, UsePBC>::
            calcFullBlown(
                const Range &atoms,
                const Box   &box,
                const Pos3D &referencePoint
            )
        {
            CenterResult result;

            result.displacements.reserve(atoms.size());
            std::vector<Mass> weights;
            weights.reserve(atoms.size());

            Mass      totalMass    = Mass::zero();
            PosMass3D centerHelper = PosMass3D::zero();

            for (const auto &atom : atoms)
            {
                Mass  mass;
                Pos3D displacement;
                if constexpr (isAtomPointerRange<Range>)
                {
                    mass         = atom->get_mass();
                    displacement = atom->get_position();
                }
                else
                {
                    mass         = atom.get_mass();
                    displacement = atom.get_position();
                }
                if constexpr (UsePBC)
                {
                    displacement = displacement - referencePoint;
                    box.applyPBC(displacement);
                }
                result.displacements.push_back(displacement);
                weights.push_back(mass);
                centerHelper += mass * displacement;
                totalMass    += mass;
            }
            result.center = centerHelper / totalMass;
            if constexpr (UsePBC)
            {
                result.center = result.center + referencePoint;
                box.applyPBC(result.center);
            }

            // normalize weights
            result.weights.reserve(weights.size());
            for (auto &weight : weights)
            {
                result.weights.push_back(weight / totalMass);
            }

            return result;
        }

    }   // namespace detail

    /**
     * @brief Calculate the center (geometrical or center of mass) of the group
     * of atoms
     *
     * @param atoms The group of atoms to calculate the center for
     * @param simulationBox The simulation box containing the atoms
     * @param referencePoint The reference point for applying periodic
     * boundary conditions
     * @return Pos3D The calculated center position
     */
    template <CenterType centerType, AtomRange Range>
    Pos3D calcCenter(
        const Range &atoms,
        const Box   &simulationBox,
        const Pos3D &referencePoint
    )
    {
        return detail::CenterCalculator<centerType, true>::calc(
            atoms,
            simulationBox,
            referencePoint
        );
    }

    /**
     * @brief Calculate the center (geometrical or center of mass) of the group
     * of atoms and return additional information
     *
     * @param atoms The group of atoms to calculate the center for
     * @param simulationBox The simulation box containing the atoms
     * @param referencePoint The reference point for applying periodic
     * boundary conditions
     * @return CenterResult The result structure containing displacements,
     * weights, and the calculated center position
     */
    template <CenterType centerType, AtomRange Range>
    CenterResult calcCenterFullBlown(
        const Range &atoms,
        const Box   &simulationBox,
        const Pos3D &referencePoint
    )
    {
        return detail::CenterCalculator<centerType, true>::calcFullBlown(
            atoms,
            simulationBox,
            referencePoint
        );
    }

    /**
     * @brief Calculate the center of mass of the group of atoms without
     * periodic images
     *
     * @details The plain mass-weighted mean of the raw positions: no reference
     * point is subtracted and no periodic boundary condition is applied, so
     * the result does not depend on any reference. Meant for quantities of the
     * whole system, where no atom can serve as a reference.
     *
     * @param atoms The group of atoms to calculate the center of mass for
     * @param box The simulation box containing the atoms (not used)
     * @param totalMass The total mass of the atoms, summed up if not given
     * @return Pos3D The calculated center of mass position
     */
    template <CenterType centerType, AtomRange Range>
    requires(centerType == CenterType::CenterOfMass)
    Pos3D calcCenter(
        const Range        &atoms,
        const Box          &box,
        std::optional<Mass> totalMass
    )
    {
        return detail::CenterCalculator<centerType, false>::calc(
            atoms,
            box,
            Pos3D::zero(),
            totalMass
        );
    }

    /**
     * @brief Calculate the center of mass of the group of atoms without
     * periodic images, summing up the total mass
     *
     * @param atoms The group of atoms to calculate the center of mass for
     * @param box The simulation box containing the atoms (not used)
     * @return Pos3D The calculated center of mass position
     */
    template <CenterType centerType, AtomRange Range>
    requires(centerType == CenterType::CenterOfMass)
    Pos3D calcCenter(const Range &atoms, const Box &box)
    {
        return calcCenter<centerType>(atoms, box, std::nullopt);
    }

    template Pos3D calcCenter<CenterType::CenterOfMass, std::span<Atom>>(
        const std::span<Atom> &,
        const Box &,
        const Pos3D &
    );
    template Pos3D calcCenter<CenterType::CenterOfMass, std::vector<Atom>>(
        const std::vector<Atom> &,
        const Box &,
        std::optional<Mass>
    );
    template Pos3D calcCenter<CenterType::CenterOfMass, std::vector<Atom>>(
        const std::vector<Atom> &,
        const Box &
    );

    template Pos3D calcCenter<CenterType::GeometricalCenter, std::vector<Atom>>(
        const std::vector<Atom> &,
        const Box &,
        const Pos3D &
    );
    template CenterResult calcCenterFullBlown<
        CenterType::CenterOfMass,
        std::vector<Atom>>(
        const std::vector<Atom> &,
        const Box &,
        const Pos3D &
    );
    template CenterResult calcCenterFullBlown<
        CenterType::GeometricalCenter,
        std::vector<Atom>>(
        const std::vector<Atom> &,
        const Box &,
        const Pos3D &
    );

}   // namespace molsys

#endif   // MOLSYS__MOLSYS_UTILS_TPP
