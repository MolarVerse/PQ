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

#ifndef TESTS__INCLUDE__CVS__TEST_CV_HPP
#define TESTS__INCLUDE__CVS__TEST_CV_HPP

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "atom.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "physicalData.hpp"
#include "simulationBox.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d/vector3dClass.hpp"

/**
 * @class TestCV
 *
 * @brief fixture with a periodic cubic box of edge 10 Angstrom and helpers to
 * place atoms and to differentiate a collective variable numerically
 *
 * @details forces are checked against central differences of the collective
 * variable: an atom that is moved by +-step along an axis changes the value
 * of the variable by (dCV/dx) * 2 * step. The atoms live in the box, so the
 * same fixture serves the CV classes (which only need pointers) and the
 * factory (which resolves indices through the box).
 */
class TestCV : public ::testing::Test
{
   public:
    static constexpr double      BOX_EDGE  = 10.0;   // Angstrom
    static constexpr std::size_t MAX_ATOMS = 64;
    static constexpr double      STEP      = 1.0e-5;   // Angstrom

   protected:
    molsys::SimulationBox      _simulationBox;
    physicalData::PhysicalData _physicalData;

    void SetUp() override;

    /**
     * @brief adds an atom with zero force to the box and returns a pointer to
     * it (the box owns the atom)
     */
    molsys::Atom *_addAtom(
        const std::string           &name,
        const std::array<double, 3> &position
    );

    /**
     * @brief adds an atom named "A<number>" (number = running index + 1)
     */
    molsys::Atom *_addAtom(const std::array<double, 3> &position);

    static void _setPosition(
        molsys::Atom                *atom,
        const std::array<double, 3> &position
    );

    static void _resetForces(const std::vector<molsys::Atom *> &atoms);

    /**
     * @brief component of the force on an atom in kcal/mol/Angstrom
     */
    static double _force(const molsys::Atom *atom, std::size_t axis);

    /**
     * @brief central difference of a function of the positions with respect to
     * one coordinate of one atom
     *
     */
    static double _derivative(
        molsys::Atom                  *atom,
        std::size_t                    axis,
        const std::function<double()> &value,
        double                         step
    );

    static double _derivative(
        molsys::Atom                  *atom,
        std::size_t                    axis,
        const std::function<double()> &value
    );
};

inline void TestCV::SetUp()
{
    const molsys::OrthorhombicBox orthoBox{
        {BOX_EDGE * angstrom, BOX_EDGE * angstrom, BOX_EDGE * angstrom}
    };
    _simulationBox.setBox(orthoBox, false);

    // the tests keep the atom pointers returned by _addAtom, so the atom
    // storage must never reallocate
    _simulationBox.get_atoms().reserve(MAX_ATOMS);
}

inline molsys::Atom *TestCV::_addAtom(
    const std::string           &name,
    const std::array<double, 3> &position
)
{
    molsys::Atom atom;
    atom.set_name(name);
    atom.set_position(
        linalg::Vec3D{position[0], position[1], position[2]} * angstrom
    );
    atom.set_force(Force3D::zero());

    const molsys::Molecule molecule{MolType{1}};
    _simulationBox.addMolecule({.molecule = molecule, .atoms = {atom}});

    return &_simulationBox.get_atoms().back();
}

inline molsys::Atom *TestCV::_addAtom(const std::array<double, 3> &position)
{
    const auto number = _simulationBox.get_atoms().size() + 1;

    return _addAtom("A" + std::to_string(number), position);
}

inline void TestCV::_setPosition(
    molsys::Atom                *atom,
    const std::array<double, 3> &position
)
{
    atom->set_position(
        linalg::Vec3D{position[0], position[1], position[2]} * angstrom
    );
}

inline void TestCV::_resetForces(const std::vector<molsys::Atom *> &atoms)
{
    for (auto *atom : atoms)
    {
        atom->set_force(Force3D::zero());
    }
}

inline double TestCV::_force(const molsys::Atom *atom, std::size_t axis)
{
    return atom->get_force()[axis].numerical_value_in(kcal_per_mol / angstrom);
}

inline double TestCV::_derivative(
    molsys::Atom                  *atom,
    std::size_t                    axis,
    const std::function<double()> &value,
    double                         step
)
{
    const auto original = atom->get_position();

    auto shifted = original;

    shifted[axis] = original[axis] + (step * angstrom);
    atom->set_position(shifted);
    const auto plus = value();

    shifted[axis] = original[axis] - (step * angstrom);
    atom->set_position(shifted);
    const auto minus = value();

    atom->set_position(original);

    return (plus - minus) / (2.0 * step);
}

inline double TestCV::_derivative(
    molsys::Atom                  *atom,
    std::size_t                    axis,
    const std::function<double()> &value
)
{
    return _derivative(atom, axis, value, STEP);
}

#endif   // TESTS__INCLUDE__CVS__TEST_CV_HPP
