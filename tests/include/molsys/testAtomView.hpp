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

#ifndef TESTS__INCLUDE__MOLSYS__TEST_ATOM_VIEW_HPP
#define TESTS__INCLUDE__MOLSYS__TEST_ATOM_VIEW_HPP

#include <gtest/gtest.h>

#include "atom.hpp"
#include "strongTypes.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

class TestAtomView : public ::testing::Test
{
   protected:
    molsys::Atom _atom;

    void SetUp() override;

    template <typename View>
    void _expectReadsAtom(View view) const;

    template <typename AtomLike>
    static void _setNewValues(AtomLike &atom);

    template <typename AtomLike>
    static void _addIncrements(AtomLike &atom);
};

/**
 * @brief gives every property of the atom its own value, so a view that reads
 * or writes the wrong property is noticed
 */
inline void TestAtomView::SetUp()
{
    _atom.set_isActive(false);
    _atom.set_name("C");
    _atom.set_atomTypeName("CT");
    _atom.set_atomicNumber(AtomNumber{6});
    _atom.set_mass(2.0 * g_per_mol);
    _atom.set_partialCharge(0.5 * elementary_charge);
    _atom.set_qmCharge(-0.25 * elementary_charge);
    _atom.set_atomType(AtomType{3});
    _atom.set_externalAtomType(ExtAtomType{4});
    _atom.set_externalGlobalVDWType(ExtVdwType{5});
    _atom.set_internalGlobalVDWType(VdwType{7});
    _atom.set_position(linalg::Vec3D{1.0, 2.0, 3.0} * angstrom);
    _atom.set_positionOld(linalg::Vec3D{4.0, 5.0, 6.0} * angstrom);
    _atom.set_velocity(linalg::Vec3D{7.0, 8.0, 9.0} * angstrom / s);
    _atom.set_velocityOld(linalg::Vec3D{10.0, 11.0, 12.0} * angstrom / s);
    _atom.set_force(linalg::Vec3D{13.0, 14.0, 15.0} * kcal_per_mol / angstrom);
    _atom.set_forceOld(
        linalg::Vec3D{16.0, 17.0, 18.0} * kcal_per_mol / angstrom
    );
    _atom.set_forceInner(
        linalg::Vec3D{19.0, 20.0, 21.0} * kcal_per_mol / angstrom
    );
    _atom.set_forceOuter(
        linalg::Vec3D{22.0, 23.0, 24.0} * kcal_per_mol / angstrom
    );
    _atom.set_shiftForce(linalg::Vec3D{25.0, 26.0, 27.0} * kcal_per_mol);
}

/**
 * @brief checks every getter of a view of _atom against _atom
 *
 * @param view AtomView or ConstAtomView of _atom
 */
template <typename View>
void TestAtomView::_expectReadsAtom(View view) const
{
    EXPECT_EQ(view.get_isActive(), _atom.get_isActive());
    EXPECT_EQ(view.get_name(), _atom.get_name());
    EXPECT_EQ(view.get_atomTypeName(), _atom.get_atomTypeName());
    EXPECT_EQ(view.get_atomicNumber(), _atom.get_atomicNumber());
    EXPECT_EQ(view.get_mass(), _atom.get_mass());
    EXPECT_EQ(view.get_partialCharge(), _atom.get_partialCharge());
    EXPECT_EQ(view.get_qmCharge(), _atom.get_qmCharge());
    EXPECT_EQ(view.get_atomType(), _atom.get_atomType());
    EXPECT_EQ(view.get_externalAtomType(), _atom.get_externalAtomType());
    EXPECT_EQ(
        view.get_externalGlobalVDWType(),
        _atom.get_externalGlobalVDWType()
    );
    EXPECT_EQ(
        view.get_internalGlobalVDWType(),
        _atom.get_internalGlobalVDWType()
    );
    EXPECT_EQ(view.get_position(), _atom.get_position());
    EXPECT_EQ(view.get_positionOld(), _atom.get_positionOld());
    EXPECT_EQ(view.get_velocity(), _atom.get_velocity());
    EXPECT_EQ(view.get_velocityOld(), _atom.get_velocityOld());
    EXPECT_EQ(view.get_force(), _atom.get_force());
    EXPECT_EQ(view.get_forceOld(), _atom.get_forceOld());
    EXPECT_EQ(view.get_forceInner(), _atom.get_forceInner());
    EXPECT_EQ(view.get_forceOuter(), _atom.get_forceOuter());
    EXPECT_EQ(view.get_shiftForce(), _atom.get_shiftForce());
}

/**
 * @brief calls every setter with a value that differs from the one of SetUp
 * and from every other property
 *
 * @param atom Atom or AtomView
 */
template <typename AtomLike>
void TestAtomView::_setNewValues(AtomLike &atom)
{
    atom.set_isActive(true);
    atom.set_name("O");
    atom.set_atomTypeName("OW");
    atom.set_atomicNumber(AtomNumber{8});
    atom.set_mass(16.0 * g_per_mol);
    atom.set_partialCharge(-0.75 * elementary_charge);
    atom.set_qmCharge(0.125 * elementary_charge);
    atom.set_atomType(AtomType{13});
    atom.set_externalAtomType(ExtAtomType{14});
    atom.set_externalGlobalVDWType(ExtVdwType{15});
    atom.set_internalGlobalVDWType(VdwType{17});
    atom.set_position(linalg::Vec3D{31.0, 32.0, 33.0} * angstrom);
    atom.set_positionOld(linalg::Vec3D{34.0, 35.0, 36.0} * angstrom);
    atom.set_velocity(linalg::Vec3D{37.0, 38.0, 39.0} * angstrom / s);
    atom.set_velocityOld(linalg::Vec3D{40.0, 41.0, 42.0} * angstrom / s);
    atom.set_force(linalg::Vec3D{43.0, 44.0, 45.0} * kcal_per_mol / angstrom);
    atom.set_forceOld(
        linalg::Vec3D{46.0, 47.0, 48.0} * kcal_per_mol / angstrom
    );
    atom.set_forceInner(
        linalg::Vec3D{49.0, 50.0, 51.0} * kcal_per_mol / angstrom
    );
    atom.set_forceOuter(
        linalg::Vec3D{52.0, 53.0, 54.0} * kcal_per_mol / angstrom
    );
    atom.set_shiftForce(linalg::Vec3D{55.0, 56.0, 57.0} * kcal_per_mol);
}

/**
 * @brief calls every adder with its own increment
 *
 * @param atom Atom or AtomView
 */
template <typename AtomLike>
void TestAtomView::_addIncrements(AtomLike &atom)
{
    atom.add_position(linalg::Vec3D{0.5, 1.0, 1.5} * angstrom);
    atom.add_velocity(linalg::Vec3D{2.0, 2.5, 3.0} * angstrom / s);
    atom.add_force(linalg::Vec3D{3.5, 4.0, 4.5} * kcal_per_mol / angstrom);
    atom.add_forceInner(linalg::Vec3D{5.0, 5.5, 6.0} * kcal_per_mol / angstrom);
    atom.add_forceOuter(linalg::Vec3D{6.5, 7.0, 7.5} * kcal_per_mol / angstrom);
    atom.add_shiftForce(linalg::Vec3D{8.0, 8.5, 9.0} * kcal_per_mol);
}

#endif   // TESTS__INCLUDE__MOLSYS__TEST_ATOM_VIEW_HPP
