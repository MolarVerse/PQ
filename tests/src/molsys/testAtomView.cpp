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

#include "testAtomView.hpp"

#include <gtest/gtest.h>

#include "atom.hpp"
#include "atomView.hpp"
#include "vector3d.hpp"

TEST_F(TestAtomView, readsEveryPropertyOfItsAtom)
{
    _expectReadsAtom(molsys::AtomView{_atom});
}

TEST_F(TestAtomView, constViewReadsEveryPropertyOfItsAtom)
{
    const molsys::Atom &atom = _atom;

    _expectReadsAtom(molsys::ConstAtomView{atom});
}

TEST_F(TestAtomView, seesLaterChangesOfItsAtom)
{
    const molsys::AtomView atom{_atom};

    _atom.set_name("N");

    EXPECT_EQ(atom.get_name(), "N");
}

TEST_F(TestAtomView, copiesReferToTheSameAtom)
{
    molsys::AtomView       atom{_atom};
    const molsys::AtomView copy = atom;

    atom.set_name("N");

    EXPECT_EQ(copy.get_name(), "N");
}

TEST_F(TestAtomView, settersChangeTheAtom)
{
    molsys::Atom expected;
    _setNewValues(expected);

    molsys::AtomView atom{_atom};
    _setNewValues(atom);

    EXPECT_EQ(_atom, expected);
}

TEST_F(TestAtomView, addersChangeTheAtom)
{
    const auto before   = _atom;
    auto       expected = _atom;
    _addIncrements(expected);

    molsys::AtomView atom{_atom};
    _addIncrements(atom);

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, initMass)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.initMass();

    molsys::AtomView atom{_atom};
    atom.initMass();

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, updateOldPosition)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.updateOldPosition();

    molsys::AtomView atom{_atom};
    atom.updateOldPosition();

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, updateOldVelocity)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.updateOldVelocity();

    molsys::AtomView atom{_atom};
    atom.updateOldVelocity();

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, updateOldForce)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.updateOldForce();

    molsys::AtomView atom{_atom};
    atom.updateOldForce();

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, scaleVelocityByOneFactor)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.scaleVelocity(2.0);

    molsys::AtomView atom{_atom};
    atom.scaleVelocity(2.0);

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, scaleVelocityPerComponent)
{
    const linalg::Vec3D scaleFactor{2.0, 3.0, 4.0};

    const auto before   = _atom;
    auto       expected = _atom;
    expected.scaleVelocity(scaleFactor);

    molsys::AtomView atom{_atom};
    atom.scaleVelocity(scaleFactor);

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, scaleForceByOneFactor)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.scaleForce(2.0);

    molsys::AtomView atom{_atom};
    atom.scaleForce(2.0);

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, scaleForcePerComponent)
{
    const linalg::Vec3D scaleFactor{2.0, 3.0, 4.0};

    const auto before   = _atom;
    auto       expected = _atom;
    expected.scaleForce(scaleFactor);

    molsys::AtomView atom{_atom};
    atom.scaleForce(scaleFactor);

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}

TEST_F(TestAtomView, resetQMCharge)
{
    const auto before   = _atom;
    auto       expected = _atom;
    expected.resetQMCharge();

    molsys::AtomView atom{_atom};
    atom.resetQMCharge();

    EXPECT_EQ(_atom, expected);
    EXPECT_NE(_atom, before);
}
