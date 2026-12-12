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

#include "testIntraNonBondedReader.hpp"

#include <gtest/gtest.h>

#include <vector>

#include "exceptions.hpp"
#include "fileSettings.hpp"
#include "intraNonBondedContainer.hpp"
#include "strongTypes.hpp"
#include "throwWithMessage.hpp"

TEST_F(TestIntraNonBondedReader, findMoleculeType)
{
    EXPECT_EQ(
        _intraNonBondedReader
            ->findMoleculeType("molecule1", _engine->get_simulationBox()),
        MolType{0}
    );
    EXPECT_EQ(
        _intraNonBondedReader
            ->findMoleculeType("0", _engine->get_simulationBox()),
        MolType{0}
    );

    _intraNonBondedReader->setFileName("intraNonBonded.dat");
    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _intraNonBondedReader
                ->findMoleculeType("molecule2", _engine->get_simulationBox()),
        exc::IntraNonBondedException,
        "ERROR: could not find molecule type 'molecule2' in line 1 in file "
        "'intraNonBonded.dat'"
    );

    EXPECT_THROW_MSG(
        [[maybe_unused]] const auto dummy =
            _intraNonBondedReader
                ->findMoleculeType("1", _engine->get_simulationBox()),
        exc::IntraNonBondedException,
        "ERROR: could not find molecule type '1' in line 1 in file "
        "'intraNonBonded.dat'"
    );
}

TEST_F(TestIntraNonBondedReader, noFileSetByUser)
{
    _settings.fileSettings = FileSettings{};
    EXPECT_THROW_MSG(
        input::intraNonBondedReader::readIntraNonBondedFile(
            _settings,
            _engine->get_simulationBox(),
            _engine->get_intraNonBonded(),
            _engine->getLogOutput()
        ),
        exc::IntraNonBondedException,
        "Intra non bonded file not provided by the user"
    );
}

TEST_F(TestIntraNonBondedReader, readingNotNeeded)
{
    _intraNonBondedReader->setFileName("");
    _settings.generalSettings.deactivateIntraNonBondedByUser();
    EXPECT_NO_THROW(_intraNonBondedReader->read(
        _engine->get_simulationBox(),
        _engine->get_intraNonBonded()
    ));
}

TEST_F(TestIntraNonBondedReader, referenceAtomOutOfRange)
{
    _intraNonBondedReader->setFileName(
        "data/intraNonBondedReader/referenceAtomOutOfRange.dat"
    );
    _intraNonBondedReader->reInitializeFp();
    EXPECT_THROW_MSG(
        _intraNonBondedReader
            ->read(_engine->get_simulationBox(), _engine->get_intraNonBonded()),
        exc::IntraNonBondedException,
        "ERROR: reference atom index '4' in line 2 in file "
        "'data/intraNonBondedReader/referenceAtomOutOfRange.dat' is out of "
        "range"
    );
}

TEST_F(TestIntraNonBondedReader, atomIndexOutOfRange)
{
    _intraNonBondedReader->setFileName(
        "data/intraNonBondedReader/atomIndexOutOfRange.dat"
    );
    _intraNonBondedReader->reInitializeFp();
    EXPECT_THROW_MSG(
        _intraNonBondedReader
            ->read(_engine->get_simulationBox(), _engine->get_intraNonBonded()),
        exc::IntraNonBondedException,
        "ERROR: atom index '4' in line 3 in file "
        "'data/intraNonBondedReader/atomIndexOutOfRange.dat' is out of range"
    );
}

TEST_F(TestIntraNonBondedReader, missingEndKeyword)
{
    _intraNonBondedReader->setFileName(
        "data/intraNonBondedReader/missingEndKeyword.dat"
    );
    _intraNonBondedReader->reInitializeFp();
    EXPECT_THROW_MSG(
        _intraNonBondedReader
            ->read(_engine->get_simulationBox(), _engine->get_intraNonBonded()),
        exc::IntraNonBondedException,
        "ERROR: could not find 'END' for moltype 'MolType(0)' in file "
        "'data/intraNonBondedReader/missingEndKeyword.dat'"
    );
}

TEST_F(TestIntraNonBondedReader, moltypeDefinedMultipleTimes)
{
    _intraNonBondedReader->setFileName(
        "data/intraNonBondedReader/molTypeDefinedMultipleTimes.dat"
    );
    _intraNonBondedReader->reInitializeFp();
    EXPECT_THROW_MSG(
        _intraNonBondedReader
            ->read(_engine->get_simulationBox(), _engine->get_intraNonBonded()),
        exc::IntraNonBondedException,
        "ERROR: moltype 'MolType(0)' is defined multiple times in file "
        "'data/intraNonBondedReader/molTypeDefinedMultipleTimes.dat'"
    );
}

TEST_F(TestIntraNonBondedReader, readIntraNonBondedFile)
{
    _settings.fileSettings.set_intraNonBondedFileByUser(
        "data/intraNonBondedReader/intraNonBonded.dat"
    );
    input::intraNonBondedReader::readIntraNonBondedFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->get_intraNonBonded(),
        _engine->getLogOutput()
    );

    const auto container =
        _engine->get_intraNonBonded().getIntraNonBondedContainers()[0];
    EXPECT_EQ(container.getMolType(), MolType{0});
    const auto &partners = container.getPartners();

    using intraNonBonded::IntraNonBondedPartners;
    EXPECT_EQ(
        partners[0],
        IntraNonBondedPartners({
            {.atomIndex = MolecularAtomIndex{1}, .isScaled14 = false},
            {.atomIndex = MolecularAtomIndex{2}, .isScaled14 = true},
        })
    );
    EXPECT_EQ(partners[1], IntraNonBondedPartners({}));
    EXPECT_EQ(
        partners[2],
        IntraNonBondedPartners({
            {.atomIndex = MolecularAtomIndex{1}, .isScaled14 = false},
        })
    );
}

TEST_F(TestIntraNonBondedReader, scaledPartnerAtomOne)
{
    _settings.fileSettings.set_intraNonBondedFileByUser(
        "data/intraNonBondedReader/scaledPartnerAtomOne.dat"
    );
    input::intraNonBondedReader::readIntraNonBondedFile(
        _settings,
        _engine->get_simulationBox(),
        _engine->get_intraNonBonded(),
        _engine->getLogOutput()
    );

    const auto container =
        _engine->get_intraNonBonded().getIntraNonBondedContainers()[0];
    const auto &partners = container.getPartners();

    using intraNonBonded::IntraNonBondedPartners;
    EXPECT_EQ(partners[0], IntraNonBondedPartners({}));
    EXPECT_EQ(partners[1], IntraNonBondedPartners({}));
    EXPECT_EQ(
        partners[2],
        IntraNonBondedPartners({
            {.atomIndex = MolecularAtomIndex{0}, .isScaled14 = true},
            {.atomIndex = MolecularAtomIndex{1}, .isScaled14 = false},
        })
    );
}

TEST_F(TestIntraNonBondedReader, atomIndexZero)
{
    _intraNonBondedReader->setFileName(
        "data/intraNonBondedReader/atomIndexZero.dat"
    );
    _intraNonBondedReader->reInitializeFp();
    EXPECT_THROW_MSG(
        _intraNonBondedReader
            ->read(_engine->get_simulationBox(), _engine->get_intraNonBonded()),
        exc::IntraNonBondedException,
        "ERROR: atom index '-0' in line 2 in file "
        "'data/intraNonBondedReader/atomIndexZero.dat' is out of range"
    );
}
