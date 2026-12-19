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

#include "testCelllist.hpp"

#include <limits>
#include <memory>
#include <vector>

#include "atom.hpp"
#include "cell.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "settings.hpp"
#include "simulationBox.hpp"
#include "throwWithMessage.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"

TEST_F(TestCellList, determineCellSize)
{
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    EXPECT_EQ(
        _cellList->getCellSize(),
        linalg::Vec3D(5.0, 5.0, 5.0) * angstrom
    );
}

/**
 * @brief tests that determineCellSize rejects zero or negative box
 * dimensions instead of silently producing a zero or negative cell size
 */
TEST_F(TestCellList, determineCellSizeRejectsNonPositiveBoxDimensions)
{
    constexpr auto message =
        "Invalid simulation box dimensions during cell-list setup - box "
        "dimensions must be finite and positive, the simulation has become "
        "unstable";

    EXPECT_THROW_MSG(
        _cellList->determineCellSize(linalg::Vec3D(0.0, 10.0, 10.0) * angstrom),
        exc::CellListException,
        message
    );

    EXPECT_THROW_MSG(
        _cellList->determineCellSize(
            linalg::Vec3D(10.0, -1.0, 10.0) * angstrom
        ),
        exc::CellListException,
        message
    );
}

/**
 * @brief tests that determineCellSize rejects non-finite box dimensions
 * instead of silently propagating NaN/Inf cell boundaries
 */
TEST_F(TestCellList, determineCellSizeRejectsNonFiniteBoxDimensions)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW_MSG(
        _cellList->determineCellSize(linalg::Vec3D(10.0, nan, 10.0) * angstrom),
        exc::CellListException,
        "Invalid simulation box dimensions during cell-list setup - box "
        "dimensions must be finite and positive, the simulation has become "
        "unstable"
    );
}

TEST_F(TestCellList, determineCellBoundaries)
{
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    _cellList->resizeCells();
    _cellList->determineCellBoundaries(_simulationBox->getBoxDimensions());

    const auto &cells = _cellList->getCells();

    const auto box   = _simulationBox->getBoxDimensions();
    auto       index = static_cast<linalg::Vec3D>(cells[0].getCellIndex());
    EXPECT_EQ(
        cells[0].getLowerBoundary(),
        _cellList->getCellSize() * index - box / 2.0
    );
    EXPECT_EQ(
        cells[0].getUpperBoundary(),
        _cellList->getCellSize() * (index + 1.0) - box / 2.0
    );

    index = static_cast<linalg::Vec3D>(cells[1].getCellIndex());
    EXPECT_EQ(
        cells[1].getLowerBoundary(),
        _cellList->getCellSize() * index - box / 2.0
    );
    EXPECT_EQ(
        cells[1].getUpperBoundary(),
        _cellList->getCellSize() * (index + 1.0) - box / 2.0
    );
}

TEST_F(TestCellList, getCellIndex)
{
    const auto                  cellIndices = linalg::Vec3Dul(1, 2, 3);
    [[maybe_unused]] const auto dummy = _cellList->getCellIndex(cellIndices);

    EXPECT_EQ(_cellList->getCellIndex(cellIndices), (1 * 2 * 2) + (2 * 2) + 3);
}

TEST_F(TestCellList, getCellIndexOfAtom)
{
    const auto position1 = linalg::Vec3D(1.0, 2.0, 3.0) * angstrom;
    const auto position2 = linalg::Vec3D(6.0, 7.0, 8.0) * angstrom;

    _cellList->determineCellSize(_simulationBox->getBoxDimensions());

    EXPECT_EQ(
        _cellList
            ->getCellIndexOfAtom(_simulationBox->getBoxDimensions(), position1),
        linalg::Vec3Dul(1, 1, 1)
    );
    EXPECT_EQ(
        _cellList
            ->getCellIndexOfAtom(_simulationBox->getBoxDimensions(), position2),
        linalg::Vec3Dul(0, 0, 0)
    );
}

TEST_F(TestCellList, getCellIndexOfAtomWrapsPeriodicBoundaryCoordinates)
{
    molsys::OrthorhombicBox orthoBox{
        {10.0 * angstrom, 10.0 * angstrom, 10.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);
    _cellList->setNumberOfCells(2);
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());

    EXPECT_EQ(
        _cellList->getCellIndexOfAtom(
            _simulationBox->getBoxDimensions(),
            linalg::Vec3D(-5.0, -5.0, -5.0) * angstrom
        ),
        linalg::Vec3Dul(0, 0, 0)
    );
    EXPECT_EQ(
        _cellList->getCellIndexOfAtom(
            _simulationBox->getBoxDimensions(),
            linalg::Vec3D(0.0, 0.0, 0.0) * angstrom
        ),
        linalg::Vec3Dul(1, 1, 1)
    );
    EXPECT_EQ(
        _cellList->getCellIndexOfAtom(
            _simulationBox->getBoxDimensions(),
            linalg::Vec3D(5.0, 5.0, 5.0) * angstrom
        ),
        linalg::Vec3Dul(0, 0, 0)
    );
}

TEST_F(TestCellList, addNeighbouringCellPointers)
{
    auto cell = molsys::Cell();
    cell.setCellIndex(linalg::Vec3Dul(0, 0, 0));

    _cellList->setNumberOfCells(7);
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    _cellList->resizeCells();
    _cellList->determineCellBoundaries(_simulationBox->getBoxDimensions());
    _cellList->addNeighbouringCellPointers(cell);

    const auto &neighbourCells = cell.getNeighbourCells();

    EXPECT_EQ(neighbourCells.size(), 13);
    EXPECT_EQ(neighbourCells[0]->getCellIndex(), linalg::Vec3Dul(6, 6, 6));
    EXPECT_EQ(neighbourCells[1]->getCellIndex(), linalg::Vec3Dul(6, 6, 0));
    EXPECT_EQ(neighbourCells[2]->getCellIndex(), linalg::Vec3Dul(6, 6, 1));
    EXPECT_EQ(neighbourCells[3]->getCellIndex(), linalg::Vec3Dul(6, 0, 6));
    EXPECT_EQ(neighbourCells[4]->getCellIndex(), linalg::Vec3Dul(6, 0, 0));
    EXPECT_EQ(neighbourCells[5]->getCellIndex(), linalg::Vec3Dul(6, 0, 1));
    EXPECT_EQ(neighbourCells[6]->getCellIndex(), linalg::Vec3Dul(6, 1, 6));
    EXPECT_EQ(neighbourCells[7]->getCellIndex(), linalg::Vec3Dul(6, 1, 0));
    EXPECT_EQ(neighbourCells[8]->getCellIndex(), linalg::Vec3Dul(6, 1, 1));
    EXPECT_EQ(neighbourCells[9]->getCellIndex(), linalg::Vec3Dul(0, 6, 6));
    EXPECT_EQ(neighbourCells[10]->getCellIndex(), linalg::Vec3Dul(0, 6, 0));
    EXPECT_EQ(neighbourCells[11]->getCellIndex(), linalg::Vec3Dul(0, 6, 1));
    EXPECT_EQ(neighbourCells[12]->getCellIndex(), linalg::Vec3Dul(0, 0, 6));
}

TEST_F(TestCellList, addNeighbouringCells)
{
    _cellList->setNumberOfCells(7);
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    _cellList->resizeCells();
    _cellList->determineCellBoundaries(_simulationBox->getBoxDimensions());
    _cellList->addNeighbouringCells(1.5 * angstrom);

    for (const auto &cell : _cellList->getCells())
    {
        const auto &neighbourCells = cell.getNeighbourCells();
        EXPECT_EQ(neighbourCells.size(), 62);
    }

    EXPECT_EQ(_cellList->getNumberOfNeighbourCells(), linalg::Vec3Dul(2, 2, 2));
}

TEST_F(TestCellList, addNeighbouringCellsRejectsAliasedPeriodicOffsets)
{
    _cellList->setNumberOfCells(2);
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    _cellList->resizeCells();
    _cellList->determineCellBoundaries(_simulationBox->getBoxDimensions());

    EXPECT_THROW_MSG(
        _cellList->addNeighbouringCells(4.0 * angstrom),
        exc::CellListException,
        "Invalid cell-list layout for x dimension: cell-number must be at "
        "least 2 * neighbour cells + 1 (required 3, configured 2). Decrease "
        "coulomb radius cutoff or increase cell-number."
    );
}

/**
 * @brief testing checkCoulombCutoff method
 *
 */
TEST_F(TestCellList, checkCoulombCutoff)
{
    molsys::OrthorhombicBox orthoBox{
        {50.0 * angstrom, 50.0 * angstrom, 50.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());
    EXPECT_NO_THROW(_cellList->checkCoulombCutoff(200.0 * angstrom));

    EXPECT_THROW_MSG(
        _cellList->checkCoulombCutoff(0.1 * angstrom),
        exc::CellListException,
        "Coulomb cutoff is smaller than half of the largest cell size."
    );
}

TEST_F(TestCellList, resizeCellsRejectsOverflow)
{
    _cellList->setNumberOfCells(std::numeric_limits<int>::max());

    EXPECT_THROW_MSG(
        _cellList->resizeCells(),
        exc::CellListException,
        "Number of cells exceeds the supported size"
    );
}

TEST_F(TestCellList, resizeCellsRejectsZeroDimensions)
{
    _cellList->setNumberOfCells(0);

    EXPECT_THROW_MSG(
        _cellList->resizeCells(),
        exc::CellListException,
        "Number of cells must be positive"
    );
}

/* ---------- clone() copies the configured cell counts ---------- */

TEST_F(TestCellList, clonePreservesNumberOfCellsAndNeighbourCells)
{
    _cellList->setNumberOfCells(4);
    _cellList->setNumberOfNeighbourCells(2);
    Settings settings;
    settings.generalSettings.activateCellListByUser();

    const auto cloned = _cellList->clone();

    ASSERT_NE(cloned, nullptr);
    EXPECT_EQ(cloned->get_nCells(), _cellList->get_nCells());
    EXPECT_EQ(
        cloned->getNumberOfNeighbourCells(),
        _cellList->getNumberOfNeighbourCells()
    );
}

TEST_F(TestCellList, addMoleculesToCellsRejectsNonFinitePositions)
{
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());

    auto molecule = molsys::Molecule();

    const auto atom = std::make_shared<molsys::Atom>();
    const auto nan  = std::numeric_limits<double>::quiet_NaN();
    atom->set_position(linalg::Vec3D(nan, nan, nan) * angstrom);

    molecule.add_atoms(atom);
    _simulationBox->add_molecules(molecule);

    EXPECT_THROW_MSG(
        _cellList->addMoleculesToCells(*_simulationBox),
        exc::CellListException,
        "Invalid atom position during cell-list update - coordinates "
        "are non-finite, the simulation has become unstable"
    );
}

TEST_F(TestCellList, getCellIndexOfAtomWrapsEscapedPositions)
{
    _cellList->determineCellSize(_simulationBox->getBoxDimensions());

    EXPECT_EQ(
        _cellList->getCellIndexOfAtom(
            _simulationBox->getBoxDimensions(),
            linalg::Vec3D(-29.0, 0.0, 0.0) * angstrom
        ),
        linalg::Vec3Dul(1, 1, 1)
    );
}

TEST_F(TestCellList, addMoleculesToCellsRejectsUninitializedCells)
{
    auto cellList = molsys::CellList();
    cellList.determineCellSize(_simulationBox->getBoxDimensions());

    auto molecule = molsys::Molecule();

    const auto atom = std::make_shared<molsys::Atom>();
    atom->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);

    molecule.add_atoms(atom);
    _simulationBox->add_molecules(molecule);

    EXPECT_THROW_MSG(
        cellList.addMoleculesToCells(*_simulationBox),
        exc::CellListException,
        "Invalid cell index during cell-list update - the cell "
        "list is inconsistent, the simulation has become unstable"
    );
}

/**
 * @brief testing updateCellList and setup method
 *
 * TODO: think of a clever way to break this test into smaller tests
 *
 */
TEST_F(TestCellList, updateCellList)
{
    const auto coulombRadiusCutoff = 4.0 * angstrom;
    _cellList->setNumberOfCells(11);
    _cellList->resizeCells();

    Settings settings;
    settings.generalSettings.activateCellListByUser();
    EXPECT_NO_THROW(_cellList->updateCellList(
        *_simulationBox,
        coulombRadiusCutoff,
        settings.generalSettings
    ));

    auto molecule = molsys::Molecule();

    const auto atom1 = std::make_shared<molsys::Atom>();
    const auto atom2 = std::make_shared<molsys::Atom>();

    atom1->set_position(linalg::Vec3D(1.0, 2.0, 3.0) * angstrom);
    atom2->set_position(linalg::Vec3D(6.0, 7.0, 8.0) * angstrom);

    molecule.add_atoms(atom1);
    molecule.add_atoms(atom2);

    _simulationBox->add_molecules(molecule);

    _cellList->setup(*_simulationBox, coulombRadiusCutoff);
    auto cellSizeOld = _cellList->getCellSize();

    molsys::OrthorhombicBox orthoBox{
        {50.0 * angstrom, 50.0 * angstrom, 50.0 * angstrom}
    };
    _simulationBox->setBox(orthoBox, false);

    _cellList->updateCellList(
        *_simulationBox,
        coulombRadiusCutoff,
        settings.generalSettings
    );

    EXPECT_NE(_cellList->getCellSize(), cellSizeOld);

    cellSizeOld = _cellList->getCellSize();
    _cellList->updateCellList(
        *_simulationBox,
        coulombRadiusCutoff,
        settings.generalSettings
    );

    EXPECT_EQ(_cellList->getCellSize(), cellSizeOld);
}
