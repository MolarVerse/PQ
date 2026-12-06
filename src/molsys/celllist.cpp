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

#include "celllist.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <string_view>

#include "cell.hpp"
#include "exceptions.hpp"
#include "generalSettings.hpp"
#include "globalTimer.hpp"
#include "molecule.hpp"
#include "simulationBox.hpp"

namespace molsys
{

    /**
     * @brief clone cell list
     *
     * @return std::shared_ptr<CellList>
     */
    std::shared_ptr<CellList> CellList::clone() const
    {
        return std::make_shared<CellList>(*this);
    }

    /**
     * @brief get linearized cell index
     *
     * @param cellIndices
     * @return size_t
     */
    size_t CellList::getCellIndex(const linalg::Vec3Dul &cellIndices) const
    {
        const auto outerProduct = cellIndices[0] * _nCells[1] * _nCells[2];

        return outerProduct + (cellIndices[1] * _nCells[2]) + cellIndices[2];
    }

    /**
     * @brief setup cell list
     *
     * @details following steps are preformed:
     * 1) determine the cell size
     * 2) check if coulomb cutoff is smaller than half of the largest cell size
     * 3) determine the cell boundaries
     * 4) add neighbouring cells
     *
     * @param simulationBox
     * @param coulombRadiusCutoff The Coulomb radius cut-off distance used to
     * check for interactions beyond the specified cut-off
     */
    void CellList::setup(
        const SimulationBox &simulationBox,
        const Distance      &coulombRadiusCutoff
    )
    {
        _oldBoxDimensions = simulationBox.getBoxDimensions();
        _oldBoxAngles     = simulationBox.getBoxAngles();

        determineCellSize(simulationBox.getBoxDimensions());

        checkCoulombCutoff(coulombRadiusCutoff);

        determineCellBoundaries(simulationBox.getBoxDimensions());

        addNeighbouringCells(coulombRadiusCutoff);
    }

    /**
     * @brief determine cell size
     *
     * @param box
     *
     * @throws exc::CellListException if a box dimension is non-finite or
     * not positive, meaning the simulation has become unstable
     */
    void CellList::determineCellSize(const Pos3D &box)
    {
        if (!linalg::isFinite(box) || linalg::min(box) <= 0.0)
        {
            throw exc::CellListException(
                "Invalid simulation box dimensions during cell-list setup - "
                "box dimensions must be finite and positive, the simulation "
                "has become unstable"
            );
        }

        _cellSize = box / linalg::Vec3D(_nCells);
    }

    /**
     * @brief check if coulomb cutoff is smaller than half of the largest cell
     * size
     *
     * @throws exc::CellListException if coulomb cutoff is smaller than
     * half of the largest cell size
     *
     * @param coulombCutoff
     */
    void CellList::checkCoulombCutoff(const Pos &coulombCutoff) const
    {
        if (coulombCutoff < linalg::max(_cellSize) / 2.0)
            throw exc::CellListException(
                "Coulomb cutoff is smaller than half of the largest cell size."
            );
    }

    /**
     * @brief determine cell boundaries
     *
     * @param box
     */
    void CellList::determineCellBoundaries(const Pos3D &box)
    {
        for (size_t i = 0; i < _nCells[0]; ++i)
        {
            for (size_t j = 0; j < _nCells[1]; ++j)
            {
                for (size_t k = 0; k < _nCells[2]; ++k)
                {
                    const auto ijk       = linalg::Vec3Dul(i, j, k);
                    const auto cellIndex = getCellIndex(ijk);
                    auto      *cell      = &_cells[cellIndex];

                    cell->setLowerBoundary(
                        -box / 2.0 + linalg::Vec3D(ijk) * _cellSize
                    );
                    cell->setUpperBoundary(
                        -box / 2.0 + (linalg::Vec3D(ijk) + 1) * _cellSize
                    );

                    cell->setCellIndex(ijk);
                }
            }
        }
    }

    /**
     * @brief add neighbouring cells
     *
     * @param coulombCutoff
     */
    void CellList::addNeighbouringCells(const Pos &coulombCutoff)
    {
        const auto coulCutoff = Pos3D{coulombCutoff};
        _nNeighbourCells      = linalg::Vec3Dul(ceil(coulCutoff / _cellSize));

        const auto     requiredCells = _nNeighbourCells * 2 + 1;
        constexpr auto axisNames =
            std::array<std::string_view, 3>{"x", "y", "z"};

        for (size_t i = 0; i < axisNames.size(); ++i)
        {
            if (_nCells[i] < requiredCells[i])
            {
                throw exc::CellListException(
                    std::format(
                        "Invalid cell-list layout for {} dimension: "
                        "cell-number "
                        "must be at least 2 * neighbour cells + 1 "
                        "(required {}, configured {}). Decrease coulomb radius "
                        "cutoff or increase cell-number.",
                        axisNames.at(i),
                        requiredCells[i],
                        _nCells[i]
                    )
                );
            }
        }

        auto addCell = [this](auto &cell)
        { addNeighbouringCellPointers(cell); };

        std::ranges::for_each(_cells, addCell);
    }

    /**
     * @brief add neighbouring cell pointers to a cell
     *
     * @param cell
     */
    void CellList::addNeighbouringCellPointers(Cell &cell)
    {
        const auto totalCellNeighbours = prod(_nNeighbourCells * 2 + 1);

        const auto nNeighCells0 = static_cast<int>(_nNeighbourCells[0]);
        const auto nNeighCells1 = static_cast<int>(_nNeighbourCells[1]);
        const auto nNeighCells2 = static_cast<int>(_nNeighbourCells[2]);

        for (int i = -nNeighCells0; i <= nNeighCells0; ++i)
        {
            for (int j = -nNeighCells1; j <= nNeighCells1; ++j)
            {
                for (int k = -nNeighCells2; k <= nNeighCells2; ++k)
                {
                    const auto ijk = linalg::Vec3Di(i, j, k);

                    if (ijk == linalg::Vec3Di(0, 0, 0))
                        continue;

                    auto neighCellIndex =
                        ijk + linalg::Vec3Di(cell.getCellIndex());
                    auto indices =
                        linalg::Vec3D(neighCellIndex) / linalg::Vec3D(_nCells);
                    indices = floor(indices);
                    neighCellIndex -=
                        linalg::Vec3Di(_nCells) * linalg::Vec3Di(indices);

                    const auto scalarIndex = linalg::Vec3Dul(neighCellIndex);
                    const auto neighCellIndexScalar = getCellIndex(scalarIndex);

                    Cell *neighbourCell = &_cells[neighCellIndexScalar];

                    cell.addNeighbourCell(neighbourCell);

                    const auto nNeighCells = cell.getNumberOfNeighbourCells();

                    if (nNeighCells == (totalCellNeighbours - 1) / 2)
                        return;
                }
            }
        }
    }

    /**
     * @brief update cell list after during simulation
     *
     * @details it checks if the box size has changed and if so it clears the
     * cell list and sets it up again then it clears all molecular and atomic
     * information in the cells (for the case the box size has not changed) and
     * add the molecules and atom pointers again to the cells depending on their
     * new positions
     *
     * @param simulationBox
     * @param coulombRadiusCutoff The Coulomb radius cut-off distance used to
     * check for interactions beyond the specified cut-off
     * @param generalSettings The general settings used to configure the cell
     * list, such as computational resources and execution preferences.
     */
    void CellList::updateCellList(
        SimulationBox         &simulationBox,
        const Distance        &coulombRadiusCutoff,
        const GeneralSettings &generalSettings
    )
    {
        if (!generalSettings.isCellListActivated())
            return;

        auto _ = scopedTimer(TimerId::CellList, "Update");

        if (_hasBoxSizeChanged(simulationBox))
        {
            _cells.clear();
            resizeCells();
            setup(simulationBox, coulombRadiusCutoff);
        }

        auto clearMoleculesAndAtoms = [](auto &cell)
        {
            cell.clearMolecules();
            cell.clearAtoms();
        };

        std::ranges::for_each(_cells, clearMoleculesAndAtoms);

        addMoleculesToCells(simulationBox);
    }

    /**
     * @brief add molecules and atom pointers to cells
     *
     * @details it is not sufficient to just add the molecules to the cells,
     * because this program works on an atom based cutoff scheme therefore e.g.
     * the center of mass of a molecule could be in one cell, but some of its
     * atoms could be in a neighbouring cell
     *
     * @param simulationBox
     * @throws exc::CellListException if an atom position is non-finite or
     * maps outside the cell list, meaning the simulation has become unstable
     */
    void CellList::addMoleculesToCells(SimulationBox &simulationBox)
    {
        const auto &box        = simulationBox.getBoxDimensions();
        const auto  nMolecules = simulationBox.getNumberOfMolecules();

        for (size_t i = 0; i < nMolecules; ++i)
        {
            auto *molecule = &simulationBox.getMolecule(i);
            auto  mapCellIndexToAtomPointers =
                std::map<size_t, std::vector<Atom *>>();

            const auto nAtomsInMolecule = molecule->getNumberOfAtoms();

            for (AtomIndex j{0}; j.get() < nAtomsInMolecule; ++j)
            {
                auto      *atom     = &molecule->getAtom(j);
                const auto position = molecule->getAtomPosition(j);

                const auto atomCellIndices = getCellIndexOfAtom(box, position);
                const auto cellIndexScalar = getCellIndex(atomCellIndices);

                if (cellIndexScalar >= _cells.size())
                {
                    throw exc::CellListException(
                        "Invalid cell index during cell-list update - the cell "
                        "list is inconsistent, the simulation has become "
                        "unstable"
                    );
                }

                mapCellIndexToAtomPointers[cellIndexScalar].push_back(atom);
            }

            auto addMoleculeAndAtomPointersToCell = [this, molecule](auto &pair)
            {
                const auto &[cellIndex, atomPointers] = pair;
                _cells[cellIndex].addMolecule(molecule);
                _cells[cellIndex].addAtoms(atomPointers);
            };

            std::ranges::for_each(
                mapCellIndexToAtomPointers,
                addMoleculeAndAtomPointersToCell
            );
        }
    }

    /**
     * @brief Assign molecule hybrid-zone indices for all cells.
     */
    void CellList::assignMoleculeHybridZoneIndices()
    {
        for (auto &cell : _cells) cell.assignMoleculeHybridZoneIndices();
    }

    /**
     * @brief Assign water molecule indices for all cells.
     *
     * @param simulationBox simulation box containing molecules
     * @param waterModelSettings water model settings used to identify water
     * molecules in the cells
     */
    void CellList::assignWaterMoleculeIndices(
        const SimulationBox      &simulationBox,
        const WaterModelSettings &waterModelSettings
    )
    {
        for (auto &cell : _cells)
            cell.assignWaterMoleculeIndices(simulationBox, waterModelSettings);
    }

    /**
     * @brief get cell index of atom
     *
     * @details the position is wrapped into the box in floating point before
     * the conversion to an unsigned index, so out-of-box coordinates on either
     * side map to the correct cell without relying on unsigned wrap-around
     *
     * @param box
     * @param position
     * @return linalg::Vec3Dul
     * @throws exc::CellListException if the position is non-finite, meaning
     * the simulation has become unstable
     */
    linalg::Vec3Dul CellList::getCellIndexOfAtom(
        const Pos3D &box,
        const Pos3D &position
    ) const
    {
        if (!linalg::isFinite(position))
        {
            throw exc::CellListException(
                "Invalid atom position during cell-list update - coordinates "
                "are non-finite, the simulation has become unstable"
            );
        }

        const auto inCellUnits = (position + box / 2.0) / _cellSize;
        const auto nCells      = linalg::Vec3D(_nCells);

        const auto wrapped = inCellUnits - nCells * floor(inCellUnits / nCells);

        return linalg::Vec3Dul(wrapped);
    }

    /**
     * @brief resize cells
     *
     */
    void CellList::resizeCells()
    {
        auto numberOfCells = size_t{1};

        for (const auto numberOfCellsInDimension : _nCells)
        {
            if (numberOfCellsInDimension <= 0)
                throw exc::CellListException(
                    "Number of cells must be positive"
                );

            if (numberOfCellsInDimension > _cells.max_size() / numberOfCells)
                throw exc::CellListException(
                    "Number of cells exceeds the supported size"
                );

            numberOfCells *= numberOfCellsInDimension;
        }

        _cells.resize(numberOfCells);
    }

    /**
     * @brief add cell to cell list
     *
     * @param cell
     */
    void CellList::addCell(const Cell &cell) { _cells.push_back(cell); }

    /*****************************
     *                           *
     * standard activate methods *
     *                           *
     *****************************/

    /***************************
     *                         *
     * standard getter methods *
     *                         *
     ***************************/

    /**
     * @brief get number of cells
     *
     * @return linalg::Vec3Dul
     */
    linalg::Vec3Dul CellList::get_numberOfCells() const { return _nCells; }

    /**
     * @brief get number of neighbour cells
     *
     * @return linalg::Vec3Dul
     */
    linalg::Vec3Dul CellList::getNumberOfNeighbourCells() const
    {
        return _nNeighbourCells;
    }

    /**
     * @brief get cell size
     *
     * @return const Pos3D&
     */
    const Pos3D &CellList::getCellSize() const { return _cellSize; }

    /**
     * @brief get cells
     *
     * @return const std::vector<Cell>&
     */
    const std::vector<Cell> &CellList::getCells() const { return _cells; }

    /**
     * @brief get cell by index
     *
     * @param index
     * @return Cell&
     */
    Cell &CellList::getCell(size_t index) { return _cells[index]; }

    /***************************
     *                         *
     * standard setter methods *
     *                         *
     ***************************/

    /**
     * @brief set number of cells
     *
     * @param nCells
     */
    void CellList::setNumberOfCells(size_t nCells)
    {
        _nCells = {nCells, nCells, nCells};
    }

    /**
     * @brief set number of neighbour cells
     *
     * @param nCells
     */
    void CellList::setNumberOfNeighbourCells(size_t nCells)
    {
        _nNeighbourCells = linalg::Vec3Dul(nCells);
    }

    /**
     * @brief checks if the box size has changed
     *
     * @param simulationBox
     * @return bool
     */
    bool CellList::_hasBoxSizeChanged(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        const auto &boxDimensions = simulationBox.getBoxDimensions();
        const auto &boxAngles     = simulationBox.getBoxAngles();

        return !_oldBoxDimensions.has_value() ||
               _oldBoxDimensions.value() != boxDimensions ||
               !_oldBoxAngles.has_value() || _oldBoxAngles.value() != boxAngles;
    }

}   // namespace molsys
