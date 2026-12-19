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

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>

#include "atom.hpp"
#include "exceptions.hpp"
#include "frame.hpp"
#include "h5mdOutput.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "throwWithMessage.hpp"
#include "unitSettings.hpp"
#include "units/units.hpp"

namespace
{
    out::Frame makeFrame()
    {
        molsys::SimulationBox simulationBox;
        simulationBox.setBox(
            molsys::OrthorhombicBox{
                {10.0 * angstrom, 11.0 * angstrom, 12.0 * angstrom}
            },
            false
        );

        molsys::Molecule molecule{MolType{1}};
        for (const auto *name : {"O", "D", "dum"})
        {
            auto atom = std::make_shared<molsys::Atom>();
            atom->set_name(name);
            atom->set_position({1.0 * angstrom, 2.0 * angstrom, 3.0 * angstrom}
            );
            molecule.add_atoms(atom);
            simulationBox.add_atoms(atom);
        }
        simulationBox.add_molecules(molecule);

        return out::Frame{simulationBox};
    }
}   // namespace

/**
 * @brief without HDF5 the H5MD output writes nothing; with it, a file is
 * written (its content is checked in testH5mdOutputContent)
 *
 */
TEST(TestH5mdOutput, writesOnlyWithHdf5)
{
    const std::string fileName = "testH5mdOutput.h5md";
    std::filesystem::remove(fileName);

    UnitSettings unitSettings;

    if (!out::H5mdOutput::available())
    {
        {
            const auto      step = 10;
            out::H5mdOutput output{fileName, true, unitSettings};
            output.write(makeFrame(), step, 0.5 * fs * step);
            output.close();
        }
        EXPECT_FALSE(std::filesystem::exists(fileName));
        return;
    }

    // without frames (output_freq = 0) no file is created
    {
        out::H5mdOutput output{fileName, false, unitSettings};
        output.close();
    }
    EXPECT_FALSE(std::filesystem::exists(fileName));

    {
        const auto      step = 10;
        out::H5mdOutput output{fileName, false, unitSettings};
        output.write(makeFrame(), step, 0.5 * fs * step);
        output.close();
    }

    EXPECT_TRUE(std::filesystem::exists(fileName));
    EXPECT_THROW_MSG(
        out::H5mdOutput(fileName, false, unitSettings),
        exc::InputFileException,
        "File already exists - fileName = " + fileName
    );

    std::filesystem::remove(fileName);
}
