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

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "atom.hpp"
#include "exceptions.hpp"
#include "frame.hpp"
#include "molecule.hpp"
#include "orthorhombicBox.hpp"
#include "simulationBox.hpp"
#include "throwWithMessage.hpp"
#include "unitSettings.hpp"
#include "units/unit_types.hpp"
#include "units/units.hpp"
#include "vector3d.hpp"
#include "version.hpp"
#include "zarrOutput.hpp"
#include "zarrStore.hpp"

namespace
{
    struct AtomData
    {
        const char *name;
        Pos3D       position;
        Vel3D       velocity;
        Force3D     force;
        Charge      charge;
    };

    const std::vector<AtomData> ATOMS = {
        {.name     = "O",
         .position = linalg::Vec3D{1.0, 2.0, 3.0} * angstrom,
         .velocity = linalg::Vec3D{0.01, 0.02, 0.03} * angstrom / fs,
         .force    = linalg::Vec3D{1.0, 2.0, 3.0} * kcal_per_mol / angstrom,
         .charge   = -0.8 * elementary_charge},
        {.name     = "H",
         .position = linalg::Vec3D{12.0, 2.0, 3.0} * angstrom,
         .velocity = linalg::Vec3D{-0.01, 0.0, 0.0} * angstrom / fs,
         .force    = linalg::Vec3D{-1.0, 0.0, 0.0} * kcal_per_mol / angstrom,
         .charge   = 0.4 * elementary_charge},
        {.name     = "dum",
         .position = linalg::Vec3D{1.0, 1.0, 1.0} * angstrom,
         .velocity = linalg::Vec3D{0.0, 0.0, 0.0} * angstrom / fs,
         .force    = linalg::Vec3D{0.0, 0.0, 0.0} * kcal_per_mol / angstrom,
         .charge   = 0.4 * elementary_charge},
    };

    out::Frame makeFrame(std::size_t nAtoms)
    {
        molsys::SimulationBox simulationBox;
        simulationBox.setBox(
            molsys::OrthorhombicBox{
                {10.0 * angstrom, 11.0 * angstrom, 12.0 * angstrom}
            },
            false
        );

        molsys::Molecule          molecule{MolType{1}};
        std::vector<molsys::Atom> atoms;
        for (std::size_t index = 0; index < nAtoms; ++index)
        {
            const auto  &data = ATOMS[index];
            molsys::Atom atom;
            atom.set_name(data.name);
            atom.set_position(data.position);
            atom.set_velocity(data.velocity);
            atom.set_force(data.force);
            atom.set_partialCharge(data.charge);
            atoms.push_back(atom);
        }
        simulationBox.addMolecule({.molecule = molecule, .atoms = atoms});

        auto frame            = out::Frame{simulationBox};
        frame.potentialEnergy = -1.5 * kcal_per_mol;
        return frame;
    }

    std::string metadata(const std::filesystem::path &path)
    {
        return zarrTest::readFile(path / "zarr.json");
    }

    // values of the first two frames of a per-atom vector array
    std::vector<float> frameValues(
        const std::filesystem::path &value,
        out::zarr::Codec             codec
    )
    {
        auto values =
            zarrTest::readChunk<float>(value / "c" / "0" / "0" / "0", codec);
        values.resize(std::size_t{2} * 9);
        return values;
    }

    bool contains(const std::string &text, const std::string &part)
    {
        return text.find(part) != std::string::npos;
    }
}   // namespace

/**
 * @brief the H5MD groups, arrays and units, values as float32 in PQ units
 *
 */
TEST(TestZarrOutput, writesH5mdLayoutInPqUnits)
{
    const std::filesystem::path path  = "testZarrOutput.traj.zarr";
    const auto                  codec = zarrTest::outputCodec();
    std::filesystem::remove_all(path);

    {
        const UnitSettings unitSettings;
        out::ZarrOutput    output{path.string(), false, unitSettings};
        output.write(makeFrame(3), 10, 5.0 * fs);
        output.write(makeFrame(3), 11, 5.5 * fs);
        output.close();
    }

    EXPECT_EQ(
        metadata(path),
        R"({"zarr_format": 3, "node_type": "group", "attributes": {}})"
    );
    EXPECT_TRUE(contains(
        metadata(path / "h5md"),
        R"("attributes": {"version": [1, 1]})"
    ));
    EXPECT_TRUE(contains(
        metadata(path / "h5md" / "author"),
        R"("attributes": {"name": "PQ"})"
    ));
    const auto creator = metadata(path / "h5md" / "creator");
    EXPECT_TRUE(contains(creator, R"("attributes": {"name": "PQ", "version")"));
    EXPECT_TRUE(contains(creator, CURRENT_VERSION.to_string()));

    const auto all = path / "particles" / "all";
    EXPECT_TRUE(
        contains(metadata(path / "particles"), R"("node_type": "group")")
    );
    EXPECT_EQ(
        zarrTest::readChunk<std::int32_t>(all / "species" / "c" / "0", codec),
        (std::vector<std::int32_t>{8, 1, 0})
    );
    EXPECT_TRUE(contains(
        metadata(all / "box"),
        R"("attributes": {"dimension": [3], "boundary": ["periodic", "periodic", "periodic"]})"
    ));
    EXPECT_TRUE(contains(
        metadata(path / "parameters"),
        R"("attributes": {"atom_names": ["O", "H", "dum"]})"
    ));

    const auto position = metadata(all / "position" / "value");
    EXPECT_TRUE(
        contains(position, R"("shape": [2, 3, 3], "data_type": "float32")")
    );
    EXPECT_TRUE(contains(position, R"("chunk_shape": [100, 3, 3])"));
    EXPECT_TRUE(contains(position, R"("attributes": {"unit": "Angstrom"})"));
    EXPECT_TRUE(contains(
        metadata(all / "velocity" / "value"),
        R"("unit": "Angstrom fs-1")"
    ));
    EXPECT_TRUE(contains(
        metadata(all / "force" / "value"),
        R"("unit": "kcal mol-1 Angstrom-1")"
    ));
    EXPECT_TRUE(
        contains(metadata(all / "charge" / "value"), R"("shape": [2, 3])")
    );
    EXPECT_TRUE(contains(
        metadata(all / "box" / "edges" / "value"),
        R"("shape": [2, 3, 3], "data_type": "float64")"
    ));
    const auto energy = path / "observables" / "potential_energy";
    EXPECT_TRUE(contains(
        metadata(energy / "value"),
        R"("shape": [2], "data_type": "float64")"
    ));

    // the H atom is wrapped into the box
    const auto positions  = frameValues(all / "position" / "value", codec);
    const auto velocities = frameValues(all / "velocity" / "value", codec);
    const auto forces     = frameValues(all / "force" / "value", codec);
    for (std::size_t atomIndex = 0; atomIndex < 3; ++atomIndex)
    {
        const auto &atom     = ATOMS[atomIndex];
        auto        expected = atom.position.numerical_value_in(angstrom);
        if (expected[0] > 5.0)
        {
            expected[0] -= 10.0;
        }

        const auto velocity = atom.velocity.numerical_value_in(angstrom / fs);
        const auto force =
            atom.force.numerical_value_in(kcal_per_mol / angstrom);

        for (std::size_t dim = 0; dim < 3; ++dim)
        {
            const auto index = (3 * atomIndex) + dim;
            EXPECT_FLOAT_EQ(
                positions[index],
                static_cast<float>(expected[dim])
            );
            EXPECT_FLOAT_EQ(positions[index + 9], positions[index]);
            EXPECT_FLOAT_EQ(
                velocities[index],
                static_cast<float>(velocity[dim])
            );
            EXPECT_FLOAT_EQ(forces[index], static_cast<float>(force[dim]));
        }
    }

    auto charges = zarrTest::readChunk<float>(
        all / "charge" / "value" / "c" / "0" / "0",
        codec
    );
    charges.resize(3);
    EXPECT_EQ(charges, (std::vector<float>{-0.8F, 0.4F, 0.4F}));

    auto edges = zarrTest::readChunk<double>(
        all / "box" / "edges" / "value" / "c" / "0" / "0" / "0",
        codec
    );
    edges.resize(9);
    EXPECT_EQ(
        edges,
        (std::vector<double>{10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 12.0})
    );

    auto steps =
        zarrTest::readChunk<std::int64_t>(energy / "step" / "c" / "0", codec);
    auto times =
        zarrTest::readChunk<double>(energy / "time" / "c" / "0", codec);
    auto energies =
        zarrTest::readChunk<double>(energy / "value" / "c" / "0", codec);
    steps.resize(2);
    times.resize(2);
    energies.resize(2);
    EXPECT_EQ(steps, (std::vector<std::int64_t>{10, 11}));
    EXPECT_EQ(times, (std::vector<double>{5.0, 5.5}));
    EXPECT_EQ(energies, (std::vector<double>{-1.5, -1.5}));

    std::filesystem::remove_all(path);
}

/**
 * @brief user output units change the unit labels and the values, like in
 * the H5MD output
 *
 */
TEST(TestZarrOutput, followsTheOutputUnits)
{
    const std::filesystem::path path  = "testZarrOutputUnits.traj.zarr";
    const auto                  codec = zarrTest::outputCodec();
    std::filesystem::remove_all(path);

    auto units     = H5MDUnitDefaults;
    units.box      = UnitChoice<"nm", mstd::units::nm>{};
    units.position = UnitChoice<"nm", mstd::units::nm>{};
    units.force    = UnitChoice<
           "eV Angstrom-1",
           mstd::units::electronvolt / mstd::units::angstrom>{};

    UnitSettings unitSettings;
    unitSettings.set_outputUnitsByUser(units);

    {
        out::ZarrOutput output{path.string(), false, unitSettings};
        output.write(makeFrame(1), 0, 0.0 * fs);
        output.close();
    }

    const auto all = path / "particles" / "all";
    EXPECT_TRUE(contains(
        metadata(all / "position" / "value"),
        R"("attributes": {"unit": "nm"})"
    ));
    EXPECT_TRUE(contains(
        metadata(all / "box" / "edges" / "value"),
        R"("attributes": {"unit": "nm"})"
    ));
    EXPECT_TRUE(contains(
        metadata(all / "force" / "value"),
        R"("attributes": {"unit": "eV Angstrom-1"})"
    ));

    auto positions = zarrTest::readChunk<float>(
        all / "position" / "value" / "c" / "0" / "0" / "0",
        codec
    );
    positions.resize(3);
    EXPECT_FLOAT_EQ(positions[0], 0.1F);
    EXPECT_FLOAT_EQ(positions[1], 0.2F);
    EXPECT_FLOAT_EQ(positions[2], 0.3F);

    auto forces = zarrTest::readChunk<float>(
        all / "force" / "value" / "c" / "0" / "0" / "0",
        codec
    );
    forces.resize(3);
    EXPECT_NEAR(forces[0], 0.0433641, 1e-6);
    EXPECT_NEAR(forces[2], 0.1300923, 1e-6);

    auto edges = zarrTest::readChunk<double>(
        all / "box" / "edges" / "value" / "c" / "0" / "0" / "0",
        codec
    );
    edges.resize(9);
    EXPECT_NEAR(edges[0], 1.0, 1e-12);
    EXPECT_NEAR(edges[4], 1.1, 1e-12);
    EXPECT_NEAR(edges[8], 1.2, 1e-12);

    std::filesystem::remove_all(path);
}

/**
 * @brief full chunks are on disk before close; close adds the rest
 *
 */
TEST(TestZarrOutput, writesFullChunksBeforeClose)
{
    const std::filesystem::path path = "testZarrOutputChunks.traj.zarr";
    const auto value = path / "observables" / "potential_energy" / "value";
    std::filesystem::remove_all(path);

    const UnitSettings unitSettings;
    out::ZarrOutput    output{path.string(), true, unitSettings};
    output.close();
    EXPECT_FALSE(std::filesystem::exists(path / "observables"));

    for (std::size_t step = 0; step <= out::ZARR_CHUNK_FRAMES; ++step)
    {
        output.write(makeFrame(2), step, static_cast<double>(step) * fs);
    }

    EXPECT_TRUE(contains(metadata(value), R"("shape": [100])"));
    EXPECT_TRUE(std::filesystem::exists(value / "c" / "0"));
    EXPECT_FALSE(std::filesystem::exists(value / "c" / "1"));

    output.close();
    EXPECT_TRUE(contains(metadata(value), R"("shape": [101])"));
    EXPECT_TRUE(std::filesystem::exists(value / "c" / "1"));

    std::filesystem::remove_all(path);
}

/**
 * @brief without frames (output_freq = 0) no store is created
 *
 */
TEST(TestZarrOutput, writesNothingWithoutFrames)
{
    const std::filesystem::path path = "testZarrOutputEmpty.traj.zarr";
    const UnitSettings          unitSettings;
    std::filesystem::remove_all(path);

    {
        out::ZarrOutput output{path.string(), false, unitSettings};
        output.close();
    }

    EXPECT_FALSE(std::filesystem::exists(path));
}

/**
 * @brief a target that appears before the first frame is checked again
 *
 */
TEST(TestZarrOutput, checksTheTargetAgainAtTheFirstFrame)
{
    const std::filesystem::path path     = "testZarrOutputLate.traj.zarr";
    const auto                  fileName = path.string();
    const UnitSettings          unitSettings;
    std::filesystem::remove_all(path);

    {
        out::ZarrOutput output{fileName, false, unitSettings};
        std::ofstream{path} << "data";

        EXPECT_THROW_MSG(
            output.write(makeFrame(1), 0, 0.0 * fs),
            exc::InputFileException,
            "File already exists - fileName = " + fileName
        );
    }
    EXPECT_TRUE(std::filesystem::is_regular_file(path));
    std::filesystem::remove_all(path);

    {
        out::ZarrOutput output{fileName, true, unitSettings};
        std::filesystem::create_directories(path);
        std::ofstream{path / "keep.txt"} << "data";

        EXPECT_THROW_MSG(
            output.write(makeFrame(1), 0, 0.0 * fs),
            exc::InputFileException,
            "Directory is not a Zarr store and is not replaced - fileName = " +
                fileName
        );
    }
    EXPECT_TRUE(std::filesystem::exists(path / "keep.txt"));

    std::filesystem::remove_all(path);
}

/**
 * @brief errors are reported, not silently ignored
 *
 */
TEST(TestZarrOutput, throwsOnInvalidUse)
{
    const std::filesystem::path path     = "testZarrOutputErrors.traj.zarr";
    const auto                  fileName = path.string();
    const UnitSettings          unitSettings;
    std::filesystem::remove_all(path);

    {
        out::ZarrOutput output{fileName, false, unitSettings};
        output.write(makeFrame(3), 0, 0.0 * fs);

        EXPECT_THROW_MSG(
            output.write(makeFrame(2), 1, 1.0 * fs),
            exc::InputFileException,
            "Zarr output needs the same number of atoms in every frame"
        );
    }

    EXPECT_THROW_MSG(
        out::ZarrOutput(fileName, false, unitSettings),
        exc::InputFileException,
        "File already exists - fileName = " + fileName
    );

    // an existing store is replaced with the first frame
    {
        out::ZarrOutput output{fileName, true, unitSettings};
        EXPECT_TRUE(std::filesystem::exists(path / "particles"));

        output.write(makeFrame(1), 0, 0.0 * fs);
        output.close();
    }
    EXPECT_TRUE(contains(
        metadata(path / "particles" / "all" / "position" / "value"),
        R"("shape": [1, 1, 3])"
    ));

    // a directory that is not a store is kept
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
    std::ofstream{path / "keep.txt"} << "data";

    EXPECT_THROW_MSG(
        out::ZarrOutput(fileName, true, unitSettings),
        exc::InputFileException,
        "Directory is not a Zarr store and is not replaced - fileName = " +
            fileName
    );
    EXPECT_TRUE(std::filesystem::exists(path / "keep.txt"));

    std::filesystem::remove_all(path);
}

/**
 * @brief the store is created with missing parent directories
 *
 */
TEST(TestZarrOutput, createsMissingParentDirectories)
{
    const std::filesystem::path root = "testZarrOutputParent";
    const auto                  path = root / "run" / "traj.zarr";
    const UnitSettings          unitSettings;
    std::filesystem::remove_all(root);

    {
        out::ZarrOutput output{path.string(), false, unitSettings};
        output.write(makeFrame(1), 0, 0.0 * fs);
        output.close();
    }

    EXPECT_TRUE(std::filesystem::exists(path / "zarr.json"));
    std::filesystem::remove_all(root);
}
