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

#include <string>
#include <vector>

#include "enums/cv.hpp"
#include "exceptions.hpp"
#include "strongTypes.hpp"
#include "testCVFile.hpp"
#include "throwWithMessage.hpp"

namespace
{
    std::vector<GlobalAtomIndex> indices(
        const std::vector<GlobalAtomIndex> &values
    )
    {
        std::vector<GlobalAtomIndex> result;
        result.reserve(values.size());
        for (const auto value : values)
        {
            result.emplace_back(value);
        }

        return result;
    }
}   // namespace

class TestCVSection : public TestCVFile
{
};

/**
 * @brief a CV is stored with its label, its type and the 0-based indices of
 * its atoms (the file counts from 1)
 */
TEST_F(TestCVSection, distance)
{
    _read("cvs\nbond distance atoms=1,2\nend\n");

    const auto spec = _cvSpecManager.getCVSpec(CVLabel("bond"));

    ASSERT_TRUE(spec.has_value());
    EXPECT_EQ(spec->label, CVLabel("bond"));
    EXPECT_EQ(spec->type, CVType::Distance);
    EXPECT_EQ(
        spec->atomIndices,
        indices({GlobalAtomIndex{0}, GlobalAtomIndex{1}})
    );
}

/**
 * @brief angles and dihedrals take three and four atoms, in the given order
 */
TEST_F(TestCVSection, angleAndDihedral)
{
    _read(
        "cvs\n"
        "bend angle atoms=5,2,9\n"
        "torsion dihedral atoms=4,3,2,1\n"
        "end\n"
    );

    const auto bend    = _cvSpecManager.getCVSpec(CVLabel("bend"));
    const auto torsion = _cvSpecManager.getCVSpec(CVLabel("torsion"));

    ASSERT_TRUE(bend.has_value());
    ASSERT_TRUE(torsion.has_value());
    EXPECT_EQ(bend->type, CVType::Angle);
    EXPECT_EQ(
        bend->atomIndices,
        indices({GlobalAtomIndex{4}, GlobalAtomIndex{1}, GlobalAtomIndex{8}})
    );
    EXPECT_EQ(torsion->type, CVType::Dihedral);
    EXPECT_EQ(
        torsion->atomIndices,
        indices(
            {GlobalAtomIndex{3},
             GlobalAtomIndex{2},
             GlobalAtomIndex{1},
             GlobalAtomIndex{0}}
        )
    );
}

/**
 * @brief the type and the key are not case sensitive, the label is
 */
TEST_F(TestCVSection, caseOfTheTypeKeyAndLabel)
{
    _read(
        "cvs\n"
        "Bond DISTANCE ATOMS=1,2\n"
        "bond Angle Atoms=1,2,3\n"
        "end\n"
    );

    ASSERT_TRUE(_cvSpecManager.getCVSpec(CVLabel("Bond")).has_value());
    ASSERT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_EQ(
        _cvSpecManager.getCVSpec(CVLabel("Bond"))->type,
        CVType::Distance
    );
    EXPECT_EQ(_cvSpecManager.getCVSpec(CVLabel("bond"))->type, CVType::Angle);
}

/**
 * @brief the atoms can be given as ranges
 */
TEST_F(TestCVSection, atomRanges)
{
    _read(
        "cvs\n"
        "bend angle atoms=3-5\n"
        "torsion dihedral atoms=1,7-9\n"
        "end\n"
    );

    EXPECT_EQ(
        _cvSpecManager.getCVSpec(CVLabel("bend"))->atomIndices,
        indices({GlobalAtomIndex{2}, GlobalAtomIndex{3}, GlobalAtomIndex{4}})
    );
    EXPECT_EQ(
        _cvSpecManager.getCVSpec(CVLabel("torsion"))->atomIndices,
        indices(
            {GlobalAtomIndex{0},
             GlobalAtomIndex{6},
             GlobalAtomIndex{7},
             GlobalAtomIndex{8}}
        )
    );
}

/**
 * @brief blank lines, comments and trailing comments are ignored
 */
TEST_F(TestCVSection, commentsAndBlankLines)
{
    _read(
        "# a file of CVs\n"
        "\n"
        "cvs   # the section\n"
        "\n"
        "  bond distance atoms=1,2   # first\n"
        "  # a comment in between\n"
        "  bend angle atoms=1,2,3\n"
        "end\n"
    );

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bend")).has_value());
}

/**
 * @brief the section keyword and its end are not case sensitive
 */
TEST_F(TestCVSection, caseOfTheSectionKeywords)
{
    _read("CVS\nbond distance atoms=1,2\nEND\n");

    EXPECT_TRUE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
}

/**
 * @brief an empty section is fine
 */
TEST_F(TestCVSection, emptySection)
{
    EXPECT_NO_THROW(_read("cvs\nend\n"));
    EXPECT_FALSE(_cvSpecManager.getCVSpec(CVLabel("bond")).has_value());
}

/**
 * @brief a CV line needs a label and a type
 */
TEST_F(TestCVSection, tooFewElements)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond\nend\n"),
        exc::CVFileException,
        "Line 2 has fewer than 2 elements"
    );
}

/**
 * @brief an unknown type is refused
 */
TEST_F(TestCVSection, invalidType)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond torsion atoms=1,2\nend\n"),
        exc::CVFileException,
        "Line 2 has an invalid CV type: torsion"
    );
}

/**
 * @brief the atoms key is required
 */
TEST_F(TestCVSection, missingAtomsKey)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance\nend\n"),
        exc::CVFileException,
        "Line 2: missing required key 'atoms' for CV type Distance"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle selection=1,2,3\nend\n"),
        exc::CVFileException,
        "Line 2: missing required key 'atoms' for CV type Angle"
    );
}

/**
 * @brief the number of atoms has to match the type
 */
TEST_F(TestCVSection, wrongNumberOfAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2,3\nend\n"),
        exc::CVFileException,
        "Line 2 does not contain the correct number of atom indices for CV "
        "type Distance. Expected 2. Found 3."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle atoms=1,2\nend\n"),
        exc::CVFileException,
        "Line 2 does not contain the correct number of atom indices for CV "
        "type Angle. Expected 3. Found 2."
    );
    EXPECT_THROW_MSG(
        _read("cvs\ntorsion dihedral atoms=1,2,3\nend\n"),
        exc::CVFileException,
        "Line 2 does not contain the correct number of atom indices for CV "
        "type Dihedral. Expected 4. Found 3."
    );
}

/**
 * @brief an atom may appear only once in a CV; the message counts from 1
 */
TEST_F(TestCVSection, repeatedAtom)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=3,3\nend\n"),
        exc::CVFileException,
        "Line 2: atom 3 appears more than once in CV 'bond'"
    );
    EXPECT_THROW_MSG(
        _read("cvs\ntorsion dihedral atoms=1,2,3,1\nend\n"),
        exc::CVFileException,
        "Line 2: atom 1 appears more than once in CV 'torsion'"
    );
}

/**
 * @brief keys that the CV type does not know are refused and listed
 */
TEST_F(TestCVSection, unexpectedKey)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2 unit=nm\nend\n"),
        exc::CVFileException,
        "Line 2: unexpected keys found in CV specification: unit: nm"
    );
}

/**
 * @brief atom indices are counted from 1
 */
TEST_F(TestCVSection, atomIndexZero)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=0,2\nend\n"),
        exc::CVFileException,
        "Line 2: atom index 0 is invalid, indices are 1-based"
    );
}

/**
 * @brief a selection that cannot be parsed is refused with the reason
 */
TEST_F(TestCVSection, invalidAtoms)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,,2\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '1,,2' for CV type Distance: An atom "
        "index in the selection is invalid. Must be a valid integer."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=-1,2\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '-1,2' for CV type Distance: The start "
        "index of the selection is invalid. Must be a valid integer."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '' for CV type Distance: The selection "
        "is empty."
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbend angle atoms=1-2-3\nend\n"),
        exc::CVFileException,
        "Line 2: invalid atom indices '1-2-3' for CV type Angle: The end "
        "index of the selection is invalid. Must be a valid integer."
    );
}

/**
 * @brief two CVs with the same label are refused, the second line is named
 */
TEST_F(TestCVSection, duplicateLabel)
{
    EXPECT_THROW_MSG(
        _read(
            "cvs\n"
            "bond distance atoms=1,2\n"
            "\n"
            "bond distance atoms=3,4\n"
            "end\n"
        ),
        exc::CVFileException,
        "Line 4: CV with label 'bond' already exists in registry"
    );
}

/**
 * @brief a malformed key-value pair is refused with its line
 */
TEST_F(TestCVSection, malformedKeyValue)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms\nend\n"),
        exc::CVFileException,
        "Invalid key-value pair 'atoms' at line 2"
    );
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2 atoms=3,4\nend\n"),
        exc::CVFileException,
        "Duplicate key 'atoms' in key-value pair 'atoms=3,4' at line 2"
    );
}

/**
 * @brief a section that is not closed is refused
 */
TEST_F(TestCVSection, missingEnd)
{
    EXPECT_THROW_MSG(
        _read("cvs\nbond distance atoms=1,2\n"),
        exc::CVFileException,
        "Section cvs section ended abnormally in file " + _fileName + "!"
    );
}

/**
 * @brief labels that would clash with the other columns of the output file are
 * refused, similar ones are allowed
 */
TEST_F(TestCVSection, reservedLabels)
{
    for (const std::string label : {"step", "time", "bias_total", "bias_1_d"})
    {
        EXPECT_THROW_MSG(
            _read("cvs\n" + label + " distance atoms=1,2\nend\n"),
            exc::CVFileException,
            "Line 2: the CV label '" + label +
                "' is reserved for the output file - \"step\", \"time\" and "
                "labels starting with \"bias_\" are not allowed"
        );
    }

    EXPECT_NO_THROW(_read(
        "cvs\n"
        "bias distance atoms=1,2\n"
        "timestep distance atoms=1,2\n"
        "my_bias_1 distance atoms=1,2\n"
        "end\n"
    ));
}

/**
 * @brief the CVs are kept in the order of the file
 */
TEST_F(TestCVSection, orderOfTheFile)
{
    _read(
        "cvs\n"
        "zeta distance atoms=1,2\n"
        "alpha angle atoms=1,2,3\n"
        "mid distance atoms=2,3\n"
        "end\n"
    );

    const auto &specs = _cvSpecManager.get_specs();
    ASSERT_EQ(specs.size(), 3);
    EXPECT_EQ(specs[0].label, CVLabel("zeta"));
    EXPECT_EQ(specs[1].label, CVLabel("alpha"));
    EXPECT_EQ(specs[2].label, CVLabel("mid"));
}
