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

#include <filesystem>
#include <format>
#include <string>

#include "exceptions.hpp"
#include "output.hpp"
#include "throwWithMessage.hpp"

struct TestOutputUtils
{
    static void openFile(out::Output &output);
};

void TestOutputUtils::openFile(out::Output &output) { output._openFile(); }

/**
 * @brief tests that the file is opened with the first write, not the
 * construction
 *
 */
TEST(TestOutput, testFileIsOpenedLazily)
{
    const std::string testFileName = "test_output.txt";
    std::filesystem::remove(testFileName);

    auto output = out::Output(testFileName);

    EXPECT_EQ(output.get_fileName(), testFileName);
    EXPECT_FALSE(std::filesystem::exists(testFileName));

    EXPECT_NO_THROW(TestOutputUtils::openFile(output));
    EXPECT_TRUE(std::filesystem::exists(testFileName));

    EXPECT_NO_THROW(output.close());
    std::filesystem::remove(testFileName);
}

/**
 * @brief tests that a file that cannot be opened is reported
 *
 */
TEST(TestOutput, testSpecialOpenFile)
{
    const std::string testDirName = "test_output_dir";
    std::filesystem::create_directory(testDirName);

    auto output = out::Output(testDirName);

    EXPECT_THROW_MSG(
        TestOutputUtils::openFile(output),
        exc::InputFileException,
        std::format("Could not open file - fileName = {}", testDirName)
    );

    std::filesystem::remove(testDirName);
}
