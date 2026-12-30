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

#ifndef TESTS__INCLUDE__INPUT__TEST_CV_FILE_HPP
#define TESTS__INCLUDE__INPUT__TEST_CV_FILE_HPP

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

#include "cvs/bias/biasSpec.hpp"
#include "cvs/cvInfo/cvSpecManager.hpp"
#include "input/cvFileReader/cvFileReader.hpp"

/**
 * @class TestCVFile
 *
 * @brief fixture that writes a CV file, reads it and removes it afterwards
 */
class TestCVFile : public ::testing::Test
{
   protected:
    std::string           _fileName = "cvFileTest.cv";
    ::cv::CVSpecManager   _cvSpecManager;
    ::cv::BiasSpecManager _biasSpecManager;

    void TearDown() override;

    void _write(const std::string &content) const;

    /**
     * @brief writes the content to the file and reads it into the managers
     * of the fixture
     */
    void _read(const std::string &content);

    /**
     * @brief like _read, but starts with empty managers
     */
    void _readFresh(const std::string &content);
};

inline void TestCVFile::TearDown()
{
    static_cast<void>(std::filesystem::remove(_fileName));
}

inline void TestCVFile::_write(const std::string &content) const
{
    std::ofstream outputStream(_fileName.c_str());
    outputStream << content;
}

inline void TestCVFile::_read(const std::string &content)
{
    _write(content);

    input::cv::CVFileReader reader(_fileName);
    reader.read(_cvSpecManager, _biasSpecManager);
}

inline void TestCVFile::_readFresh(const std::string &content)
{
    _cvSpecManager   = ::cv::CVSpecManager{};
    _biasSpecManager = ::cv::BiasSpecManager{};

    _read(content);
}

#endif   // TESTS__INCLUDE__INPUT__TEST_CV_FILE_HPP
