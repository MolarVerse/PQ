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
#include <system_error>

#include "logOutput.hpp"

#ifdef WITH_MPI
#include "mpi.hpp"
#endif

namespace
{
    /**
     * @brief gives every test a fresh, log file named default.log
     *
     * @details The log output is a process-wide singleton and the driver, which
     * normally opens it, does not run in unit tests. Without a file name,
     * everything that logs would throw, and without a reset one test would see
     * the file and queued warnings of the previous one.
     */
    class LogFileListener : public ::testing::EmptyTestEventListener
    {
       private:
        std::filesystem::path _logFile;

       public:
        LogFileListener();

        void OnTestStart(const ::testing::TestInfo & /*unused*/) override;

        void OnTestEnd(const ::testing::TestInfo & /*unused*/) override;
    };

    LogFileListener::LogFileListener() : _logFile("default.log") {}

    void LogFileListener::OnTestStart(const ::testing::TestInfo & /*unused*/)
    {
        out::LogOutput::get().set_fileName(_logFile.string());
    }

    void LogFileListener::OnTestEnd(const ::testing::TestInfo & /*unused*/)
    {
        out::LogOutput::get().close();

        std::error_code errorCode;
        std::filesystem::remove(_logFile, errorCode);
    }
}   // namespace

int main(int argc, char **argv)
{
#ifdef WITH_MPI
    // code under test may call MPI collectives (e.g. MPI_Bcast), which
    // require MPI to be initialized (single rank when run via ctest)
    mpi::MPI::init(&argc, &argv);
#endif

    ::testing::InitGoogleTest(&argc, argv);
    ::testing::UnitTest::GetInstance()->listeners().Append(new LogFileListener);
    const auto result = RUN_ALL_TESTS();

#ifdef WITH_MPI
    mpi::MPI::finalize();
#endif

    return result;
}
