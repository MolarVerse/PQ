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

#ifndef EXCEPTIONS__EXCEPTIONS_HPP
#define EXCEPTIONS__EXCEPTIONS_HPP

#include "baseException.hpp"
#include "color.hpp"

namespace exc
{
    template <ExceptionType Exception>
    using CriticalException = BaseException<Color::Code::FG_RED, Exception>;

    using InputFileException = CriticalException<ExceptionType::InputFileError>;

    using RstFileException = CriticalException<ExceptionType::RstFileError>;

    using UserInputException = CriticalException<ExceptionType::UserInputError>;

    using MolDescriptorException =
        CriticalException<ExceptionType::MoldescriptorError>;

    using UserInputExceptionWarning =
        BaseException<Color::Code::FG_ORANGE, ExceptionType::UserInputWarning>;

    using GuffDatException = CriticalException<ExceptionType::GuffDatError>;

    using TopologyException = CriticalException<ExceptionType::TopologyError>;

    using ParameterFileException =
        CriticalException<ExceptionType::ParameterFileError>;

    using CVFileException = CriticalException<ExceptionType::CVFileError>;

    using ManostatException = CriticalException<ExceptionType::ManostatError>;

    using IntraNonBondedException =
        CriticalException<ExceptionType::IntraNonBondedError>;

    using ShakeException = CriticalException<ExceptionType::ShakeError>;

    using CellListException = CriticalException<ExceptionType::CellListError>;

    using RingPolymerRestartFileException = BaseException<
        Color::Code::FG_RED,
        ExceptionType::RingPolymerRestartFileError>;

    using QMRunnerException = CriticalException<ExceptionType::QmRunnerError>;

    using MPIException = CriticalException<ExceptionType::MpiError>;

    using QMRunTimeExceeded =
        CriticalException<ExceptionType::QmRuntimeExceeded>;

    using MShakeFileException =
        CriticalException<ExceptionType::MShakeFileError>;

    using MShakeException = CriticalException<ExceptionType::MShakeError>;

    using LinearAlgebraException =
        CriticalException<ExceptionType::LinearAlgebraError>;

    using OptException = CriticalException<ExceptionType::OptimizationError>;

    using OptWarning = BaseException<
        Color::Code::FG_ORANGE,
        ExceptionType::OptimizationWarning>;

    using CompileTimeException =
        CriticalException<ExceptionType::CompileTimeError>;

    using HybridConfiguratorException = BaseException<
        Color::Code::FG_RED,
        ExceptionType::HybridConfiguratorError>;

    using HybridMDEngineException =
        CriticalException<ExceptionType::HybridMDEngineError>;

    using TimerException = CriticalException<ExceptionType::TimerError>;

    using SettingsException = CriticalException<ExceptionType::SettingsError>;

    using WaterModelException =
        CriticalException<ExceptionType::WaterModelError>;

    using CVException = CriticalException<ExceptionType::CVError>;

    /**
     * @class InternalException
     *
     * @brief Exception for internal errors that should never happen
     *
     * Indicates a bug in PQ rather than a user mistake. A hint to report the
     * problem to the developers is appended to every message.
     */
    class InternalException : public BaseException<
                                  Color::Code::FG_RED,
                                  ExceptionType::InternalError>
    {
       private:
        static constexpr std::string_view _reportHint =
            "\nOoooops! Something went wrong internally. Please check your "
            "input files and report this issue to the developers via "
            "https://github.com/MolarVerse/PQ/issues";

       public:
        explicit InternalException(std::string_view message);

        explicit InternalException(
            std::string_view      message,
            std::optional<size_t> lineNumber
        );
    };

}   // namespace exc

#endif   // EXCEPTIONS__EXCEPTIONS_HPP
