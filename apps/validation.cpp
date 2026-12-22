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

#include "validation.hpp"

#include <algorithm>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <ostream>
#include <sstream>
#include <streambuf>
#include <string>
#include <string_view>

#include "constraintSettings.hpp"
#include "engine.hpp"
#include "enums/qm.hpp"
#include "enums/thermostat.hpp"
#include "exceptions.hpp"
#include "executablePath.hpp"
#include "externalQMScripts.hpp"
#include "fileSettings.hpp"
#include "forceFieldSettings.hpp"
#include "generalSettings.hpp"
#include "inputFileReader.hpp"
#include "jsonOutput.hpp"
#include "manostatSettings.hpp"
#include "mathUtilities.hpp"
#include "qmSettings.hpp"
#include "thermostatSettings.hpp"
#include "validationDetail.hpp"
#include "waterModelSettings.hpp"

namespace cli::detail
{
    ScopedStreamRedirect::ScopedStreamRedirect(
        std::ostream   &stream,
        std::streambuf *replacement
    )
        : _stream(stream), _original(stream.rdbuf(replacement))
    {
    }

    ScopedStreamRedirect::~ScopedStreamRedirect() { _stream.rdbuf(_original); }

    cli::ValidationResult invalidResult(
        std::string_view      inputFile,
        std::string_view      message,
        std::optional<size_t> lineNumber,
        ValidationScope       scope
    )
    {
        return {
            .valid       = false,
            .inputFile   = std::string(inputFile),
            .scope       = scope,
            .diagnostics = {
                {.severity   = cli::ValidationSeverity::ERROR,
                 .message    = std::string(message),
                 .lineNumber = lineNumber}
            }
        };
    }

    void requireFile(
        const std::filesystem::path &fileName,
        std::string_view             description
    )
    {
        if (!std::filesystem::is_regular_file(fileName))
        {
            throw exc::InputFileException(
                std::format(
                    "{} \"{}\" does not exist or is not a regular file",
                    description,
                    fileName.string()
                )
            );
        }
    }

    void requireDirectory(
        const std::filesystem::path &directoryName,
        std::string_view             description
    )
    {
        if (!std::filesystem::is_directory(directoryName))
        {
            throw exc::InputFileException(
                std::format(
                    "{} \"{}\" does not exist or is not a directory",
                    description,
                    directoryName.string()
                )
            );
        }
    }

    bool isRemoteResource(std::string_view value)
    {
        return value.starts_with("https://") || value.starts_with("http://");
    }

    std::filesystem::path runtimeAssetPath(const Files &files)
    {
        const auto executable = utilities::executablePath();
        if (executable.empty())
            return files.buildPath;

        std::error_code error;
        const auto      buildExecutableDirectory =
            std::filesystem::weakly_canonical(PQ_BUILD_EXECUTABLE_DIR, error);

        if (!error && executable.parent_path() == buildExecutableDirectory)
            return files.buildPath;

        return utilities::installedDataPath(files.installedRelativePath);
    }

    std::filesystem::path bundledQMScriptPath(std::string_view script)
    {
        return runtimeAssetPath(
            Files{
                .installedRelativePath =
                    std::filesystem::path("scripts") / script,
                .buildPath =
                    std::filesystem::path(PQ_BUILD_QM_SCRIPT_DIR) / script
            }
        );
    }

    std::filesystem::path bundledSlakosPath(SlakosType type)
    {
        const auto name = SlakosTypeMeta::toString(type);

        return runtimeAssetPath(
            Files{
                .installedRelativePath =
                    std::filesystem::path("slakos") / name / "skfiles",
                .buildPath = std::filesystem::path(PQ_BUILD_SLAKOS_DIR) / name /
                             "skfiles"
            }
        );
    }

    void validateExternalQMScriptSelection(
        const QMSettings         &qmSettings,
        const ExternalQMSettings &externalQMSettings,
        JobType                   jobType
    )
    {
        if (!isQMActivated(jobType) || !qmSettings.isExternalQMRunner())
            return;

        const auto &script         = externalQMSettings.get_qmScript();
        const auto &fullPathScript = externalQMSettings.get_qmScriptFullPath();

        if (script.empty() && fullPathScript.empty())
        {
            throw exc::InputFileException(
                "No qm_script provided. Please provide a qm_script in the "
                "input file."
            );
        }

        if (!script.empty() && !fullPathScript.empty())
        {
            throw exc::InputFileException(
                "\"qm_script\" and \"qm_script_full_path\" are mutually "
                "exclusive"
            );
        }

        if (!script.empty() &&
            !cli::isExternalQMScript(qmSettings.get_qmMethod(), script))
        {
            throw exc::InputFileException(
                std::format(
                    "Bundled QM script \"{}\" is not available for {}",
                    script,
                    cli::externalQMProgramName(qmSettings.get_qmMethod())
                )
            );
        }
    }

    void validateInstalledExternalQMScript(
        const QMSettings         &qmSettings,
        const ExternalQMSettings &externalQMSettings,
        JobType                   jobType
    )
    {
        if (!isQMActivated(jobType) || !qmSettings.isExternalQMRunner())
            return;

        const auto &script         = externalQMSettings.get_qmScript();
        const auto &fullPathScript = externalQMSettings.get_qmScriptFullPath();

        // NOTE: these compile flags seem redundant with certain cmake
        // configurations, but are necessary for some build configurations (e.g.
        // Singularity)
        // NOLINTBEGIN(misc-redundant-expression)
        constexpr bool isStaticBuild =
            PQ_BUILD_STATIC || PQ_BUILD_WITH_SINGULARITY;
        // NOLINTEND(misc-redundant-expression)

        if (isStaticBuild && fullPathScript.empty())
        {
            throw exc::InputFileException(
                "This PQ build requires \"qm_script_full_path\" for "
                "external QM programs"
            );
        }

        if (!fullPathScript.empty())
        {
            requireFile(fullPathScript, "QM script");
            return;
        }

        requireFile(bundledQMScriptPath(script), "Bundled QM script");

        const auto scripts  = cli::externalQMScripts(qmSettings.get_qmMethod());
        const auto selected = std::ranges::find_if(
            scripts,
            [&script](const auto &candidate)
            { return candidate.name == script; }
        );

        if (selected != scripts.end() && !selected->requiredWorkingFile.empty())
        {
            requireFile(
                selected->requiredWorkingFile,
                "Required QM working file"
            );
        }
    }

    /**
     * @brief Validates the input dependencies for the given settings.
     *
     * This function checks if the necessary input files are provided based on
     * the active simulation settings, such as constraints, force fields, and
     * QM settings.
     *
     * @param settings The simulation settings to validate.
     */
    void validateInputDependencies(const Settings &settings)
    {
        if (settings.constraintSettings.isActive() ||
            settings.forceFieldSettings.isActive())
        {
            if (!settings.fileSettings.is_topologyFileSetByUser())
                throw exc::InputFileException(
                    "Topology file needed for requested simulation setup"
                );
        }

        if (settings.forceFieldSettings.isActive() &&
            !settings.fileSettings.is_parameterFileSetByUser())
            throw exc::InputFileException(
                "Parameter file needed for requested simulation setup"
            );

        if (settings.constraintSettings.isMShakeActivated() &&
            !settings.fileSettings.is_mShakeFileSetByUser())
            throw exc::InputFileException(
                "M-SHAKE file needed for requested simulation setup"
            );

        if (settings.generalSettings.get_cvsActivated())
        {
            if (!settings.fileSettings.is_cvFileSetByUser())
                throw exc::InputFileException(
                    "CV file needed for requested simulation setup"
                );
        }

        validateExternalQMScriptSelection(
            settings.qmSettings,
            settings.externalQMSettings,
            settings.generalSettings.get_jobType()
        );
    }

    void validateEffectiveFiles(const Settings &settings)
    {
        requireFile(settings.fileSettings.get_startFile(), "Start file");

        if (settings.fileSettings.is_rpmdStartFileSetByUser())
        {
            requireFile(
                settings.fileSettings.get_rpmdStartFile(),
                "Ring-polymer start file"
            );
        }

        if (settings.fileSettings.is_intraNonBondedFileSetByUser())
        {
            requireFile(
                settings.fileSettings.get_intraNonBondedFile(),
                "Intra non-bonded file"
            );
        }

        if (isMMActivated(settings.generalSettings.get_jobType()) ||
            settings.manostatSettings.get_manostatType() != ManostatType::NONE)
        {
            requireFile(
                settings.fileSettings.get_molDescriptorFile(),
                "Moldescriptor file"
            );
        }

        // a water model has all interactions between the waters, so the run
        // does not need a guff file. If other molecules need entries, the run
        // stops with an error that names the missing ones. The parser checks
        // that a file named with guff_file exists.
        if (isMMActivated(settings.generalSettings.get_jobType()) &&
            !settings.forceFieldSettings.isNonCoulombicActive() &&
            !settings.waterModelSettings.isInterWaterModelSetAndNotNone())
        {
            requireFile(settings.fileSettings.get_guffDatFile(), "Guff file");
        }

        if (settings.constraintSettings.isActive() ||
            settings.forceFieldSettings.isActive())
        {
            requireFile(
                settings.fileSettings.get_topologyFile(),
                "Topology file"
            );
        }

        if (settings.forceFieldSettings.isActive())
        {
            requireFile(
                settings.fileSettings.get_parameterFile(),
                "Parameter file"
            );
        }

        if (settings.fileSettings.is_mShakeFileSetByUser())
        {
            requireFile(settings.fileSettings.get_mShakeFile(), "M-SHAKE file");
        }

        if (!isQMActivated(settings.generalSettings.get_jobType()))
            return;

        const auto method = settings.qmSettings.get_qmMethod();

        if (method == QMMethod::DFTBPLUS)
        {
            requireFile(
                settings.fileSettings.get_dftbFile(),
                "DFTB setup file"
            );
        }

        if (method == QMMethod::ASE_DFTBPLUS &&
            settings.dftbSettings.get_slakosType() != SlakosType::NONE)
        {
            const auto slakosType = settings.dftbSettings.get_slakosType();
            if (slakosType == SlakosType::CUSTOM)
            {
                requireDirectory(
                    settings.dftbSettings.get_slakosPath(),
                    "Slater-Koster directory"
                );
            }
            else
            {
                requireDirectory(
                    bundledSlakosPath(slakosType),
                    "Built-in Slater-Koster directory"
                );
            }
        }

        if (method == QMMethod::FENNOL)
        {
            requireFile(
                settings.fennolSettings.get_fennolModelPath(),
                "FeNNol model file"
            );
        }

        if (method == QMMethod::MACE &&
            settings.maceSettings.get_maceModel() == MaceModel::CUSTOM)
        {
            const auto modelPath = settings.maceSettings.get_maceModelPath();
            if (!isRemoteResource(modelPath))
                requireFile(modelPath, "MACE model file");
        }

        if (isQMActivated(settings.generalSettings.get_jobType()) &&
            settings.qmSettings.get_qmMethod() == QMMethod::ORCA)
        {
            requireFile(settings.fileSettings.get_orcaFile(), "ORCA template");
        }

        if (isQMActivated(settings.generalSettings.get_jobType()) &&
            settings.qmSettings.get_qmMethod() == QMMethod::CP2K)
        {
            requireFile(settings.fileSettings.get_cp2kFile(), "CP2K template");
        }

        validateInstalledExternalQMScript(
            settings.qmSettings,
            settings.externalQMSettings,
            settings.generalSettings.get_jobType()
        );
    }

    void validateCompiledCapabilities(
        const QMSettings &qmSettings,
        JobType           jobType
    )
    {
        if (PQ_BUILD_WITH_ASE || !isQMActivated(jobType) ||
            jobType == JobType::MM_OPT)
            return;

        const auto method = qmSettings.get_qmMethod();
        if (method == QMMethod::ASE_DFTBPLUS || method == QMMethod::ASE_XTB ||
            method == QMMethod::FENNOL || method == QMMethod::MACE)
        {
            throw exc::InputFileException(
                std::format(
                    "QM method {} requires ASE support, but this PQ build "
                    "does not include it",
                    QMMethodMeta::toString(method)
                )
            );
        }
    }

    void appendWarnings(
        const input::InputFileReader &reader,
        cli::ValidationResult        &result,
        const Settings               &settings
    )
    {
        using enum ThermostatType;

        if (reader.getKeywordSet("mace_model_size"))
        {
            result.diagnostics.push_back(
                {cli::ValidationSeverity::WARNING,
                 R"("mace_model_size" is deprecated; use "mace_model")",
                 std::nullopt}
            );
        }
        if (isNoseHooverType(settings.thermostatSettings.get_thermostatType()
            ) &&
            utilities::isZero(settings.noseHooverSettings.get_nhCouplingFreq()))
        {
            result.diagnostics.push_back(
                {cli::ValidationSeverity::WARNING,
                 "A zero Nose-Hoover coupling frequency disables thermostat "
                 "coupling",
                 std::nullopt}
            );
        }

        if (settings.thermostatSettings.get_thermostatType() ==
                ThermostatType::LANGEVIN &&
            utilities::isZero(settings.thermostatSettings.get_friction()))
        {
            result.diagnostics.push_back(
                {cli::ValidationSeverity::WARNING,
                 "A zero Langevin friction disables thermostat coupling",
                 std::nullopt}
            );
        }
    }

    std::string_view string(cli::ValidationSeverity severity)
    {
        return severity == cli::ValidationSeverity::WARNING ? "warning"
                                                            : "error";
    }

    std::string_view string(ValidationScope scope)
    {
        return scope == ValidationScope::PORTABLE ? "portable" : "installed";
    }
}   // namespace cli::detail

cli::ValidationResult cli::validateInputFile(std::string_view inputFile)
{
    return validateInputFile(inputFile, ValidationScope::INSTALLED);
}

cli::ValidationResult cli::validateInputFile(
    std::string_view inputFile,
    ValidationScope  scope
)
{
    auto engine = std::unique_ptr<engine::Engine>();

    std::ostringstream           parserOutput;
    detail::ScopedStreamRedirect redirect(std::cout, parserOutput.rdbuf());

    try
    {
        Settings               settings;
        input::InputFileReader reader(
            inputFile,
            settings,
            scope == ValidationScope::INSTALLED,
            false
        );
        reader.read();
        reader.validateInputConfiguration(settings);
        // only the kinetics are resolved here: a full Settings::finalize()
        // would also rewrite e.g. the qm_script into its full path
        settings.kinetics.finalize(settings.timings.get_numberOfSteps());
        settings.validate();
        detail::validateInputDependencies(settings);
        if (scope == ValidationScope::INSTALLED)
        {
            detail::validateCompiledCapabilities(
                settings.qmSettings,
                settings.generalSettings.get_jobType()
            );
            detail::validateEffectiveFiles(settings);
        }

        auto result = ValidationResult{
            .valid       = true,
            .inputFile   = std::string(inputFile),
            .scope       = scope,
            .diagnostics = {}
        };
        detail::appendWarnings(reader, result, settings);
        return result;
    }
    catch (const exc::PQException &exception)
    {
        return detail::invalidResult(
            inputFile,
            exception.getMessage(),
            exception.getLineNumber(),
            scope
        );
    }
}

void cli::writeValidationJson(
    const ValidationResult &result,
    std::ostream           &output
)
{
    auto json = JsonWriter(output);
    json.beginObject();
    json.value("schema", "pq.validation");
    json.value("schema_version", 1);
    json.value("valid", result.valid);
    json.value("input", result.inputFile);
    json.value("scope", detail::string(result.scope));
    json.beginArray("diagnostics");

    for (const auto &diagnostic : result.diagnostics)
    {
        json.beginObject();
        json.value("severity", detail::string(diagnostic.severity));
        json.value("message", diagnostic.message);
        json.value("file", result.inputFile);
        if (diagnostic.lineNumber.has_value())
            json.value("line", diagnostic.lineNumber.value());
        else
            json.value("line", nullptr);
        json.endObject();
    }

    json.endArray();
    json.endObject();
    output << '\n';
}

void cli::writeValidationText(
    const ValidationResult &result,
    std::ostream           &output,
    std::ostream           &error
)
{
    if (result.valid)
    {
        output << "Valid PQ input: " << result.inputFile << '\n';

        for (const auto &diagnostic : result.diagnostics)
            error << "Warning: " << diagnostic.message << '\n';

        return;
    }

    error << "Invalid PQ input: " << result.diagnostics.front().message;
    if (result.diagnostics.front().lineNumber.has_value())
    {
        const auto line = std::format(
            "line {}",
            result.diagnostics.front().lineNumber.value()
        );
        if (!result.diagnostics.front().message.contains(line))
            error << " (" << line << ')';
    }
    error << '\n';
}
