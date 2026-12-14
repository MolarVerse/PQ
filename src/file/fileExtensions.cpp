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

#include "fileExtensions.hpp"

#include <map>
#include <string>

#include "exceptions.hpp"
#include "fileInfo.hpp"

namespace
{
    /**
     * @brief Mapping between file types and their default extensions
     *
     * Built on first use, which avoids any static initialization order issues.
     */
    const std::map<FileInfo, std::string> &extensions()
    {
        static const std::map<FileInfo, std::string> map = {
            {RestartFile, ".rst"},
            {EnergyFile, ".en"},
            {InstEnFile, ".instant_en"},
            {MomentumFile, ".mom"},
            {PositionFile, ".xyz"},
            {HybridCenterFile, ".center.xyz"},
            {VelocityFile, ".vel"},
            {ForceFile, ".force"},
            {ChargeFile, ".chrg"},
            {ExtXYZFile, ".extxyz"},
            {H5MDFile, ".h5md"},
            {ASEFile, ".ase.traj"},
            {ZarrFile, ".traj.zarr"},
            {LogFile, ".log"},
            {ReferenceFile, ".ref"},
            {InfoFile, ".info"},
            {VirialFile, ".vir"},
            {StressFile, ".stress"},
            {BoxFile, ".box"},
            {OptimizationFile, ".opt"},
            {TimingsFile, ".timings"},
            {RpmdRestartFile, ".rpmd.rst"},
            {RpmdPositionFile, ".rpmd.xyz"},
            {RpmdVelocityFile, ".rpmd.vel"},
            {RpmdForceFile, ".rpmd.force"},
            {RpmdChargeFile, ".rpmd.chrg"},
            {RpmdEnergyFile, ".rpmd.en"},
            {HessianFile, ".hessian"},
            {HessianInfoFile, ".hessian.info"},
            {CvFile, ".enhanced-sampling"}
        };

        return map;
    }
}   // namespace

/**
 * @brief Get the file extension for the given file type
 *
 * @param file The file type for which to get the extension
 * @return The corresponding file extension as a string
 */
std::string DefaultFiles::getExtension(const FileInfo &file)
{
    if (!extensions().contains(file))
        throw exc::InternalException("Unknown file type");

    return extensions().at(file);
}

/**
 * @brief Get the default file name for the given file type
 *
 * @param file The file type for which to get the default file name
 * @return The corresponding default file name as a string
 */
std::string DefaultFiles::getDefaultFileName(const FileInfo &file)
{
    if (!extensions().contains(file))
        throw exc::InternalException("Unknown file type");

    return std::string(prefix) + extensions().at(file);
}
