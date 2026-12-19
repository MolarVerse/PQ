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

#ifndef FILE__FILE_INFO_HPP
#define FILE__FILE_INFO_HPP

#include <variant>

#include "enums/file.hpp"

struct RestartFileInfo
{
    bool rpmd;

    auto operator<=>(const RestartFileInfo&) const = default;
};

static constexpr auto RestartFile = RestartFileInfo{
    .rpmd = false,
};

static constexpr auto RpmdRestartFile = RestartFileInfo{
    .rpmd = true,
};

/**
 * @brief Information about an energy-like file, including its specific type
 * (energy, instantaneous energy, or info).
 */
struct EnergyLikeFileInfo
{
    EnergyLikeFile fileType;
    bool           rpmd;

    auto operator<=>(const EnergyLikeFileInfo&) const = default;
};

static constexpr auto EnergyFile = EnergyLikeFileInfo{
    .fileType = EnergyLikeFile::ENERGY,
    .rpmd     = false,
};

static constexpr auto InstEnFile = EnergyLikeFileInfo{
    .fileType = EnergyLikeFile::INSTANTANEOUS_ENERGY,
    .rpmd     = false,
};

static constexpr auto InfoFile = EnergyLikeFileInfo{
    .fileType = EnergyLikeFile::INFO,
    .rpmd     = false,
};

static constexpr auto RpmdEnergyFile = EnergyLikeFileInfo{
    .fileType = EnergyLikeFile::ENERGY,
    .rpmd     = true,
};

struct LogFileInfo
{
    auto operator<=>(const LogFileInfo&) const = default;
};

static constexpr auto LogFile = LogFileInfo{};

struct MomentumFileInfo
{
    auto operator<=>(const MomentumFileInfo&) const = default;
};

static constexpr auto MomentumFile = MomentumFileInfo{};

struct HybridCenterFileInfo
{
    auto operator<=>(const HybridCenterFileInfo&) const = default;
};

static constexpr auto HybridCenterFile = HybridCenterFileInfo{};

struct ReferenceFileInfo
{
    auto operator<=>(const ReferenceFileInfo&) const = default;
};

static constexpr auto ReferenceFile = ReferenceFileInfo{};

/**
 * @brief Information about a trajectory file, including its trajectory format,
 * content and extension.
 */
struct TrajFileInfo
{
    TrajectoryFormat trajFormat;
    Content          content;
    bool             rpmd;

    auto operator<=>(const TrajFileInfo&) const = default;
};

static constexpr auto PositionFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::POSITIONS,
    .rpmd       = false,
};

static constexpr auto RpmdPositionFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::POSITIONS,
    .rpmd       = true,
};

static constexpr auto VelocityFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::VELOCITIES,
    .rpmd       = false,
};

static constexpr auto RpmdVelocityFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::VELOCITIES,
    .rpmd       = true,
};

static constexpr auto ForceFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::FORCES,
    .rpmd       = false,
};

static constexpr auto RpmdForceFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::FORCES,
    .rpmd       = true,
};

static constexpr auto ChargeFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::CHARGES,
    .rpmd       = false,
};

static constexpr auto RpmdChargeFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::XYZ,
    .content    = Content::CHARGES,
    .rpmd       = true,
};

static constexpr auto ASEFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::ASE,
    .content    = Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
               Content::CHARGES,
    .rpmd = false,
};

static constexpr auto H5MDFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::H5MD,
    .content    = Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
               Content::CHARGES,
    .rpmd = false,
};

static constexpr auto ExtXYZFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::EXTXYZ,
    .content    = Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
               Content::CHARGES,
    .rpmd = false,
};

static constexpr auto ZarrFile = TrajFileInfo{
    .trajFormat = TrajectoryFormat::ZARR,
    .content    = Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
               Content::CHARGES,
    .rpmd = false,
};

struct VirialFileInfo
{
    auto operator<=>(const VirialFileInfo&) const = default;
};

static constexpr auto VirialFile = VirialFileInfo{};

struct StressFileInfo
{
    auto operator<=>(const StressFileInfo&) const = default;
};

static constexpr auto StressFile = StressFileInfo{};

struct BoxFileInfo
{
    auto operator<=>(const BoxFileInfo&) const = default;
};

static constexpr auto BoxFile = BoxFileInfo{};

struct OptimizationFileInfo
{
    auto operator<=>(const OptimizationFileInfo&) const = default;
};

static constexpr auto OptimizationFile = OptimizationFileInfo{};

struct TimingsFileInfo
{
    auto operator<=>(const TimingsFileInfo&) const = default;
};

static constexpr auto TimingsFile = TimingsFileInfo{};

struct CvFileInfo
{
    auto operator<=>(const CvFileInfo&) const = default;
};

static constexpr auto CvFile = CvFileInfo{};

struct HessianFileInfo
{
    auto operator<=>(const HessianFileInfo&) const = default;
};

static constexpr auto HessianFile = HessianFileInfo{};

struct HessianInfoFileInfo
{
    auto operator<=>(const HessianInfoFileInfo&) const = default;
};

static constexpr auto HessianInfoFile = HessianInfoFileInfo{};

using FileInfo = std::variant<
    RestartFileInfo,
    EnergyLikeFileInfo,
    LogFileInfo,
    TrajFileInfo,
    MomentumFileInfo,
    HybridCenterFileInfo,
    ReferenceFileInfo,
    VirialFileInfo,
    StressFileInfo,
    BoxFileInfo,
    OptimizationFileInfo,
    TimingsFileInfo,
    HessianFileInfo,
    HessianInfoFileInfo,
    CvFileInfo>;

#endif   // FILE__FILE_INFO_HPP
