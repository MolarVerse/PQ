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

#include <mstd/file/file.hpp>
#include <variant>

#include "enums/file.hpp"

struct FileInfoBase
{
    mstd::FileType fileType = mstd::FileType::RegularFile;

    auto operator<=>(const FileInfoBase&) const = default;
};

struct RestartFileInfo : public FileInfoBase
{
    bool rpmd;

    explicit RestartFileInfo(bool rpmd);

    auto operator<=>(const RestartFileInfo&) const = default;
};

static const auto RestartFile = RestartFileInfo{false};

static const auto RpmdRestartFile = RestartFileInfo{true};

/**
 * @brief Information about an energy-like file, including its specific type
 * (energy, instantaneous energy, or info).
 */
struct EnergyLikeFileInfo : public FileInfoBase
{
    EnergyLikeFile fileClassification;
    bool           rpmd;

    explicit EnergyLikeFileInfo(EnergyLikeFile fileClassification, bool rpmd);

    auto operator<=>(const EnergyLikeFileInfo&) const = default;
};

static const auto EnergyFile =
    EnergyLikeFileInfo{EnergyLikeFile::ENERGY, false};

static const auto InstEnFile =
    EnergyLikeFileInfo{EnergyLikeFile::INSTANTANEOUS_ENERGY, false};

static const auto InfoFile = EnergyLikeFileInfo{EnergyLikeFile::INFO, false};

static const auto RpmdEnergyFile =
    EnergyLikeFileInfo{EnergyLikeFile::ENERGY, true};

struct LogFileInfo : public FileInfoBase
{
    auto operator<=>(const LogFileInfo&) const = default;
};

static const auto LogFile = LogFileInfo{};

struct MomentumFileInfo : public FileInfoBase
{
    auto operator<=>(const MomentumFileInfo&) const = default;
};

static const auto MomentumFile = MomentumFileInfo{};

struct HybridCenterFileInfo : public FileInfoBase
{
    auto operator<=>(const HybridCenterFileInfo&) const = default;
};

static const auto HybridCenterFile = HybridCenterFileInfo{};

struct ReferenceFileInfo : public FileInfoBase
{
    auto operator<=>(const ReferenceFileInfo&) const = default;
};

static const auto ReferenceFile = ReferenceFileInfo{};

/**
 * @brief Information about a trajectory file, including its trajectory format,
 * content and extension.
 */
struct TrajFileInfo : public FileInfoBase
{
    TrajectoryFormat trajFormat;
    Content          content;
    bool             rpmd;

    explicit TrajFileInfo(
        TrajectoryFormat trajFormat,
        Content          content,
        bool             rpmd
    );

    auto operator<=>(const TrajFileInfo&) const = default;
};

static const auto PositionFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::POSITIONS,
    false,
};

static const auto RpmdPositionFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::POSITIONS,
    true,
};

static const auto VelocityFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::VELOCITIES,
    false,
};

static const auto RpmdVelocityFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::VELOCITIES,
    true,
};

static const auto ForceFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::FORCES,
    false,
};

static const auto RpmdForceFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::FORCES,
    true,
};

static const auto ChargeFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::CHARGES,
    false,
};

static const auto RpmdChargeFile = TrajFileInfo{
    TrajectoryFormat::XYZ,
    Content::CHARGES,
    true,
};

static const auto ASEFile = TrajFileInfo{
    TrajectoryFormat::ASE,
    Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
        Content::CHARGES,
    false,
};

static const auto H5MDFile = TrajFileInfo{
    TrajectoryFormat::H5MD,
    Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
        Content::CHARGES,
    false,
};

static const auto ExtXYZFile = TrajFileInfo{
    TrajectoryFormat::EXTXYZ,
    Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
        Content::CHARGES,
    false,
};

static const auto ZarrFile = TrajFileInfo{
    TrajectoryFormat::ZARR,
    Content::POSITIONS | Content::VELOCITIES | Content::FORCES |
        Content::CHARGES,
    false,
};

struct VirialFileInfo : public FileInfoBase
{
    auto operator<=>(const VirialFileInfo&) const = default;
};

static const auto VirialFile = VirialFileInfo{};

struct StressFileInfo : public FileInfoBase
{
    auto operator<=>(const StressFileInfo&) const = default;
};

static const auto StressFile = StressFileInfo{};

struct BoxFileInfo : public FileInfoBase
{
    auto operator<=>(const BoxFileInfo&) const = default;
};

static const auto BoxFile = BoxFileInfo{};

struct OptimizationFileInfo : public FileInfoBase
{
    auto operator<=>(const OptimizationFileInfo&) const = default;
};

static const auto OptimizationFile = OptimizationFileInfo{};

struct TimingsFileInfo : public FileInfoBase
{
    auto operator<=>(const TimingsFileInfo&) const = default;
};

static const auto TimingsFile = TimingsFileInfo{};

struct CvFileInfo : public FileInfoBase
{
    auto operator<=>(const CvFileInfo&) const = default;
};

static const auto CvFile = CvFileInfo{};

struct HessianFileInfo : public FileInfoBase
{
    auto operator<=>(const HessianFileInfo&) const = default;
};

static const auto HessianFile = HessianFileInfo{};

struct HessianInfoFileInfo : public FileInfoBase
{
    auto operator<=>(const HessianInfoFileInfo&) const = default;
};

static const auto HessianInfoFile = HessianInfoFileInfo{};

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

[[nodiscard]]
const mstd::FileType& getFileType(const FileInfo& fileInfo);

#endif   // FILE__FILE_INFO_HPP
