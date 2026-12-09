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

#ifndef QM__SYMMETRIX__SYMMETRIX_MACE_RUNNER_HPP
#define QM__SYMMETRIX__SYMMETRIX_MACE_RUNNER_HPP

#include <memory>
#include <mstd/types.hpp>
#include <mstd/utils.hpp>
#include <string>
#include <vector>

#include "qmRunner.hpp"

struct Evaluator;   // forward declaration of the Symmetrix evaluator
class MaceSettings;
class GeneralSettings;
class TestSymmetrixMaceRunner;

namespace QM
{
    /**
     * @brief runs a MACE model with the native Symmetrix evaluator
     * (mace_mode = ultrafast)
     */
    class __attribute__((visibility("default"))) SymmetrixMaceRunner
        : public QMRunner
    {
       private:
        mstd::ConstRef<MaceSettings>    _maceSettings;
        mstd::ConstRef<GeneralSettings> _generalSettings;
        std::unique_ptr<Evaluator>      _evaluator;
        std::vector<Pos3D>              _unwrappedPositions;

       public:
        SymmetrixMaceRunner(
            const QMSettings      &qmSettings,
            const MaceSettings    &maceSettings,
            const GeneralSettings &generalSettings
        );

        MSTD_NO_COPY(SymmetrixMaceRunner);
        MSTD_NO_MOVE(SymmetrixMaceRunner);
        ~SymmetrixMaceRunner() override;

        void run(
            molsys::SimulationBox      &simulationBox,
            physicalData::PhysicalData &physicalData,
            molsys::Periodicity         per,
            const FileSettings & /*fileSettings*/,
            const HybridSettings & /*hybridSettings*/
        ) override;

        friend class ::TestSymmetrixMaceRunner;

       private:
        SymmetrixMaceRunner(
            const QMSettings          &qmSettings,
            const MaceSettings        &maceSettings,
            const GeneralSettings     &generalSettings,
            std::unique_ptr<Evaluator> evaluator
        );

        [[nodiscard]] std::unique_ptr<Evaluator> _load(
            const std::string &modelFile
        ) const;
        [[nodiscard]] std::string _convert(
            const std::vector<int> &atomicNumbers
        ) const;

        void _unwrapPositions(const molsys::SimulationBox &simulationBox);
    };
}   // namespace QM

#endif   // QM__SYMMETRIX__SYMMETRIX_MACE_RUNNER_HPP
