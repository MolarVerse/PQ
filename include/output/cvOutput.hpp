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

#ifndef OUTPUT__CV_OUTPUT_HPP
#define OUTPUT__CV_OUTPUT_HPP

#include <cstddef>

#include "unitAwareOutput.hpp"
#include "units/unit_types.hpp"

namespace cv
{
    class BiasManager;
}   // namespace cv

namespace out
{
    /**
     * @class CvOutput
     *
     * @brief writes the values of the collective variables and the energies
     * of the biases applied to them
     */
    class CvOutput : public UnitAwareOutput
    {
       private:
        bool _headerWritten = false;

       public:
        using UnitAwareOutput::UnitAwareOutput;

        void write(
            size_t                 step,
            const Time&            simulationTime,
            const cv::BiasManager& biasManager
        );

       private:
        void _writeHeader(const cv::BiasManager& biasManager);
    };
}   // namespace out

#endif   // OUTPUT__CV_OUTPUT_HPP
