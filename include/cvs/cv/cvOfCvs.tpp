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

#ifndef CVS__CV__CV_OF_CVS_TPP
#define CVS__CV__CV_OF_CVS_TPP

#include "cvs/cv/cvOfCvs.hpp"

namespace cv
{
    /**
     * Constructor for CVofCV.
     *
     * @param cvs The underlying collective variables.
     * @param cvLabel The label for this CVofCV.
     * @param settings The settings for this CVofCV.
     */
    template <typename Q, typename CV>
    CVofCV<Q, CV>::CVofCV(
        const typename CVofCV<Q, CV>::CVs &cvs,
        const CVLabel                     &cvLabel,
        const CVSettings                  &settings
    )
        : CachedCollectiveVariable<Q>(cvLabel, settings), _cvs(cvs)
    {
    }

}   // namespace cv

#endif   // CVS__CV__CV_OF_CVS_TPP
