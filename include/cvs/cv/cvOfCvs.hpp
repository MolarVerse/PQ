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

#ifndef CVS__CV__CV_OF_CVS_HPP
#define CVS__CV__CV_OF_CVS_HPP

#include "cachedCollectiveVariable.hpp"
#include "cvs/cv/collectiveVariable.hpp"

namespace cv
{

    template <typename Q, typename CV>
    class CVofCV : public CachedCollectiveVariable<Q>
    {
       public:
        using underlyingCVType      = CV;
        using underlyingCVValueType = typename CV::value_type;
        using CVs =
            std::vector<mstd::Ref<CollectiveVariable<underlyingCVValueType>>>;

        static constexpr bool isCVofCV = true;

       private:
        CVs _cvs;

       public:
        explicit CVofCV(
            const std::vector<
                mstd::Ref<CollectiveVariable<underlyingCVValueType>>> &cvs,
            const CVLabel                                             &cvLabel,
            const CVofCVSettings                                      &settings
        );

       protected:
        INTERNAL_GETTER(_cvs);
    };

}   // namespace cv

#ifndef CVS__CV__CV_OF_CVS_TPP
#include "cvOfCvs.tpp"
#endif   // CVS__CV__CV_OF_CVS_TPP

#endif   // CVS__CV__CV_OF_CVS_HPP
