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

#ifndef CVS__CV__CACHED_COLLECTIVE_VARIABLE_TPP
#define CVS__CV__CACHED_COLLECTIVE_VARIABLE_TPP

#include "cvs/cv/cachedCollectiveVariable.hpp"

namespace cv
{
    /**
     * @brief Clear the cached value for this collective variable
     *
     * @tparam Q
     * @tparam Cache
     */
    template <typename Q, typename Cache>
    void CachedCollectiveVariable<Q, Cache>::clearCache()
    {
        _cache.reset();
    }

    /**
     * @brief Get the cached value for this collective variable, computing it if
     * necessary
     *
     * @tparam Q
     * @tparam Cache
     * @return const Cache&
     */
    template <typename Q, typename Cache>
    const Cache& CachedCollectiveVariable<Q, Cache>::_getCache(
        const molsys::SimulationBox& simulationBox
    ) const
    {
        if (!_cache.has_value())
            _cache = _computeCache(simulationBox);

        return *_cache;
    }

}   // namespace cv

#endif   // CVS__CV__CACHED_COLLECTIVE_VARIABLE_TPP
