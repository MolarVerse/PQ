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

#ifndef CVS__CV__CACHED_COLLECTIVE_VARIABLE_HPP
#define CVS__CV__CACHED_COLLECTIVE_VARIABLE_HPP

#include "collectiveVariable.hpp"

namespace cv
{
    /**
     * @brief A collective variable that caches its computed value
     *
     * @tparam Q The type of the quantity represented by this collective
     * variable
     * @tparam Cache The type of the cached value (defaults to Q)
     */
    template <typename Q, typename Cache = Q>
    class CachedCollectiveVariable : public CollectiveVariable<Q>
    {
       private:
        mutable std::optional<Cache> _cache;

       public:
        using CollectiveVariable<Q>::CollectiveVariable;

        void clearCache() override;

       protected:
        /**
         * @brief Compute and return the cached value for this collective
         * variable
         *
         * @return Cache
         */
        [[nodiscard]]
        virtual Cache _computeCache(
            const molsys::SimulationBox& simulationBox
        ) const = 0;

        [[nodiscard]] const Cache& _getCache(
            const molsys::SimulationBox& simulationBox
        ) const;
    };
}   // namespace cv

#ifndef CVS__CV__CACHED_COLLECTIVE_VARIABLE_TPP
#include "cvs/cv/cachedCollectiveVariable.tpp"
#endif

#endif   // CVS__CV__CACHED_COLLECTIVE_VARIABLE_HPP
