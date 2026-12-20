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

#endif   // CVS__CV__CACHED_COLLECTIVE_VARIABLE_HPP
