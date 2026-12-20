#include "cvs/cv/cachedCollectiveVariable.hpp"

#include "cvs/cv/cvCacheTypes.hpp"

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

    template class CachedCollectiveVariable<Pos, GyrationRadiusResult>;
}   // namespace cv
