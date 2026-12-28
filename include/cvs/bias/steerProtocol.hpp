#ifndef CVS__BIAS__STEER_PROTOCOL_HPP
#define CVS__BIAS__STEER_PROTOCOL_HPP

#include <cstddef>

namespace cv
{
    /**
     * SteerProtocol defines a linear interpolation protocol for a collective
     * variable.
     *
     * It specifies the start and end targets and the number of steps over which
     * the target should be changed. The protocol can be queried to determine
     * the target value at a specific step and whether the protocol involves
     * movement.
     *
     * @tparam Q The quantity type associated with the collective variable.
     */
    template <typename Q>
    class SteerProtocol
    {
       private:
        Q      _startTarget;
        Q      _endTarget;
        size_t _steps;

       public:
        SteerProtocol(const Q& startTarget, const Q& endTarget, size_t steps);

        [[nodiscard]]
        static SteerProtocol fixed(const Q& target);

        [[nodiscard]]
        bool isMoving() const;

        [[nodiscard]]
        Q atStep(size_t step) const;
    };
}   // namespace cv

#ifndef CVS__BIAS__STEER_PROTOCOL_TPP
#include "steerProtocol.tpp"
#endif   // CVS__BIAS__STEER_PROTOCOL_TPP

#endif   // CVS__BIAS__STEER_PROTOCOL_HPP
