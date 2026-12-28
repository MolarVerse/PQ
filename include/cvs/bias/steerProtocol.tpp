#ifndef CVS__BIAS__STEER_PROTOCOL_TPP
#define CVS__BIAS__STEER_PROTOCOL_TPP

#include "steerProtocol.hpp"

namespace cv
{
    /**
     * @brief Constructs a SteerProtocol with the given start and end targets
     * and number of steps.
     *
     * @param startTarget The initial target value.
     * @param endTarget The final target value.
     * @param steps The number of steps to transition from startTarget to
     * endTarget.
     */
    template <typename Q>
    SteerProtocol<Q>::SteerProtocol(
        const Q& startTarget,
        const Q& endTarget,
        size_t   steps
    )
        : _startTarget(startTarget), _endTarget(endTarget), _steps(steps)
    {
    }

    /**
     * @brief Creates a SteerProtocol that is fixed at the given target.
     *
     * @param target The target value to remain fixed at.
     * @return A SteerProtocol instance with zero steps.
     */
    template <typename Q>
    [[nodiscard]]
    SteerProtocol<Q> SteerProtocol<Q>::fixed(const Q& target)
    {
        return SteerProtocol<Q>(target, target, 0);
    }

    /**
     * @brief Checks if the SteerProtocol is currently moving.
     *
     * @return True if the number of steps is greater than zero, false
     * otherwise.
     */
    template <typename Q>
    [[nodiscard]]
    bool SteerProtocol<Q>::isMoving() const
    {
        return _steps > 0;
    }

    /**
     * @brief Computes the target value at the specified step.
     *
     * @param step The step index for which to compute the target value.
     * @return The target value at the given step.
     */
    template <typename Q>
    [[nodiscard]]
    Q SteerProtocol<Q>::atStep(size_t step) const
    {
        if (_steps == 0)
            return _startTarget;

        if (step >= _steps)
            return _endTarget;

        const auto done =
            static_cast<double>(step) / static_cast<double>(_steps);

        return _startTarget + (done * (_endTarget - _startTarget));
    }
}   // namespace cv

#endif   // CVS__BIAS__STEER_PROTOCOL_TPP
