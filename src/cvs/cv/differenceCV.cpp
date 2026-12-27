#include "cvs/cv/differenceCV.hpp"

namespace cv
{
    /**
     * Compute the cached value of the difference between the two underlying
     * collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     *
     * @return The computed difference between the two underlying collective
     * variables.
     */
    template <typename Q>
    Q DifferenceCV<Q>::_computeCache(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        // Compute the difference between the two underlying collective
        // variables. This is a placeholder implementation and should be
        // replaced with the actual computation.
        Q valueA = this->_get_cvs()[0]->calculate(simulationBox);
        Q valueB = this->_get_cvs()[1]->calculate(simulationBox);
        return difference(valueA, valueB);
    }

    /**
     * Compute the value of the difference between the two underlying
     * collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     *
     * @return The computed difference between the two underlying collective
     * variables.
     */
    template <typename Q>
    Q DifferenceCV<Q>::calculate(
        const molsys::SimulationBox &simulationBox
    ) const
    {
        return this->_getCache(simulationBox);
    }

    /**
     * Apply the bias force to the underlying collective variables.
     *
     * @param simulationBox The simulation box containing the system
     * configuration.
     * @param dEdCV The derivative of the energy with respect to the collective
     * variable.
     */
    template <typename Q>
    VirialPerMol DifferenceCV<Q>::applyBiasForce(
        const molsys::SimulationBox &simulationBox,
        const ForceFor<Q>           &dEdCV
    ) const
    {
        VirialPerMol virial0 =
            this->_get_cvs()[0]->applyBiasForce(simulationBox, dEdCV);
        VirialPerMol virial1 =
            this->_get_cvs()[1]->applyBiasForce(simulationBox, -dEdCV);
        return virial0 + virial1;
    }

    /**
     * Compute the difference between two values of the underlying collective
     * variables.
     *
     * @param valueA The value of the first collective variable.
     * @param valueB The value of the second collective variable.
     *
     * @return The computed difference between the two values.
     */
    template <typename Q>
    Q DifferenceCV<Q>::difference(const Q &valueA, const Q &valueB) const
    {
        return valueA - valueB;
    }

    /**
     * Describe the difference collective variable.
     *
     * @return A string describing the difference collective variable.
     */
    template <typename Q>
    std::string DifferenceCV<Q>::describe() const
    {
        return std::format(
            "DifferenceCV {} of cvs: {}, {}",
            this->get_label().toString(),
            this->_get_cvs()[0]->get_label().toString(),
            this->_get_cvs()[1]->get_label().toString()
        );
    }

    template class DifferenceCV<Pos>;
    template class DifferenceCV<Angle>;

}   // namespace cv
