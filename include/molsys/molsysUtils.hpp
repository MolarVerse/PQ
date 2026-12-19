#ifndef MOLSYS__MOLSYS_UTILS_HPP
#define MOLSYS__MOLSYS_UTILS_HPP

#include "units/quantity.hpp"
#include "units/unit_types.hpp"

namespace molsys
{
    class Atom;   // forward declaration
    class Box;    // forward declaration

    template <typename Ptr>
    concept AtomPointer = requires(const Ptr &ptr) {
        { std::to_address(ptr) } -> std::convertible_to<const Atom *>;
    };

    enum class CenterType : std::uint8_t
    {
        GeometricalCenter,
        CenterOfMass
    };

    /**
     * @brief Result structure for center calculation
     *
     * @details This structure holds the results of the center calculation,
     * including displacements, weights, and the calculated center position.
     */
    struct CenterResult
    {
        std::vector<Pos3D>    displacements;
        std::vector<Quantity> weights;
        Pos3D                 center;
    };

    template <CenterType centerType, AtomPointer AtomPtr>
    [[nodiscard]]
    Pos3D calcCenter(
        const std::vector<AtomPtr> &atoms,
        const Box                  &simulationBox,
        const Pos3D                &referencePoint
    );

    template <CenterType centerType, AtomPointer AtomPtr>
    [[nodiscard]]
    Pos3D calcCenter(
        const std::vector<AtomPtr> &atoms,
        const Box                  &simulationBox
    );

    template <CenterType centerType, AtomPointer AtomPtr>
    [[nodiscard]]
    CenterResult calcCenterFullBlown(
        const std::vector<AtomPtr> &atoms,
        const Box                  &simulationBox,
        const Pos3D                &referencePoint
    );

}   // namespace molsys

#endif   // MOLSYS__MOLSYS_UTILS_HPP
