#include "molView.hpp"

namespace molsys
{
    /**
     * @brief Construct a new BasicMolView object
     *
     * @tparam Const
     * @param mol
     */
    template <bool Const>
    BasicMolView<Const>::BasicMolView(MolT& mol)
        : _molInfo{&mol}, _atoms{mol.get_atoms()}
    {
    }

    template <bool Const>
    void BasicMolView<Const>::calculateCenterOfMass(const Box& box)
    {
    }

    template class BasicMolView<true>;
    template class BasicMolView<false>;
}   // namespace molsys
