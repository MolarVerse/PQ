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
        : _mol{mol}, _atoms{mol.getAtoms()}
    {
        mol.getAtoms();
    }
}   // namespace molsys
