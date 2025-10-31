from circuit import fourier_3, add_3

import numpy as np


def J_gate():
    """Construct the J gate as (F ⊗ I) ADD_3 (F† ⊗ I)."""
    F = fourier_3()
    I = np.eye(3)
    ADD = add_3()
    U = np.kron(F, I) @ ADD @ np.kron(F.conj().T, I)
    return U

# Initial state |00> in 9-dim space
ket00 = np.zeros((9, 1), dtype=complex)
ket00[0, 0] = 1.0

# Apply J-based ADD gate
J = J_gate()
ket_out = J @ ket00

# Simulate what happens to the |00> state when J gate is applied
print(np.abs(ket_out))
print(np.angle(ket_out))
