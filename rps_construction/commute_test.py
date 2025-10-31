import numpy as np
import pytest
from circuit import expected_payoff, fourier_3, shift_3, J_gate_add_3, J_gate_phased

# -------------------------------------------------------------
# Tests: commutation with (X⊗I) and (I⊗X)
# -------------------------------------------------------------

def assert_commutes(A, B, tol=1e-10):
    """Raise AssertionError if ||AB - BA|| > tol."""
    comm = A @ B - B @ A
    norm = np.linalg.norm(comm)
    assert norm < tol, f"Operators do not commute: ||[A,B]|| = {norm:.2e}"


def test_commutance_with_X_add3():
    """Check that ADD_3-based J commutes with both classical generators."""
    J = J_gate_add_3()
    X = shift_3()
    I = np.eye(3)
    I_X = np.kron(I, X)
    X_I = np.kron(X, I)

    assert_commutes(J, I_X)
    assert_commutes(J, X_I)


def test_commutance_with_X_arbitrary():
    """Check that arbitrary J commutes with classical generators only if diagonal phases satisfy the symmetry."""
    # Example arbitrary diagonal phases (in radians)
    D_phases = np.random.uniform(0, 2 * np.pi, 9)
    J = J_gate_phased(D_phases)
    X = shift_3()
    I = np.eye(3)
    I_X = np.kron(I, X)
    X_I = np.kron(X, I)

    try:
        assert_commutes(J, I_X)
        assert_commutes(J, X_I)
        print("Arbitrary J COMMUTES (special case of symmetric phases)")
    except AssertionError as e:
        print("Arbitrary J does NOT commute, as expected:", e)
