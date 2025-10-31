import sympy as sym

# Check if the exp(i * gamma / 2 * (X \kronecker X^\dagger + X^\dagger \kronecker X))
# commutes with {X^a \kronecker X^b}, a,b = 0, 1, 2

X = sym.Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
I = sym.Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
J = sym.exp(sym.I * sym.pi/4 * (sym.kronecker_product(X, X.H) + sym.kronecker_product(X.H, X)))
X_2 = sym.kronecker_product(X, X)

Xs = [I, X, X*X]

for i in range(0, 3):
    for j in range(0, 3):
        residue = J * sym.kronecker_product(Xs[i], Xs[j]) - sym.kronecker_product(Xs[i], Xs[j]) * J
        print(residue)
