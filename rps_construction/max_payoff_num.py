from scipy.optimize import minimize
import numpy as np
from reward import expected_payoff
import reward
import circuit

# Quantum strategy. Parameters: alpha, beta
UQ = reward.quantum_strategy
# Balanced mixed classical strategy
UM = reward.mixed_strategy(np.arccos(1/np.sqrt(3)), np.pi/4) 
J = circuit.J_gate_add_3()


def expected_payoff_qstrat(alpha, beta):
    return expected_payoff(UQ(alpha, beta), UM, J)
    

def find_extrema_nelder():
    f = lambda x: -expected_payoff_qstrat(x[0], x[1])
    res = minimize(f, x0=[1.0, 1.0], method='Nelder-Mead')
    max_pt = res.x
    max_val = -res.fun
    return max_pt, max_val


# result = find_extrema_nelder()
# print(result)


maximum = np.array([-2.54665638 + 2*np.pi,  3.07026464, 0.6408954944749936])
minimum = np.array([ 1.49950652, -0.97585106 + 2*np.pi, -0.6408954943656923])


print(maximum)
print(minimum)
