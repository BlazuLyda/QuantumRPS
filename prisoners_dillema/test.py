from helper_functions import basis
import helper_functions as hf
import numpy as np

n = 20
gamma = 0
player = "A"
theta_a_array = np.linspace(0, np.pi, n)
theta_b_array = np.linspace(0, np.pi, n)
TA, TB = np.meshgrid(theta_a_array, theta_b_array, indexing='xy')

print(TB[:,0])