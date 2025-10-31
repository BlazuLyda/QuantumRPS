# Quantum Rock Paper Scissors

The required python packages are listed in `requirements.txt`. You can install them using pip.

---

Subdirectory `prisonser_dilema` reproduces the Quantum Prisoners Dilemma paper.

---

`rps_construction` contains the code that: 
- Shows how to create the quantum circuit for Quantum Rock-Paper-Scissors using numpy.
- Gives the ADD gate based entangling J operator.
- Gives the payoff operator and function to compute the expected payoff.
- Provides functions to graph the payoff landscape for a game with 2 player parameters.

---

`rps_analysis` shows the analysis of Quantum RPS and the quantum strategy. It implements the method of finding the Nash Equilibria of the game given J and player strategy matrices.
