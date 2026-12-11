"""
Projet QAOA – sélection de variables explicatives
Exemple illustratif : personne 1
Données fictives du document : p=4, k=2, lambda=1, mu=2.

Dépendances :
    pip install numpy matplotlib scipy qiskit qiskit-aer
"""

import itertools
import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector


# =====================================================
# 1. DONNEES DU PROBLEME
# =====================================================

p = 4
k = 2

r = np.array([0.90, 0.80, 0.30, 0.60], dtype=float)

# La diagonale vaut 1 dans le document.
# Elle n'intervient pas dans la somme QUBO, qui utilise i < j.
c = np.array([
    [1.00, 0.95, 0.15, 0.20],
    [0.95, 1.00, 0.25, 0.30],
    [0.15, 0.25, 1.00, 0.10],
    [0.20, 0.30, 0.10, 1.00]
], dtype=float)

lam = 1.0
mu = 2.0

if len(r) != p:
    raise ValueError(f"r doit contenir exactement {p} valeurs.")
if c.shape != (p, p):
    raise ValueError(f"c doit être une matrice {p} x {p}.")
if not np.allclose(c, c.T):
    raise ValueError("La matrice c doit être symétrique.")
if not np.all(np.isfinite(r)) or not np.all(np.isfinite(c)):
    raise ValueError("r et c doivent contenir uniquement des valeurs finies.")
if not (0 <= k <= p):
    raise ValueError("k doit être compris entre 0 et p.")
if lam < 0 or mu <= 0:
    raise ValueError("lambda doit être positif ou nul et mu strictement positif.")


# =====================================================
# 2. FONCTION DE COUT QUBO
# =====================================================

def F(z, r, c, lam, mu, k):
    """Fonction de coût QUBO à minimiser."""
    p_local = len(z)

    pertinence = -sum(r[i] * z[i] for i in range(p_local))

    redondance = lam * sum(
        c[i, j] * z[i] * z[j]
        for i in range(p_local)
        for j in range(i + 1, p_local)
    )

    penalite = mu * (sum(z) - k) ** 2

    return float(pertinence + redondance + penalite)


# =====================================================
# 3. COEFFICIENTS DU HAMILTONIEN ISING
# =====================================================

def coefficients(r, c, lam, mu, k):
    """
    Écrit le coût sous la forme :
        H = somme_i h[i] Z_i + somme_(i,j) J[i,j] Z_i Z_j
    avec z_i = (1 - Z_i) / 2.

    Une constante additive est omise car elle ne change pas
    les probabilités produites par QAOA.
    """
    p_local = len(r)

    h = [
        r[i] / 2
        - lam / 4 * sum(c[i, j] for j in range(p_local) if j != i)
        - mu * (p_local - 2 * k) / 2
        for i in range(p_local)
    ]

    J = {
        (i, j): lam * c[i, j] / 4 + mu / 2
        for i in range(p_local)
        for j in range(i + 1, p_local)
    }

    return h, J


h, J = coefficients(r, c, lam, mu, k)

print("===== DONNEES =====")
print("p =", p, "| k =", k, "| lambda =", lam, "| mu =", mu)
print("Vecteur r :", r)
print("Matrice C :\n", c)
print("\nCoefficients h :")
print(h)
print("\nCoefficients J :")
print(J)


# =====================================================
# 4. CIRCUIT QAOA
# =====================================================

def qaoa_circuit(h, J, gammas, betas):
    p_local = len(h)
    qc = QuantumCircuit(p_local)

    # État initial uniforme
    qc.h(range(p_local))

    # Couches QAOA
    for gamma, beta in zip(gammas, betas):

        # Évolution selon les termes h_i Z_i
        for i in range(p_local):
            qc.rz(2 * gamma * h[i], i)

        # Évolution selon les termes J_ij Z_i Z_j
        for (i, j), Jij in J.items():
            qc.rzz(2 * gamma * Jij, i, j)

        # Opérateur de mélange
        for i in range(p_local):
            qc.rx(2 * beta, i)

    return qc


# =====================================================
# 5. PROBABILITES EXACTES
# =====================================================

def exact_probs(qc, p_local):
    state = Statevector(qc)
    raw_probs = state.probabilities_dict()

    # Qiskit affiche les bits dans l'ordre inverse :
    # on remet les configurations dans l'ordre z0, z1, ...
    probs = {
        tuple(int(bit) for bit in bitstring[::-1]): probability
        for bitstring, probability in raw_probs.items()
    }
    return probs


# =====================================================
# 6. RECHERCHE EXHAUSTIVE
# =====================================================

all_configs = list(itertools.product([0, 1], repeat=p))

costs = {
    z: F(z, r, c, lam, mu, k)
    for z in all_configs
}

best_exact = min(all_configs, key=lambda z: costs[z])
Fmin = costs[best_exact]

print("\n===== RECHERCHE EXHAUSTIVE =====")
print("Solution optimale (ordre X1, X2, X3, X4) :", best_exact)
print("Variables sélectionnées :", [
    f"X{i + 1}" for i, value in enumerate(best_exact) if value == 1
])
print("Coût optimal :", Fmin)
print("Nombre de configurations :", len(all_configs))

print("\nToutes les combinaisons réalisables :")
for z in all_configs:
    if sum(z) == k:
        selected = [f"X{i + 1}" for i, value in enumerate(z) if value == 1]
        print(f"{selected} : coût = {costs[z]:.6f}")


# =====================================================
# 7. ENERGIE MOYENNE ET OPTIMISATION QAOA
# =====================================================

def energy(params, h, J, costs, P):
    gammas = params[:P]
    betas = params[P:]

    qc = qaoa_circuit(h, J, gammas, betas)
    probs = exact_probs(qc, len(h))

    return float(sum(probability * costs[z] for z, probability in probs.items()))


def optimize_qaoa(P, h, J, costs, seed=0, n_starts=20):
    rng = np.random.default_rng(seed)
    best = None

    for iteration in range(n_starts):
        x0 = rng.uniform(0, np.pi, 2 * P)

        result = minimize(
            energy,
            x0,
            args=(h, J, costs, P),
            method="COBYLA",
            bounds=[(0, np.pi)] * (2 * P),
            options={
                "maxiter": 1000,
                "rhobeg": 0.5,
                "tol": 1e-6
            }
        )

        if best is None or result.fun < best.fun:
            best = result

        print(
            f"P={P} | Départ {iteration + 1}/{n_starts} "
            f"| Énergie = {result.fun:.6f}"
        )

    return best


print("\n===== OPTIMISATION QAOA P=1 =====")
best_P1 = optimize_qaoa(1, h, J, costs, seed=0)

print("\n===== OPTIMISATION QAOA P=2 =====")
best_P2 = optimize_qaoa(2, h, J, costs, seed=1)


# =====================================================
# 8. EVALUATION EXACTE
# =====================================================

def evaluate_qaoa(best, P, h, J, costs, best_exact, k):
    gammas = best.x[:P]
    betas = best.x[P:]

    qc = qaoa_circuit(h, J, gammas, betas)
    probs = exact_probs(qc, len(h))

    mean_energy = sum(probs[z] * costs[z] for z in probs)

    # Probabilité d'obtenir une configuration qui sélectionne k variables
    feasibility = sum(
        probability
        for z, probability in probs.items()
        if sum(z) == k
    )

    # Probabilité de la solution optimale exacte
    probability_optimum = probs.get(best_exact, 0.0)

    feasible = [z for z in probs if sum(z) == k]

    most_probable = max(feasible, key=lambda z: probs[z])
    best_cost = min(feasible, key=lambda z: costs[z])

    return {
        "qc": qc,
        "probs": probs,
        "energy": mean_energy,
        "feasibility": feasibility,
        "P_opt": probability_optimum,
        "most_probable": most_probable,
        "best_cost": best_cost
    }


result_P1 = evaluate_qaoa(best_P1, 1, h, J, costs, best_exact, k)
result_P2 = evaluate_qaoa(best_P2, 2, h, J, costs, best_exact, k)

for P, result in [(1, result_P1), (2, result_P2)]:
    print(f"\n===== RESULTATS QAOA P={P} =====")
    print("Énergie moyenne :", result["energy"])
    print("Écart à l'optimum :", result["energy"] - Fmin)
    print("Probabilité de faisabilité :", result["feasibility"])
    print("Probabilité de l'optimum :", result["P_opt"])
    print("Solution réalisable la plus probable :", result["most_probable"])
    print("Meilleure solution réalisable en coût :", result["best_cost"])
    print("Coût de cette solution :", costs[result["best_cost"]])


# =====================================================
# 9. SIMULATION AVEC 4096 TIRAGES
# =====================================================

simulator = AerSimulator()


def sampling_qaoa(best, P, h, J, shots=4096):
    gammas = best.x[:P]
    betas = best.x[P:]

    qc = qaoa_circuit(h, J, gammas, betas)

    measured_circuit = QuantumCircuit(len(h), len(h))
    measured_circuit.compose(qc, inplace=True)
    measured_circuit.measure(range(len(h)), range(len(h)))

    compiled = transpile(measured_circuit, simulator)

    job = simulator.run(
        compiled,
        shots=shots,
        seed_simulator=1234
    )

    return job.result().get_counts()


counts_P1 = sampling_qaoa(best_P1, 1, h, J)
counts_P2 = sampling_qaoa(best_P2, 2, h, J)

print("\n===== MESURES P=1 =====")
print(counts_P1)
print("\n===== MESURES P=2 =====")
print(counts_P2)


# =====================================================
# 10. EXTRACTION DES SOLUTIONS REALISABLES
# =====================================================

def extract_solutions(counts, r, c, lam, mu, k, shots=4096):
    solutions = {}

    for bitstring, count in counts.items():
        bitstring = bitstring.replace(" ", "")

        # Les chaînes de mesure Qiskit sont affichées à l'envers
        z = tuple(int(bit) for bit in bitstring[::-1])

        if sum(z) == k:
            solutions[z] = {
                "count": count,
                "probability": count / shots,
                "cost": F(z, r, c, lam, mu, k)
            }

    return dict(sorted(
        solutions.items(),
        key=lambda item: item[1]["cost"]
    ))


solutions_P1 = extract_solutions(counts_P1, r, c, lam, mu, k)
solutions_P2 = extract_solutions(counts_P2, r, c, lam, mu, k)


def display_solutions(solutions, P):
    print(f"\n===== SOLUTIONS REALISABLES P={P} =====")

    if not solutions:
        print(f"Aucune solution sélectionnant exactement {k} variables.")
        return

    for z, info in solutions.items():
        selected = [f"X{i + 1}" for i, value in enumerate(z) if value == 1]
        print(
            f"Solution : {selected} | "
            f"Tirages : {info['count']} | "
            f"Probabilité : {info['probability']:.4f} | "
            f"Coût : {info['cost']:.6f}"
        )


display_solutions(solutions_P1, 1)
display_solutions(solutions_P2, 2)


# =====================================================
# 11. HISTOGRAMMES DES PROBABILITES
# =====================================================

def plot_probabilities(result, P):
    probs = result["probs"]

    labels = ["".join(map(str, z)) for z in all_configs]
    values = [probs.get(z, 0.0) for z in all_configs]

    plt.figure(figsize=(12, 5))
    bars = plt.bar(range(len(labels)), values)

    # Mise en évidence de la solution optimale exacte
    optimal_index = all_configs.index(best_exact)
    bars[optimal_index].set_color("red")

    plt.xticks(range(len(labels)), labels)
    plt.xlabel("Configurations binaires (z1 z2 z3 z4)")
    plt.ylabel("Probabilité")
    plt.title(f"Distribution des probabilités QAOA (P={P})")
    plt.tight_layout()
    plt.show()


plot_probabilities(result_P1, 1)
plot_probabilities(result_P2, 2)


# =====================================================
# 12. TABLEAU COMPARATIF
# =====================================================

print("\n========== COMPARAISON FINALE ==========")
print(
    f"{'Méthode':<18}"
    f"{'Énergie':<15}"
    f"{'Écart':<15}"
    f"{'P(opt)':<15}"
    f"{'P(faisabilité)':<18}"
)
print("-" * 81)

print(
    f"{'Exhaustive':<18}"
    f"{Fmin:<15.6f}"
    f"{0.0:<15.6f}"
    f"{'-':<15}"
    f"{'-':<18}"
)

for P, result in [(1, result_P1), (2, result_P2)]:
    print(
        f"{'QAOA P=' + str(P):<18}"
        f"{result['energy']:<15.6f}"
        f"{result['energy'] - Fmin:<15.6f}"
        f"{result['P_opt']:<15.6f}"
        f"{result['feasibility']:<18.6f}"
    )
