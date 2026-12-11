# Sélection et importance des variables explicatives en Machine Learning par optimisation quantique

Projet du module *Introduction au calcul quantique* (Master 2 MACIA, CY Cergy Paris Université,
année 2026-2027), réalisé par **Kewe Ndiaye** et **Mor Sall**. Encadrant : Louis Garrigue.

## Objectif

Sélectionner, parmi des variables explicatives, un sous-ensemble de `k` variables à la fois
**pertinentes** et **peu redondantes**, en :

1. formulant le problème comme un **QUBO** ;
2. le transformant en **Hamiltonien d'Ising** ;
3. le résolvant avec l'algorithme **QAOA** (1 puis 2 couches), simulé avec Qiskit ;
4. comparant le résultat à la **recherche exhaustive** et à une sélection classique par
   information mutuelle, puis en évaluant la qualité prédictive avec une régression logistique.

Fonction de coût :

```
F(z) = - sum_i r_i z_i  +  lambda * sum_{i<j} c_ij z_i z_j  +  mu * (sum_i z_i - k)^2
```

où `r_i` est la pertinence de la variable `i` (information mutuelle avec la cible),
`c_ij` la redondance entre `i` et `j` (corrélation absolue de Pearson), et `lambda`, `mu` les
poids des pénalités.

## Jeu de données

Breast Cancer Wisconsin (Diagnostic) : 569 observations, 30 variables, 2 classes.
Séparation 80 % apprentissage / 20 % test ; la sélection de variables est faite sur
l'apprentissage uniquement.

## Résultats principaux

Paramètres : p = 10 variables candidates, k = 4, lambda = 1, mu = 2, 5 initialisations,
4096 mesures.

- QAOA retrouve l'optimum exact (F_min ≈ 2,6270) pour P = 1 et P = 2.
- Probabilité de l'optimum : 2,35 % pour P = 1 (environ 24 fois le tirage uniforme),
  0,016 % pour P = 2.
- Sélection QUBO à 4 variables : accuracy 94,74 %, identique à la sélection par information
  mutuelle, avec une redondance moyenne réduite de 22,6 %.
- Ce bénéfice vient de la formulation QUBO, et non de QAOA, qui sert ici de preuve de concept.
  Aucun avantage quantique n'est démontré (simulation idéale, un seul jeu de données).

## Structure du dépôt

```
code/            notebook complet (données, QUBO, QAOA) et exemple minimal à 4 variables
rapport/         rapport final (PDF)
presentation/    diapositives (PDF) et texte oral (français et anglais)
docs/            proposition de projet
requirements.txt dépendances Python
```

## Installation et utilisation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook code/qaoa_selection_variables.ipynb
```

- `code/qaoa_selection_variables.ipynb` : pipeline complet (exploration des données,
  pertinence et redondance, QUBO, recherche exhaustive, Hamiltonien, circuit QAOA, optimisation
  COBYLA, mesures, évaluation).
- `code/qaoa_exemple_p4.py` : exemple illustratif minimal (p = 4, k = 2, données fictives).
  L'option `bounds` de COBYLA demande une version récente de SciPy.

## Références

- E. Farhi, J. Goldstone, S. Gutmann, *A Quantum Approximate Optimization Algorithm*,
  arXiv:1411.4028 (2014).
- A. Lucas, *Ising formulations of many NP problems*, Frontiers in Physics 2, 5 (2014).
- S. Mücke et al., *Feature selection on quantum computers*, Quantum Machine Intelligence 5, 11 (2023).
- H. Peng, F. Long, C. Ding, *Feature selection based on mutual information*, IEEE TPAMI 27(8) (2005).
