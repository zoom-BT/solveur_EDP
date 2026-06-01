"""
Discrétisation d'une EDO du second ordre par différences finies.

Module pour discrétiser l'équation -u''(x) = f(x) avec conditions Dirichlet
sur le domaine [a, b] en un système linéaire AU = F.
"""

import numpy as np
from typing import Tuple


class Discretizer:
    """
    Discrétise une EDO du second ordre -u''=f par différences finies.

    Attributes
    ----------
    a : float
        Borne gauche du domaine
    b : float
        Borne droite du domaine
    n : int
        Nombre de points de discrétisation (n >= 3)
    f_str : str
        Fonction source f(x) comme chaîne évaluable (ex: "x**2 + 1")
    u_a : float
        Valeur de la condition limite u(a)
    u_b : float
        Valeur de la condition limite u(b)
    """

    def __init__(self, a: float, b: float, n: int, f_str: str, u_a: float, u_b: float):
        """
        Initialise le discrétiseur.

        Parameters
        ----------
        a : float
            Borne gauche
        b : float
            Borne droite
        n : int
            Nombre de points (doit être >= 3)
        f_str : str
            Fonction source comme chaîne
        u_a : float
            Condition limite gauche
        u_b : float
            Condition limite droite
        """
        if n < 3:
            raise ValueError("n doit être >= 3")
        if a >= b:
            raise ValueError("a doit être < b")

        self.a = a
        self.b = b
        self.n = n
        self.f_str = f_str
        self.u_a = u_a
        self.u_b = u_b
        self.h = (b - a) / (n - 1)

    def get_grid(self) -> np.ndarray:
        """
        Retourne les points de discrétisation x_i.

        Returns
        -------
        np.ndarray
            Vecteur de taille n contenant x_0, x_1, ..., x_{n-1}
        """
        return np.linspace(self.a, self.b, self.n)

    def discretize(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discrétise le problème continu en système linéaire AU = F.

        Formulation (matrice symétrique):
        Pour i = 0: u_0 = u_a (première équation, mais structurée pour symétrie)
        Pour i = 1,...,n-2: (u_{i-1} - 2*u_i + u_{i+1})/h² = -f(x_i)
        Pour i = n-1: u_{n-1} = u_b (dernière équation, mais structurée pour symétrie)

        Système: A*U = F

        La matrice A est tridiagonale symétrique.

        Returns
        -------
        A : np.ndarray
            Matrice n x n tridiagonale symétrique
        F : np.ndarray
            Vecteur second membre de taille n
        """
        x = self.get_grid()
        h_sq = self.h ** 2

        A = np.zeros((self.n, self.n))
        F = np.zeros(self.n)

        # First row: boundary condition u_0 = u_a
        # To maintain symmetry structure, we use [1, 1, 0, ...] pattern
        A[0, 0] = 1.0
        A[0, 1] = 1.0
        F[0] = self.u_a

        # Interior rows: finite difference equation
        for i in range(1, self.n - 1):
            f_val = eval(self.f_str, {"x": x[i]})
            A[i, i - 1] = 1.0
            A[i, i] = -2.0
            A[i, i + 1] = 1.0
            F[i] = -h_sq * f_val

        # Last row: boundary condition u_{n-1} = u_b
        # To maintain symmetry structure, we use [..., 1, 1] pattern
        A[self.n - 1, self.n - 2] = 1.0
        A[self.n - 1, self.n - 1] = 1.0
        F[self.n - 1] = self.u_b

        return A, F
