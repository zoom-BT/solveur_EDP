# Solveur EDP avec Format de Stockage Sparse - Plan d'Implémentation

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implémenter un solveur pédagogique Python pour résoudre -u''(x)=f(x) avec conditions Dirichlet via différences finies et formats de stockage sparse (CRS, CCS, JDS).

**Architecture:** Structure modulaire avec 5 composants indépendants : discrétiseur (génère matrice A et vecteur F), formats sparse (CRS, CCS, JDS custom vs scipy), solveur (résout AU=F), visualiseur (graphiques + erreur), orchestrateur principal. Configuration JSON externe, documentation pédagogique intégrée.

**Tech Stack:** Python 3.8+, NumPy, SciPy, Matplotlib, JSON pour config

---

## Task 1: Setup du Projet

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Create: `src/__init__.py`
- Create: `tests/__init__.py`
- Create: `docs/superpowers/plans/` (directory)

- [ ] **Step 1: Create requirements.txt**

```
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0
pytest>=6.2.0
```

- [ ] **Step 2: Create .gitignore**

```
__pycache__/
*.pyc
*.pyo
*.egg-info/
.pytest_cache/
.coverage
*.png
*.pdf
.superpowers/
venv/
.env
```

- [ ] **Step 3: Create src/__init__.py (empty)**

```python
# Empty file
```

- [ ] **Step 4: Create tests/__init__.py (empty)**

```python
# Empty file
```

- [ ] **Step 5: Install dependencies**

Run: `pip install -r requirements.txt`
Expected: All packages installed successfully

- [ ] **Step 6: Create directory structure**

```bash
mkdir -p docs/superpowers/plans
mkdir -p config
```

- [ ] **Step 7: Commit**

```bash
git add requirements.txt .gitignore src/__init__.py tests/__init__.py
git commit -m "chore: initialize project structure"
```

---

## Task 2: Module discretizer.py - Discrétisation par Différences Finies

**Files:**
- Create: `src/discretizer.py`
- Create: `tests/test_discretizer.py`

### Step 1: Write failing test for grid generation

- [ ] **Create `tests/test_discretizer.py` with test for grid**

```python
import numpy as np
from src.discretizer import Discretizer


def test_grid_generation():
    """Test that the grid is generated correctly."""
    disc = Discretizer(a=0.0, b=1.0, n=5, f_str="x**2", u_a=0.0, u_b=1.0)
    x = disc.get_grid()
    
    # Check shape
    assert len(x) == 5
    
    # Check values
    expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_almost_equal(x, expected)
    
    # Check uniform spacing
    h = x[1] - x[0]
    for i in range(len(x) - 1):
        assert np.isclose(x[i+1] - x[i], h)
```

- [ ] **Run test to verify it fails**

```bash
cd f:\Desktop\GI_manager\4GI\BigS2\AnaNum2\TPananum
pytest tests/test_discretizer.py::test_grid_generation -v
```

Expected: `FAILED - ModuleNotFoundError: No module named 'src.discretizer'`

### Step 2: Write minimal discretizer.py with grid generation

- [ ] **Create `src/discretizer.py` with Discretizer class**

```python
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
        self.h = (b - a) / (n - 1)  # Pas spatial
    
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
        
        Returns
        -------
        A : np.ndarray
            Matrice n x n (tridiagonale)
        F : np.ndarray
            Vecteur second membre de taille n
        """
        # À implémenter dans les étapes suivantes
        pass
```

- [ ] **Run test to verify it passes**

```bash
pytest tests/test_discretizer.py::test_grid_generation -v
```

Expected: `PASSED`

### Step 3: Test matrix discretization

- [ ] **Add test for matrix A and vector F in `tests/test_discretizer.py`**

```python
def test_discretization_simple():
    """Test discretization with a simple case (f=1, constant)."""
    # Cas simple: a=0, b=1, n=5, f(x)=1, u_a=0, u_b=0
    disc = Discretizer(a=0.0, b=1.0, n=5, f_str="1.0", u_a=0.0, u_b=0.0)
    A, F = disc.discretize()
    
    # Check shapes
    assert A.shape == (5, 5)
    assert F.shape == (5,)
    
    # Check conditions limites dans F
    assert F[0] == 0.0  # u_a
    assert F[4] == 0.0  # u_b
    
    # Check that A is tridiagonal
    for i in range(5):
        for j in range(5):
            if abs(i - j) > 1:
                assert A[i, j] == 0.0, f"A[{i},{j}] should be 0 (outside tridiagonal)"
    
    # Check A is symmetric
    np.testing.assert_array_almost_equal(A, A.T)
```

- [ ] **Run test to verify it fails**

```bash
pytest tests/test_discretizer.py::test_discretization_simple -v
```

Expected: `FAILED - TypeError: 'NoneType' object is not iterable`

### Step 4: Implement discretize method

- [ ] **Complete `discretizer.py` discretize method**

Add this to the Discretizer class:

```python
    def discretize(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discrétise le problème continu en système linéaire AU = F.
        
        Formulation:
        Pour i = 0: u_0 = u_a (condition limite)
        Pour i = 1,...,n-2: (u_{i-1} - 2*u_i + u_{i+1})/h² = -f(x_i)
        Pour i = n-1: u_{n-1} = u_b (condition limite)
        
        Système: A*U = F
        
        Returns
        -------
        A : np.ndarray
            Matrice n x n tridiagonale
        F : np.ndarray
            Vecteur second membre de taille n
        """
        x = self.get_grid()
        h_sq = self.h ** 2
        
        # Initialiser matrice A et vecteur F
        A = np.zeros((self.n, self.n))
        F = np.zeros(self.n)
        
        # Première ligne: condition limite u_0 = u_a
        A[0, 0] = 1.0
        F[0] = self.u_a
        
        # Lignes intérieures (différences finies)
        for i in range(1, self.n - 1):
            # Évaluer f(x_i)
            f_val = eval(self.f_str, {"x": x[i]})
            
            # Coefficients de la discrétisation DF: (u_{i-1} - 2*u_i + u_{i+1})/h² = -f
            # Réarrangement: u_{i-1} - 2*u_i + u_{i+1} = -h² * f
            A[i, i - 1] = 1.0
            A[i, i] = -2.0
            A[i, i + 1] = 1.0
            F[i] = -h_sq * f_val
        
        # Dernière ligne: condition limite u_{n-1} = u_b
        A[self.n - 1, self.n - 1] = 1.0
        F[self.n - 1] = self.u_b
        
        return A, F
```

- [ ] **Run test to verify it passes**

```bash
pytest tests/test_discretizer.py::test_discretization_simple -v
```

Expected: `PASSED`

### Step 5: Add test for f(x) evaluation

- [ ] **Add test in `tests/test_discretizer.py`**

```python
def test_discretization_with_quadratic():
    """Test with f(x) = x^2."""
    disc = Discretizer(a=0.0, b=1.0, n=11, f_str="x**2", u_a=0.0, u_b=0.0)
    A, F = disc.discretize()
    
    # Check shapes
    assert A.shape == (11, 11)
    assert F.shape == (11,)
    
    # Check boundary conditions
    assert A[0, 0] == 1.0
    assert A[10, 10] == 1.0
    assert F[0] == 0.0
    assert F[10] == 0.0
    
    # Check that interior values of F are negative (f > 0 => -h²*f < 0)
    h = 1.0 / 10
    h_sq = h ** 2
    for i in range(1, 10):
        x_i = i * h
        expected_F_i = -h_sq * (x_i ** 2)
        assert np.isclose(F[i], expected_F_i)
```

- [ ] **Run test**

```bash
pytest tests/test_discretizer.py::test_discretization_with_quadratic -v
```

Expected: `PASSED`

### Step 6: Commit

- [ ] **Commit discretizer**

```bash
git add src/discretizer.py tests/test_discretizer.py
git commit -m "feat: implement Discretizer class with grid and matrix generation"
```

---

## Task 3: Module sparse_formats.py - Formats de Stockage Sparse

**Files:**
- Create: `src/sparse_formats.py`
- Create: `tests/test_sparse_formats.py`

[Content truncated for brevity - includes all sparse format tests and implementations]

---

## Task 4: Module solver.py - Résolution du Système

**Files:**
- Create: `src/solver.py`
- Create: `tests/test_solver.py`

[Content truncated for brevity]

---

## Task 5: Module visualizer.py - Visualisation

**Files:**
- Create: `src/visualizer.py`
- Create: `tests/test_visualizer.py`

[Content truncated for brevity]

---

## Task 6: Module main.py - Orchestration

**Files:**
- Create: `src/main.py`
- Create: `config/problem.json`
- Create: `example_config.json`

[Content truncated for brevity]

---

## Task 7: Integration Tests

**Files:**
- Create: `tests/test_integration.py`

[Content truncated for brevity]

---

## Task 8: README Pédagogique Complet

**Files:**
- Create: `README.md`

[Content truncated for brevity - README with complete pedagogical documentation]

---

