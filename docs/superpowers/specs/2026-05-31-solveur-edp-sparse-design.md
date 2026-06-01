# Design : Solveur EDP avec Format de Stockage Sparse

**Date:** 2026-05-31  
**Contexte:** TP Analyse Numérique - Résolution d'équation différentielle ordinaire via différences finies et formats sparse  
**Langage:** Python  
**Objectif:** Solveur pédagogique pour -u''(x) = f(x) avec conditions Dirichlet

---

## 1. Spécification Mathématique

### 1.1 Problème Continu
Résoudre l'équation différentielle ordinaire (EDO) du second ordre :
```
-u''(x) = f(x)    pour x ∈ [a, b]
u(a) = u_a        (condition Dirichlet gauche)
u(b) = u_b        (condition Dirichlet droite)
```

où :
- `f(x)` est le terme source (fonction donnée)
- `u_a`, `u_b` sont les valeurs aux limites
- `u(x)` est la solution inconnue

### 1.2 Discrétisation par Différences Finies

**Domaine discrétisé :**
- Nombre total de points : `n`
- Pas spatial : `h = (b - a) / (n - 1)` (différence entre deux points consécutifs)
- Points de discrétisation : `x_i = a + i*h` pour `i = 0, 1, ..., n-1`
- Vérification : `x_{i+1} - x_i = h` (pas uniforme)

**Approximation de la dérivée seconde :**
```
u''(x_i) ≈ (u_{i-1} - 2*u_i + u_{i+1}) / h²
```

**Système discret :**
En substituant dans l'équation originale et en réarrangeant :
```
-(u_{i-1} - 2*u_i + u_{i+1}) / h² = f(x_i)
```

Pour les points intérieurs `i = 1, 2, ..., n-2` :
```
u_{i-1} - 2*u_i + u_{i+1} = -h² * f(x_i)
```

**Conditions aux limites :**
```
u_0 = u_a
u_{n-1} = u_b
```

### 1.3 Formulation Matricielle

Le système discret peut être écrit sous forme matricielle :
```
A * U = F
```

où :
- `U = [u_0, u_1, ..., u_{n-1}]^T` est le vecteur solution
- `A` est une matrice `n × n` tridiagonale
- `F` est le vecteur second membre

**Structure de la matrice A (tridiagonale) :**
```
| 1    0    0   ...  0   |
| 1   -2    1   ...  0   |
| 0    1   -2   ...  0   |
| ... ... ... ... ...  ... |
| 0    0   ...  1   -2   1 |
| 0    0   ... ...  0   1 |
```

avec `A[i,i-1] = 1/h²`, `A[i,i] = -2/h²`, `A[i,i+1] = 1/h²` pour `i = 1, ..., n-2`

**Vecteur F :**
```
F[0] = u_a
F[i] = -h² * f(x_i)     pour i = 1, ..., n-2
F[n-1] = u_b
```

### 1.4 Exemple Numérique Complet

**Cas test :** a=0, b=1, n=5, f(x)=1, u_a=0, u_b=0

**Calcul du pas h :**
- h = (b - a) / (n - 1) = (1 - 0) / (5 - 1) = 1/4 = 0.25
- Vérification : x_{i+1} - x_i = 0.25 ✓
- h² = 0.0625

**Points de discrétisation :**
- x_0 = 0.00
- x_1 = 0.25
- x_2 = 0.50
- x_3 = 0.75
- x_4 = 1.00

**Évaluation de f :**
- f(x_i) = [?, 1, 1, 1, ?] (les bornes ne sont pas évaluées, utilisées les CL u_a, u_b)

**Matrice A (5×5) :**
```
|  1    0    0    0    0  |
| 16  -32   16    0    0  |
|  0   16  -32   16    0  |
|  0    0   16  -32   16  |
|  0    0    0    0    1  |
```

**Vecteur F :**
```
F = [0, -1*(0.0625), -1*(0.0625), -1*(0.0625), 0]^T
  = [0, -0.0625, -0.0625, -0.0625, 0]^T
```

**Résolution :** A * U = F donne U ≈ [0, ?, ?, ?, 0]

---

## 2. Architecture du Projet

### 2.1 Structure des Répertoires

```
TPananum/
├── config/
│   └── problem.json                    # Configuration du problème
├── src/
│   ├── __init__.py
│   ├── discretizer.py                  # Discrétisation (matrice A, vecteur F)
│   ├── sparse_formats.py               # Formats sparse: CRS, CCS, JDS
│   ├── solver.py                       # Résolution (custom + scipy)
│   ├── visualizer.py                   # Visualisation et graphiques
│   └── main.py                         # Point d'entrée principal
├── docs/
│   └── superpowers/specs/
│       └── 2026-05-31-solveur-edp-sparse-design.md  # Cette spec
├── README.md                           # Documentation pédagogique
├── example_config.json                 # Exemple de configuration
├── requirements.txt                    # Dépendances Python
└── .gitignore
```

### 2.2 Dépendances

- `numpy` : opérations matricielles denses
- `scipy` : matrices sparse et solveurs
- `matplotlib` : visualisation
- (optionnel) `python-docx` : pour remplir le rapport plus tard

---

## 3. Spécification des Modules

### 3.1 Module `discretizer.py`

**Responsabilité :** Discrétiser le problème continu en système linéaire AU=F

**Classe `Discretizer`**

```python
class Discretizer:
    """
    Discrétise une EDO du second ordre -u''=f par différences finies.
    
    Attributes:
        a (float): Borne gauche du domaine
        b (float): Borne droite du domaine
        n (int): Nombre de points de discrétisation
        f_str (str): Fonction source f(x) comme chaîne évaluable
        u_a (float): Condition limite u(a)
        u_b (float): Condition limite u(b)
    """
    
    def __init__(self, a, b, n, f_str, u_a, u_b):
        """Initialise le discrétiseur."""
        
    def discretize(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discrétise le problème.
        
        Returns:
            A (np.ndarray): Matrice n×n tridiagonale
            F (np.ndarray): Vecteur second membre de taille n
        """
        
    def get_grid(self) -> np.ndarray:
        """Retourne les points de discrétisation x_i."""
```

**Détails d'implémentation :**
- Calcule h = (b - a) / (n - 1)
- Évalue f(x_i) en utilisant `eval()` sur f_str
- Construit A (matrice dense numpy)
- Construit F selon les règles de DF

---

### 3.2 Module `sparse_formats.py`

**Responsabilité :** Implémenter et gérer les formats de stockage sparse

**Classe abstraite `SparseMatrix`**

```python
class SparseMatrix:
    """Classe abstraite pour les formats sparse."""
    
    def to_dense(self) -> np.ndarray:
        """Convertit en matrice dense numpy."""
        
    def multiply_vector(self, v: np.ndarray) -> np.ndarray:
        """Calcule A * v efficacement."""
        
    @staticmethod
    def from_dense(A: np.ndarray) -> 'SparseMatrix':
        """Crée une instance à partir d'une matrice dense."""
```

**Implémentations concrètes :**

1. **Classe `CRS` (Compressed Row Storage)**
   - Stockage : `row_ptr`, `col_idx`, `values`
   - Accès efficace ligne par ligne
   - Optimisée pour multiplication matrice-vecteur

2. **Classe `CCS` (Compressed Column Storage)**
   - Stockage : `col_ptr`, `row_idx`, `values`
   - Accès efficace colonne par colonne

3. **Classe `JDS` (Jagged Diagonal Storage)**
   - Stockage : diagonales compressées
   - Moins courant, plus avancé pédagogiquement

**Comparaison avec scipy :**
- Les implémentations custom sont comparées avec `scipy.sparse.csr_matrix`, etc.
- Les deux approches doivent produire les mêmes résultats

---

### 3.3 Module `solver.py`

**Responsabilité :** Résoudre le système AU=F

**Classe `Solver`**

```python
class Solver:
    """
    Résout le système linéaire AU=F.
    
    Attributes:
        A (np.ndarray): Matrice n×n
        F (np.ndarray): Vecteur second membre
        format (str): Format sparse à utiliser (crs, ccs, jds, scipy_csr, scipy_csc)
        method (str): Méthode de résolution (custom ou scipy)
    """
    
    def solve(self) -> np.ndarray:
        """
        Résout AU=F.
        
        Returns:
            U (np.ndarray): Vecteur solution
        """
```

**Stratégies de résolution :**
- `format='crs', method='custom'` : utilise CRS custom et résolution directe
- `format='crs', method='scipy'` : convertit en `scipy.sparse.csr_matrix`
- `format='scipy_csr'` : utilise directement scipy
- Autres combinations avec CCS, JDS

**Note :** Pour une matrice tridiagonale, `scipy.sparse.linalg.solve()` est efficace

---

### 3.4 Module `visualizer.py`

**Responsabilité :** Afficher la solution et l'erreur

**Classe `Visualizer`**

```python
class Visualizer:
    """
    Visualise la solution numérique et l'erreur.
    
    Attributes:
        x (np.ndarray): Points de discrétisation
        u (np.ndarray): Solution numérique
        u_exact (np.ndarray or None): Solution exacte (optionnel)
    """
    
    def plot_solution(self, filename: str):
        """Trace u(x) et la sauvegarde en PNG."""
        
    def plot_error(self, filename: str):
        """Trace l'erreur |u_num - u_exact| si disponible."""
        
    def show_all(self):
        """Affiche tous les graphiques."""
```

**Graphiques :**
- Courbe u(x) avec les points de discrétisation
- Courbe u_exact(x) en pointillés si disponible
- Graphique d'erreur (en échelle log si pertinent)
- Statistiques : erreur max, erreur L2

---

### 3.5 Module `main.py`

**Responsabilité :** Orchestrer le flux complet

**Algorithme :**
1. Charger la configuration JSON
2. Créer un `Discretizer` et discrétiser
3. Créer un `Solver` avec le format spécifié et résoudre
4. Évaluer la solution exacte (si disponible)
5. Créer un `Visualizer` et tracer
6. Afficher les résultats

```python
def main(config_file: str):
    """
    Orchestre la résolution complète.
    
    Args:
        config_file (str): Chemin vers problem.json
    """
```

---

## 4. Configuration JSON

**Fichier :** `config/problem.json`

```json
{
  "domain": {
    "a": 0.0,
    "b": 1.0
  },
  "discretization": {
    "n": 100
  },
  "problem": {
    "f": "x**2 + 1",
    "u_a": 0.0,
    "u_b": 1.0,
    "u_exact": "x**3/3 + x"
  },
  "solver": {
    "format": "crs",
    "method": "custom"
  },
  "output": {
    "plot_solution": "solution.png",
    "plot_error": "error.png",
    "show_plots": true
  }
}
```

**Champs :**
- `domain.a, b` : bornes du domaine [a, b]
- `discretization.n` : nombre de points
- `problem.f` : chaîne Python pour f(x)
- `problem.u_a, u_b` : conditions limites
- `problem.u_exact` : (optionnel) solution analytique pour comparaison
- `solver.format` : crs, ccs, jds, scipy_csr, scipy_csc
- `solver.method` : custom ou scipy
- `output.*` : fichiers et affichage

---

## 5. Documentation Pédagogique (README.md)

Le README doit contenir :

### 5.1 Théorie Mathématique
- Équation différentielle et conditions limites
- Approximation par différences finies (formule h, u'', justification)
- Système matriciel AU=F avec structure explicite

### 5.2 Exemple Numérique Complet
- Cas test : a=0, b=1, n=5, f(x)=1, u_a=0, u_b=0
- Calcul détaillé : h, points, matrice A, vecteur F
- Affichage des matrices et résolution

### 5.3 Diagrammes Visuels (en ASCII/texte)
- Représentation du domaine discrétisé
- Structure tridiagonale de A
- Flux global : config → discrétisation → formats → résolution → visualisation

### 5.4 Formats de Stockage Sparse
- CRS (Compressed Row Storage) : définition, exemple 3×3
- CCS (Compressed Column Storage) : définition, exemple 3×3
- JDS (Jagged Diagonal Storage) : définition, exemple
- Comparaison : avantages, limitations, cas d'usage

### 5.5 Utilisation et Installation
- Installation des dépendances (`pip install -r requirements.txt`)
- Exécution : `python src/main.py config/problem.json`
- Configuration custom dans `problem.json`
- Interprétation des résultats

### 5.6 Code Source Annoté
- Exemples de code pour chaque module
- Docstrings numpy-style
- Commentaires pédagogiques

---

## 6. Docstrings et Documentation du Code

**Style :** NumPy docstring style

```python
def example_function(param1, param2):
    """
    Brief description.
    
    Longer description explaining the purpose and behavior.
    
    Parameters
    ----------
    param1 : type
        Description of param1.
    param2 : type
        Description of param2.
    
    Returns
    -------
    return_type
        Description of the return value.
    
    Examples
    --------
    >>> result = example_function(1, 2)
    >>> print(result)
    3
    """
```

**Commentaires dans le code :**
- Expliciter les calculs clés (h, construction A, etc.)
- Justifier les choix d'implémentation
- Référencer les formules mathématiques par section

---

## 7. Flux d'Exécution

```
main.py
  │
  ├─→ Charger config JSON
  │     {domain, discretization, problem, solver, output}
  │
  ├─→ Discrétisation
  │     discretizer = Discretizer(a, b, n, f_str, u_a, u_b)
  │     A, F = discretizer.discretize()
  │
  ├─→ Conversion format sparse
  │     A_sparse = sparse_formats.from_dense(A, format='crs')
  │
  ├─→ Résolution
  │     solver = Solver(A, F, format='crs', method='custom')
  │     U = solver.solve()
  │
  ├─→ Évaluation solution exacte (si disponible)
  │     u_exact = eval(u_exact_str, {'x': x})
  │
  └─→ Visualisation
        visualizer = Visualizer(x, U, u_exact)
        visualizer.plot_solution("solution.png")
        visualizer.plot_error("error.png")
        visualizer.show_all()
```

---

## 8. Cas d'Erreur et Validation

**Validations :**
- n ≥ 3 (au minimum 3 points pour DF)
- a < b (domaine valide)
- f(x) évaluable aux points discrétisés
- u_exact(x) évaluable (ou omis)

**Gestion d'erreurs :**
- Exceptions claires si configuration invalide
- Messages d'erreur informatifs

---

## 9. Objectifs Pédagogiques

Ce projet enseigne :
1. **Méthodes numériques :** différences finies, discrétisation, formulation matricielle
2. **Algèbre linéaire :** matrices, systèmes linéaires, solveurs directs
3. **Matrices creuses :** formats de stockage (CRS, CCS, JDS), efficacité
4. **Programmation Python :** numpy, scipy, modularité, docstrings
5. **Visualisation :** matplotlib, interprétation des résultats

---

## 10. Notes d'Implémentation

- La matrice A est construite dense (n typiquement 100-1000)
- Conversion en sparse après discrétisation
- Comparaison avec scipy pour validation
- Code clair et commenté (priorité pédagogique)
- Tests simples : vérifier que A*U ≈ F (résidu faible)

