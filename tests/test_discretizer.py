import numpy as np
from src.discretizer import Discretizer


def test_grid_generation():
    """Test that the grid is generated correctly."""
    disc = Discretizer(a=0.0, b=1.0, n=5, f_str="x**2", u_a=0.0, u_b=1.0)
    x = disc.get_grid()

    assert len(x) == 5
    expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    np.testing.assert_array_almost_equal(x, expected)

    h = x[1] - x[0]
    for i in range(len(x) - 1):
        assert np.isclose(x[i+1] - x[i], h)


def test_discretization_simple():
    """Test discretization with a simple case (f=1, constant)."""
    disc = Discretizer(a=0.0, b=1.0, n=5, f_str="1.0", u_a=0.0, u_b=0.0)
    A, F = disc.discretize()

    assert A.shape == (5, 5)
    assert F.shape == (5,)
    assert F[0] == 0.0
    assert F[4] == 0.0

    for i in range(5):
        for j in range(5):
            if abs(i - j) > 1:
                assert A[i, j] == 0.0

    np.testing.assert_array_almost_equal(A, A.T)


def test_discretization_with_quadratic():
    """Test with f(x) = x^2."""
    disc = Discretizer(a=0.0, b=1.0, n=11, f_str="x**2", u_a=0.0, u_b=0.0)
    A, F = disc.discretize()

    assert A.shape == (11, 11)
    assert F.shape == (11,)
    assert A[0, 0] == 1.0
    assert A[10, 10] == 1.0
    assert F[0] == 0.0
    assert F[10] == 0.0

    h = 1.0 / 10
    h_sq = h ** 2
    for i in range(1, 10):
        x_i = i * h
        expected_F_i = -h_sq * (x_i ** 2)
        assert np.isclose(F[i], expected_F_i)
