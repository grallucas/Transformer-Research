import numpy as np
import matplotlib.pyplot as plt

SHAPES = ["line", "triangle", "square", "circle", "spiral"]


def _rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    return points @ rot.T


def _inside(local, shape, size):
    x, y = local[:, 0], local[:, 1]

    if shape == "line":
        return x > size * 0.5

    if shape == "circle":
        return x**2 + y**2 < size**2

    if shape == "square":
        return (np.abs(x) < size) & (np.abs(y) < size)

    if shape == "triangle":
        inradius = size / 2
        normals = np.radians([30, 150, 270])
        inside = np.ones(len(local), dtype=bool)
        for angle in normals:
            inside &= x * np.cos(angle) + y * np.sin(angle) < inradius
        return inside

    if shape == "spiral":
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        turns = 3
        return np.sin(turns * r / size - theta) > 0

    raise ValueError(f"Unknown shape {shape!r}, expected one of {SHAPES}")


def generate_points(n_points=1000, shape="circle", size=None, rotation=None, std=1.0, seed=None):
    rng = np.random.default_rng(seed)

    points = rng.normal(0, std, size=(n_points, 2))

    if rotation is None:
        rotation = rng.uniform(0, 2 * np.pi)
    if size is None:
        size = rng.uniform(0.5, 2.0) * std

    local = _rotate(points, -rotation)
    labels = _inside(local, shape, size)

    return points, labels


def plot_points(points, labels, ax=None):
    if ax is None:
        _, ax = plt.subplots()

    ax.scatter(*points[labels].T, c="tab:blue", label="inside", s=10)
    ax.scatter(*points[~labels].T, c="tab:red", label="outside", s=10)
    ax.set_aspect("equal")
    ax.legend()

    # return ax
