import numpy as np

def generate_points(cols, rows, seed=42):
    np.random.seed(seed)
    pts = np.vstack([
        np.random.normal([2,3], 0.3, (300,2)),
        np.random.normal([5,1], 0.5, (400,2)),
        np.random.uniform([0,0], [cols,rows], (300,2))
    ])
    pts[:,0] = np.clip(pts[:,0], 0, cols - 1e-3)
    pts[:,1] = np.clip(pts[:,1], 0, rows - 1e-3)
    return pts

def initial_histogram(pts, cols, rows):
    counts, xe, ye = np.histogram2d(
        pts[:,0], pts[:,1], bins=[cols, rows]
    )
    return counts, xe, ye
