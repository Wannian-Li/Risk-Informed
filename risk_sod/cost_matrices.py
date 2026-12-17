import torch

# IMO MSC.1/Circ.1519 (POLARIS), Annex Table 1.3, PC7 standard conditions
PC7_RIV = (3, 2, 2, 2, 1, 1, 0, -1, -2, -3, -3, -3)
# [OW, NYI, TFYI, MTFYI, MYI]
SOD_RIV = tuple(PC7_RIV[i] for i in (0, 1, 4, 7, 9))


def polaris_pc7_cost_matrix(riv=SOD_RIV):
    mat = [
        [2 * (pred - true) if j < i else j - i for j, pred in enumerate(riv)]
        for i, true in enumerate(riv)
    ]
    return torch.tensor(mat, dtype=torch.float32)


# Reference matrix C_ref (rows: true class, cols: predicted class)
NAVIGATION_COST_MATRIX = torch.tensor(
    [
        [0, 1, 2, 3, 4],
        [6, 0, 1, 2, 3],
        [9, 4, 0, 1, 2],
        [12, 6, 3, 0, 1],
        [16, 8, 4, 2, 0],
    ],
    dtype=torch.float32,
)

# Increasing-step matrix C_inv
COST_MATRIX_INVERTED = torch.tensor(
    [
        [0, 1, 2, 3, 4],
        [2, 0, 1, 2, 3],
        [6, 4, 0, 1, 2],
        [10, 8, 4, 0, 1],
        [16, 14, 10, 6, 0],
    ],
    dtype=torch.float32,
)

COST_MATRIX_POLARIS_PC7 = polaris_pc7_cost_matrix()

COST_MATRICES = {
    "current": NAVIGATION_COST_MATRIX,
    "inverted": COST_MATRIX_INVERTED,
    "polaris_pc7": COST_MATRIX_POLARIS_PC7,
}


def get_cost_matrix(name="current"):
    if name not in COST_MATRICES:
        raise ValueError(f"Unknown cost matrix: {name}")
    return COST_MATRICES[name].clone()
