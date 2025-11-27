
import numpy as np

def solve_best_fit_A(x_data, b_data):
    """
    Solve for the best-fit matrix A in the least-squares sense.

    Parameters:
        x_data (list of ndarray): List of n (2x1) vectors x.
        b_data (list of ndarray): List of n (2x1) vectors b.

    Returns:
        ndarray: Best-fit 2x2 matrix A.
    """
    # Stack x_data and b_data into matrices X and B
    X = np.hstack(x_data)  # 2xN matrix (each x vector is a column)
    B = np.hstack(b_data)  # 2xN matrix (each b vector is a column)

    # Compute the pseudoinverse of X
    X_pseudo = np.linalg.pinv(X)  # Pseudoinverse of X

    # Solve for A
    A = B @ X_pseudo

    return A

# Example usage
if __name__ == "__main__":
    # Generate example data
    n = 4 # Number of pairs (n > 3)

    # Randomly generate x_data (list of 2x1 vectors) and A_true (2x2 matrix)
    A_true = np.array([[0.99, -1.02], [0.67, 3]])  # True matrix A
    x_data = [np.random.rand(2, 1) for _ in range(n)]  # List of 2x1 x vectors
    b_data = [A_true @ x for x in x_data]  # Corresponding b vectors

    # Solve for A
    A_estimated = solve_best_fit_A(x_data, b_data)

    # Print results
    print("True A:\n", A_true)
    print("Estimated A:\n", A_estimated)
