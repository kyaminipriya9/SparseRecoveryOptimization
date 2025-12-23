import matplotlib.pyplot as plt

def plot_results(results):
    sparsities = sorted(set(r["sparsity"] for r in results))
    noises = sorted(set(r["noise"] for r in results))

    for k in sparsities:
        ls = [r["ls_error"] for r in results if r["sparsity"] == k]
        lasso = [r["lasso_error"] for r in results if r["sparsity"] == k]

        plt.figure()
        plt.plot(noises, ls, marker='o', label="Least Squares")
        plt.plot(noises, lasso, marker='s', label="LASSO")
        plt.xlabel("Noise Standard Deviation")
        plt.ylabel("Reconstruction Error")
        plt.title(f"Sparsity Level = {k}")
        plt.legend()
        plt.grid()
        plt.show()
