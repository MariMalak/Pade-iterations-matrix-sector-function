# Pade-iterations-matrix-sector-function
Numerical experiments for Padé iterations for the (matrix) $p$-sector function.

This repository contains Python implementations and numerical experiments for the scalar and matrix $p$-sector functions. In particular, it focuses on their computation, the investigation of convergence regions and basins of attraction, and the analysis of convergence bounds.

The Python file `Scalar_PadeIter_Sectior.py` implements the scalar Padé iterations for computing the $p$-sector function. It also generates an $n\times n$ grid of equally spaced complex numbers in a specified square region of the complex plane. Each grid point is used as an initial value for the numerical experiments.For these initial values, the basins of attraction and the common convergence region 

$$
\mathbb{L}_{p}^{({Pade})}
=
\{z\in\mathbb{C}: |1-z^p|<1\}
$$

are computed and visualized. 

### Visualization of Basins of Attraction

This Python file contains also functions that generate three types of visualizations for different combinations of the Padé parameters $k=0,\ldots,K$ and $m=0,\ldots,M$:

1. **Basins of attraction:** Shows the basins of attraction of the $p$th roots of unity together with the common convergence region $\mathbb{L}_{p}^{(Pade)}$. Each color represents a different root. The plots are arranged in a grid, where the rows correspond to different values of $k$ and the columns to different values of $m$.

2. **Convergence speed:** Shows the basins of attraction, where the brightness of the colors represents the number of iterations required for convergence. Darker shades indicate that more iterations are needed.

3. **Iteration counts:** Shows the number of iterations required for convergence at each initial value. Different colors represent different iteration counts, which are indicated by a colorbar.

These visualizations allow us to compare the basins of attraction and investigate how the parameters $k$ and $m$ influence the convergence behavior and speed of the Padé iterations.

In the Python file `Scalar_PadeIterDual_Sectior.py`, the same numerical experiments and visualizations are performed for the dual Padé iterations for computing the scalar $p$-sector function.

### Convergence Bounds

The Python file `ConvBoundsTable.py` compares the actual error of each scalar Padé iteration with two theoretical error bounds. The results are presented in tables to investigate how well the bounds estimate the actual error.

### Matrix Sector Function

The Python files `Matrix_PadeIter_Sectior.py` and `Matrix_PadeIterDual_Sectior.py` implement the (dual) Padé iterations for computing the matrix $p$-sector function.

In these files, we generate matrices $A$ in real Schur form with eigenvalues lying in the convergence regions for the selected values of $k$ and $m$. We then apply the corresponding (dual) Padé matrix iterations to compute the matrix $p$-sector function.

Finally, tables containing several quantities are generated to assess the accuracy of the computed matrix $p$-sector function and the convergence behavior of the iterations.
