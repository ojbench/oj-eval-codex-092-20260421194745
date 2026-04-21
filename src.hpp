#ifndef SRC_HPP
#define SRC_HPP

#include <vector>
#include <stdexcept>
#include "fraction.hpp"

// We ignore the provided matrix scaffold and implement directly.

class resistive_network {
private:
    int n; // number of nodes (interfaces)
    int m; // number of connections

    struct Edge { int u, v; fraction r; fraction g; };
    std::vector<Edge> edges; // 0-based indices

    // Build Laplacian matrix L (n x n) with fraction entries
    void build_laplacian(std::vector<std::vector<fraction>>& L) const {
        L.assign(n, std::vector<fraction>(n, fraction(0)));
        for (const auto &e : edges) {
            const fraction &g = e.g; // conductance
            L[e.u][e.u] = L[e.u][e.u] + g;
            L[e.v][e.v] = L[e.v][e.v] + g;
            L[e.u][e.v] = L[e.u][e.v] - g;
            L[e.v][e.u] = L[e.v][e.u] - g;
        }
    }

    static bool is_zero(const fraction &x) {
        // fraction equality to 0 handled by operator== with fraction(0)
        return x == fraction(0);
    }

    // Solve L_reduced * x = b for x, where L_reduced is L with row/col of ground removed
    // ground is the index of the grounded node (0-based)
    // Returns full vector U with U[ground] = 0 and others filled.
    static std::vector<fraction> solve_reduced(const std::vector<std::vector<fraction>>& L,
                                               int ground,
                                               const std::vector<fraction>& I) {
        int n = (int)L.size();
        int k = n - 1; // reduced size
        // Map original indices to reduced ones
        std::vector<int> idx; idx.reserve(k);
        for (int i = 0; i < n; ++i) if (i != ground) idx.push_back(i);

        // Build reduced matrix A and rhs b
        std::vector<std::vector<fraction>> A(k, std::vector<fraction>(k, fraction(0)));
        std::vector<fraction> b(k, fraction(0));
        for (int ri = 0; ri < k; ++ri) {
            int oi = idx[ri];
            for (int cj = 0; cj < k; ++cj) {
                int oj = idx[cj];
                A[ri][cj] = L[oi][oj];
            }
            b[ri] = I[oi];
        }

        // Gaussian elimination to RREF
        for (int col = 0, row = 0; col < k && row < k; ++col) {
            // Find a pivot in rows [row..k-1] with non-zero A[r][col]
            int piv = -1;
            for (int r = row; r < k; ++r) {
                if (!is_zero(A[r][col])) { piv = r; break; }
            }
            if (piv == -1) {
                // singular column; skip (shouldn't happen for connected Laplacian with ground)
                continue;
            }
            if (piv != row) {
                std::swap(A[piv], A[row]);
                std::swap(b[piv], b[row]);
            }
            // Normalize pivot row
            fraction pv = A[row][col];
            for (int c = col; c < k; ++c) A[row][c] = A[row][c] / pv;
            b[row] = b[row] / pv;

            // Eliminate other rows (above and below) to make column a unit vector
            for (int r = 0; r < k; ++r) {
                if (r == row) continue;
                fraction f = A[r][col];
                if (is_zero(f)) continue;
                for (int c = col; c < k; ++c) {
                    A[r][c] = A[r][c] - f * A[row][c];
                }
                b[r] = b[r] - f * b[row];
            }
            ++row;
        }

        // Now A should be close to identity on the span; use b as solution for corresponding variables.
        // Extract solution x; for safety, solve by back-substitution where diagonal expected 1 or 0.
        std::vector<fraction> x(k, fraction(0));
        for (int i = 0; i < k; ++i) x[i] = b[i];

        std::vector<fraction> U(n, fraction(0));
        U[ground] = fraction(0);
        for (int i = 0; i < k; ++i) U[idx[i]] = x[i];
        return U;
    }

public:
    // Constructor: build network with given nodes, edges and resistances.
    resistive_network(int interface_size_, int connection_size_, int from[], int to[], fraction resistance[]) {
        n = interface_size_;
        m = connection_size_;
        edges.clear(); edges.reserve(m);
        for (int i = 0; i < m; ++i) {
            int u = from[i] - 1;
            int v = to[i] - 1;
            fraction r = resistance[i];
            // Conductance g = 1 / r
            fraction g = fraction(1) / r;
            edges.push_back({u, v, r, g});
        }
    }

    ~resistive_network() = default;

    // Equivalent resistance between two nodes (1-based)
    fraction get_equivalent_resistance(int interface_id1, int interface_id2) {
        int a = interface_id1 - 1;
        int b = interface_id2 - 1;
        // Build Laplacian
        std::vector<std::vector<fraction>> L;
        build_laplacian(L);
        // Inject unit current: +1 at a, -1 at b
        std::vector<fraction> I(n, fraction(0));
        I[a] = I[a] + fraction(1);
        I[b] = I[b] - fraction(1);
        int ground = n - 1; // ground node voltage 0
        std::vector<fraction> U = solve_reduced(L, ground, I);
        // Equivalent resistance = voltage difference V[a] - V[b]
        return U[a] - U[b];
    }

    // Voltage at node id (1-based) with given injection currents and u_n = 0
    fraction get_voltage(int id, fraction current[]) {
        int query = id - 1;
        std::vector<std::vector<fraction>> L;
        build_laplacian(L);
        std::vector<fraction> I(n, fraction(0));
        for (int i = 0; i < n; ++i) I[i] = current[i];
        int ground = n - 1;
        std::vector<fraction> U = solve_reduced(L, ground, I);
        return U[query];
    }

    // Total power with given node voltages
    fraction get_power(fraction voltage[]) {
        // Sum over edges: (u_i - u_j)^2 / r = g * (u_i - u_j)^2
        fraction total(0);
        for (const auto &e : edges) {
            fraction du = voltage[e.u] - voltage[e.v];
            fraction term = e.g * (du * du);
            total = total + term;
        }
        return total;
    }
};

#endif // SRC_HPP

