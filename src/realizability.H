#ifndef REALIZABILITY_H
#define REALIZABILITY_H
// Can the moments of a state belong to molecules at all? For every distribution function f >= 0 and every polynomial P of the peculiar velocity
// the integral of P^2 f is positive. Two matrices follow for the moments of the equations of 13 and 26 moments, both the unit matrix in equilibrium:
//   K, polynomials 1, c_i and c^2 (without the part that belongs to 1):     [ (p I + sigma)/p    b ]      b = 2 q/(p sqrt(6 theta))
//                                                                           [        b       1 + Delta/(6 p theta) ]
//   W, polynomials c_i |c|:                                                 I + (7 theta sigma + R + Delta/3 I)/(5 p theta)
// The least eigenvalue of the two is 1 in equilibrium and falls with the distance from it. Below 0 no distribution function has these moments.
// The conditions are necessary ones: a value above 0 does not prove that there is such a distribution function.
#include <cmath>
#include "kernels.H"

namespace r13
{

// least eigenvalue of a symmetric matrix, by the rotations of Jacobi
template<int N> inline double leastEigenvalue(double (&a)[N][N])
{
    for (int sweep = 0; sweep < 30; ++sweep)
    {
        double off = 0, dia = 0;
        for (int i = 0; i < N; ++i) { dia += a[i][i]*a[i][i]; for (int j = i + 1; j < N; ++j) off += a[i][j]*a[i][j]; }
        if (!(off > 1e-30*(dia + off))) break;
        for (int p = 0; p < N; ++p) for (int q = p + 1; q < N; ++q)
        {
            if (a[p][q] == 0) continue;
            const double h = (a[q][q] - a[p][p])/(2*a[p][q]), t = (h < 0 ? -1.0 : 1.0)/(std::fabs(h) + std::sqrt(h*h + 1)), c = 1/std::sqrt(t*t + 1), s = t*c;
            for (int k = 0; k < N; ++k) { const double x = a[k][p], y = a[k][q]; a[k][p] = c*x - s*y; a[k][q] = s*x + c*y; }
            for (int k = 0; k < N; ++k) { const double x = a[p][k], y = a[q][k]; a[p][k] = c*x - s*y; a[q][k] = s*x + c*y; }
        }
    }
    double e = a[0][0];
    for (int i = 1; i < N; ++i) e = std::min(e, a[i][i]);
    return e;
}

// density, temperature, sigma and q of a state; R and Delta of the state (26 moments) or of its closure (13 moments)
inline double realizability(double r, double th, const double* s, const double* q, const double* R, double D)
{
    const double p = r*th, b = 2/(p*std::sqrt(6*th)), w = 1/(5*p*th);
    double K[4][4], W[3][3];
    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            K[i][j] = (i == j) + s[SY[i][j]]/p;
            W[i][j] = (i == j)*(1 + w*D/3) + w*(7*th*s[SY[i][j]] + R[SY[i][j]]);
        }
        K[i][3] = K[3][i] = b*q[i];
    }
    K[3][3] = 1 + D/(6*p*th);
    return std::min(leastEigenvalue(K), leastEigenvalue(W));
}

} // namespace r13

#endif
