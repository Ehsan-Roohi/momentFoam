/*---------------------------------------------------------------------------*\
  momentFoam: eight numbers that go through the kernels together.

  Pack stands in for the scalar type T of the kernels and of Residual<DIM, T>. Every
  lane carries its own state, so one evaluation of the residual gives the residuals
  of eight states: the coloured finite-difference Jacobian (solver.H) perturbs
  another group of unknowns in every lane. The compiler maps the vector type onto
  what the processor has (two doubles at a time with SSE2, four with AVX2, eight
  with AVX-512).
\*---------------------------------------------------------------------------*/
#ifndef R13_PACK_H
#define R13_PACK_H

#include <cmath>

namespace r13
{

struct Pack
{
    enum { W = 8 };
    typedef double Vec __attribute__((vector_size(64), aligned(8)));     // no more alignment than std::vector gives
    Vec x;

    Pack() {}
    Pack(double a) : x{a, a, a, a, a, a, a, a} {}
    explicit Pack(const Vec& a) : x(a) {}
    double operator[](int i) const { return x[i]; }
    void set(int i, double a) { x[i] = a; }
    Pack& operator+=(const Pack& b) { x += b.x; return *this; }
    Pack& operator-=(const Pack& b) { x -= b.x; return *this; }
    Pack& operator*=(const Pack& b) { x *= b.x; return *this; }
    Pack& operator/=(const Pack& b) { x /= b.x; return *this; }
};

inline Pack operator-(const Pack& a) { return Pack(Pack::Vec(-a.x)); }
inline Pack operator+(const Pack& a) { return a; }
inline Pack operator+(const Pack& a, const Pack& b) { return Pack(Pack::Vec(a.x + b.x)); }
inline Pack operator-(const Pack& a, const Pack& b) { return Pack(Pack::Vec(a.x - b.x)); }
inline Pack operator*(const Pack& a, const Pack& b) { return Pack(Pack::Vec(a.x*b.x)); }
inline Pack operator/(const Pack& a, const Pack& b) { return Pack(Pack::Vec(a.x/b.x)); }
inline Pack operator+(const Pack& a, double b) { return Pack(Pack::Vec(a.x + b)); }
inline Pack operator-(const Pack& a, double b) { return Pack(Pack::Vec(a.x - b)); }
inline Pack operator*(const Pack& a, double b) { return Pack(Pack::Vec(a.x*b)); }
inline Pack operator/(const Pack& a, double b) { return Pack(Pack::Vec(a.x/b)); }
inline Pack operator+(double a, const Pack& b) { return Pack(Pack::Vec(a + b.x)); }
inline Pack operator-(double a, const Pack& b) { return Pack(Pack::Vec(a - b.x)); }
inline Pack operator*(double a, const Pack& b) { return Pack(Pack::Vec(a*b.x)); }
inline Pack operator/(double a, const Pack& b) { return Pack(Pack::Vec(a/b.x)); }
inline Pack sqrt(const Pack& a) { Pack r; for (int i = 0; i < Pack::W; ++i) r.x[i] = std::sqrt(a.x[i]); return r; }
inline Pack exp(const Pack& a) { Pack r; for (int i = 0; i < Pack::W; ++i) r.x[i] = std::exp(a.x[i]); return r; }
inline Pack pow(const Pack& a, double e) { Pack r; for (int i = 0; i < Pack::W; ++i) r.x[i] = std::pow(a.x[i], e); return r; }

// density and temperature: every lane positive and finite. Finite first: the comparison of something that is no number is an invalid operation
inline bool allPositive(double a) { return std::isfinite(a) && a > 0.0; }
inline bool allPositive(const Pack& a)
{
    bool ok = true;
    for (int i = 0; i < Pack::W; ++i) ok = ok && std::isfinite(a.x[i]) && a.x[i] > 0.0;
    return ok;
}

} // namespace r13

#endif
