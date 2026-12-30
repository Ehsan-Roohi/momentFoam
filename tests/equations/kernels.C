// The R26 kernels (src/kernels26.H) for numbers read from the input; used by equations.py
//   kernels balances: state, phi, psi, Omega and their three gradients (4 x 54) -> transport parts of the balances of q, sigma, m, R, Delta
//   kernels closure Maxwell|Shakhov: state and its gradients (4 x 26)          -> phi, psi, Omega for mu = 1
//   kernels walls: state, phi, psi, Omega (54), wall temperature, accommodation, wall velocity (3)
//                  -> the odd moments in the frame n = z, a = x, b = y that satisfy the seventeen conditions with these even ones
//   kernels vacuum: rho, u, theta of a Maxwellian, unit vector n (8) -> 26 moments, phi, psi and Omega of its half with c.n > 0 (54)
//   kernels realizability: 26 moments -> least eigenvalue of the two matrices of src/realizability.H
#include <cstdio>
#include <cstring>
#include <vector>
#include "../../src/kernels26.H"
#include "../../src/realizability.H"
using namespace r26;

static bool read(double* x, int n) { for (int i = 0; i < n; ++i) if (std::scanf("%lf", x + i) != 1) return false; return true; }
static void write(const double* x, int n) { for (int i = 0; i < n; ++i) std::printf("%.17g ", x[i]); }
static Closure<double> higher(const double* x) { Closure<double> c; std::memcpy(c.f, x, 15*sizeof(double)); std::memcpy(c.y, x + 15, 10*sizeof(double)); std::memcpy(c.o, x + 25, 3*sizeof(double)); return c; }

static void balances()
{
    double x[4][54];
    while (read(x[0], 4*54))
    {
        double g3[78];
        for (int d = 0; d < 3; ++d) for (int v = 0; v < 26; ++v) g3[d*26 + v] = x[1 + d][v];
        const State<double> s = Vars<3>::state(x[0]);
        const Grad<double> g = r26::grad<3>(g3);
        State<double> o;
        relaxation(s, g, x[0] + 26, 1e300, Coefficients(), o);          // no collisions: 1/mu = 0
        // divergence of the fluxes, term by term: convection + the next higher moment
        State<double> e[3];
        for (int d = 0; d < 3; ++d) e[d] = Vars<3>::state(x[1 + d]);
        const double dv = g.u[0][0] + g.u[1][1] + g.u[2][2], dO = x[1][51] + x[2][52] + x[3][53];
        for (int i = 0; i < 3; ++i)
        {
            double a = o.q[i] + s.q[i]*dv + e[i].D/6.0;
            for (int k = 0; k < 3; ++k) a += 0.5*e[k].R[SY[i][k]];
            write(&a, 1);
        }
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
        {
            double a = o.s[SY[i][j]] + s.s[SY[i][j]]*dv;
            for (int k = 0; k < 3; ++k) a += e[k].m[SY3[i][j][k]];
            write(&a, 1);
        }
        for (int n = 0; n < 10; ++n)
        {
            double a = o.m[n] + s.m[n]*dv;
            for (int l = 0; l < 3; ++l) a += x[1 + l][26 + SY4[S3I[n]][S3J[n]][S3K[n]][l]];
            write(&a, 1);
        }
        for (int i = 0; i < 3; ++i) for (int j = i; j < 3; ++j)
        {
            double a = o.R[SY[i][j]] + s.R[SY[i][j]]*dv + 0.2*(x[1 + j][51 + i] + x[1 + i][51 + j]) - (i == j ? 2.0/15.0*dO : 0.0);
            for (int k = 0; k < 3; ++k) a += x[1 + k][41 + SY3[i][j][k]];
            write(&a, 1);
        }
        const double a = o.D + s.D*dv + dO;
        write(&a, 1);
        std::printf("\n");
    }
}

static void closures(bool shakhov)
{
    Coefficients k;
    if (shakhov) k.shakhov();
    double x[4*26];
    while (read(x, 4*26))
    {
        const Closure<double> c = closure(Vars<3>::state(x), r26::grad<3>(x + 26), 1.0, k);
        write(c.f, 15); write(c.y, 10); write(c.o, 3);
        std::printf("\n");
    }
}

static void walls()
{
    double x[59];
    const double n[3] = {0, 0, 1}, tg[2][3] = {{1, 0, 0}, {0, 1, 0}};
    while (read(x, 59))
    {
        State<double> s = Vars<3>::state(x);
        Closure<double> c = higher(x + 26);
        WallData w;
        w.Tw = x[54]; w.chi = x[55];
        for (int i = 0; i < 3; ++i) w.uw[i] = x[56 + i];
        s.u[2] = w.uw[2];
        const double h = std::sqrt(s.th);
        // the rows are "odd moment - what the even ones give", each odd moment scaled with theta: two passes, since the conditions
        // for the parts of phi along the wall contain no odd ones
        double r[17];
        for (int pass = 0; pass < 2; ++pass)
        {
            wallRows<3>(s, c, n, tg, w, s.th, r);
            // order of the rows: u_n, s_na, s_nb, q_n, m_nnn, m_naa, m_nab, y_nab, f_naab, (R_na, f_nnna) for a and b, f_naaa, y_nnn, y_naa, o_n
            s.s[SY[2][0]] -= r[1]; s.s[SY[2][1]] -= r[2]; s.q[2] -= r[3]*h;
            s.m[SY3[2][2][2]] -= r[4]*h; s.m[SY3[2][0][0]] -= r[5]*h; s.m[SY3[2][0][1]] -= r[6]*h; s.m[SY3[2][1][1]] = -s.m[SY3[2][2][2]] - s.m[SY3[2][0][0]];
            c.y[SY3[2][0][1]] -= r[7]*h*h*h;
            s.R[SY[2][0]] -= r[9]*h*h; s.R[SY[2][1]] -= r[11]*h*h;
            c.f[SY4[2][2][2][0]] -= r[10]*h*h; c.f[SY4[2][2][2][1]] -= r[12]*h*h;
            c.f[SY4[2][0][0][1]] -= r[8]*h*h; c.f[SY4[2][0][0][0]] -= r[13]*h*h;
            c.f[SY4[2][0][1][1]] = -c.f[SY4[2][2][2][0]] - c.f[SY4[2][0][0][0]];
            c.f[SY4[2][1][1][1]] = -c.f[SY4[2][2][2][1]] - c.f[SY4[2][0][0][1]];
            c.y[SY3[2][2][2]] -= r[14]*h*h*h; c.y[SY3[2][0][0]] -= r[15]*h*h*h; c.y[SY3[2][1][1]] = -c.y[SY3[2][2][2]] - c.y[SY3[2][0][0]];
            c.o[2] -= r[16]*h*h*h;
        }
        double o[26];
        Vars<3>::put(s, o);
        write(o, 26); write(c.f, 15); write(c.y, 10); write(c.o, 3);
        std::printf("\n");
    }
}

static void vacuum()
{
    double x[8];
    while (read(x, 8))
    {
        double y[54];
        std::memset(y, 0, sizeof y);
        for (int i = 0; i < 5; ++i) y[i] = x[i];
        const State<double> g = Vars<3>::state(y);
        Closure<double> c = higher(y + 26);
        State<double> s = r13::Outflow::state<double>(g, x + 5);
        addOutflow<double>(g, x + 5, &s, &c);
        Vars<3>::put(s, y);
        write(y, 26); write(c.f, 15); write(c.y, 10); write(c.o, 3);
        std::printf("\n");
    }
}

static void possible()
{
    double x[26];
    while (read(x, 26)) { const State<double> s = Vars<3>::state(x); std::printf("%.17g\n", r13::realizability(s.r, s.th, s.s, s.q, s.R, s.D)); }
}

int main(int argc, char** argv)
{
    if (argc > 1 && !std::strcmp(argv[1], "balances")) balances();
    else if (argc > 1 && !std::strcmp(argv[1], "closure")) closures(argc > 2 && !std::strcmp(argv[2], "Shakhov"));
    else if (argc > 1 && !std::strcmp(argv[1], "walls")) walls();
    else if (argc > 1 && !std::strcmp(argv[1], "vacuum")) vacuum();
    else if (argc > 1 && !std::strcmp(argv[1], "realizability")) possible();
    else return 1;
    return 0;
}
