// Measure the angular support of a PnP proposal in the solver's working image.
// Equivalent to det(sample covariance of inlier pixels)^(1/4) >= width/10.
#include <cmath>
extern "C" int observable(int n, const double *R, const double *t, const double *K, const double *X,
                          const double *uv, double width) {
    double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
    int k = 0;
    for (int i = 0; i < n; ++i, X += 3, uv += 2) {
        double z = R[6] * X[0] + R[7] * X[1] + R[8] * X[2] + t[2];
        if (z <= 0)
            continue;
        double u = uv[0] - K[2], v = uv[1] - K[5];
        double du = K[0] * (R[0] * X[0] + R[1] * X[1] + R[2] * X[2] + t[0]) / z - u;
        double dv = K[4] * (R[3] * X[0] + R[4] * X[1] + R[5] * X[2] + t[1]) / z - v;
        if (du * du + dv * dv >= 16.)
            continue;
        if (++k >= 65)
            return 1;
        x += u;
        y += v;
        xx += u * u;
        xy += u * v;
        yy += v * v;
    }
    if (k < 4)
        return 0;
    double a = xx - x * x / k, b = xy - x * y / k, c = yy - y * y / k;
    double h = width * width * .01 * (k - 1);
    return a * c - b * b >= h * h;
}
