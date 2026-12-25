#define TILE_ALPHA_CAP 0.99999f
#define TILE_C0 0.28209479177387814f
#define TILE_C1 0.4886025119029199f
#define TILE_C2 1.0925484305920792f
#define TILE_C2B 0.9461746957575601f
#define TILE_C2C -0.31539156525252005f
#define TILE_C2D 0.5462742152960396f
#define TILE_C3A 0.5900435899266435f
#define TILE_C3B 2.890611442640554f
#define TILE_C3C 0.4570457994644658f
#define TILE_C3D 0.3731763325901154f
#define TILE_C3E 1.445305721320277f

struct TileSplat {
    float mu_u, mu_v;
    float iA, iB, iC;
    float opa;
    float c0, c1, c2;
    int xmin, ymin, xmax, ymax;
    int g;
};

__device__ __forceinline__ float tile_warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void tile_mat3_mul(const float* A, const float* B, float* O) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            O[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                         + A[i * 3 + 1] * B[1 * 3 + j]
                         + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

__device__ __forceinline__ void tile_mat3_mul_bt(const float* A, const float* B, float* O) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            O[i * 3 + j] = A[i * 3 + 0] * B[j * 3 + 0]
                         + A[i * 3 + 1] * B[j * 3 + 1]
                         + A[i * 3 + 2] * B[j * 3 + 2];
        }
    }
}

__device__ __forceinline__ void tile_cov2d(
    const float* C, const float* R, float x, float y, float z,
    float fx, float fy, float* Bmat, float* M, float* cov)
{
    float RC[9];
    tile_mat3_mul(R, C, RC);
    tile_mat3_mul_bt(RC, R, M);

    float z2 = z * z;
    float B00 = fx / z;
    float B02 = -fx * x / z2;
    float B11 = fy / z;
    float B12 = -fy * y / z2;
    Bmat[0] = B00; Bmat[1] = 0.0f; Bmat[2] = B02;
    Bmat[3] = 0.0f; Bmat[4] = B11; Bmat[5] = B12;

    float bm00 = B00 * M[0] + B02 * M[6];
    float bm01 = B00 * M[1] + B02 * M[7];
    float bm02 = B00 * M[2] + B02 * M[8];
    float bm11 = B11 * M[4] + B12 * M[7];
    float bm12 = B11 * M[5] + B12 * M[8];

    cov[0] = bm00 * B00 + bm02 * B02;
    cov[1] = bm01 * B11 + bm02 * B12;
    cov[2] = bm11 * B11 + bm12 * B12;
}

__device__ __forceinline__ void tile_sh_basis(
    float x, float y, float z, int deg, float* b)
{
    b[0] = TILE_C0;
    if (deg >= 1) {
        b[1] = TILE_C1 * y;
        b[2] = TILE_C1 * z;
        b[3] = TILE_C1 * x;
    }
    if (deg >= 2) {
        b[4] = TILE_C2 * x * y;
        b[5] = TILE_C2 * y * z;
        b[6] = TILE_C2B * z * z + TILE_C2C;
        b[7] = TILE_C2 * x * z;
        b[8] = TILE_C2D * (x * x - y * y);
    }
    if (deg >= 3) {
        b[9] = TILE_C3A * y * (3.0f * x * x - y * y);
        b[10] = TILE_C3B * x * y * z;
        b[11] = TILE_C3C * y * (5.0f * z * z - 1.0f);
        b[12] = TILE_C3D * z * (5.0f * z * z - 3.0f);
        b[13] = TILE_C3C * x * (5.0f * z * z - 1.0f);
        b[14] = TILE_C3E * z * (x * x - y * y);
        b[15] = TILE_C3A * x * (x * x - 3.0f * y * y);
    }
}

__device__ __forceinline__ void tile_sh_basis_deriv(
    float x, float y, float z, int deg, float* b, float* db)
{
    b[0] = TILE_C0;
    db[0] = 0.0f; db[1] = 0.0f; db[2] = 0.0f;
    if (deg >= 1) {
        b[1] = TILE_C1 * y;
        db[3] = 0.0f; db[4] = TILE_C1; db[5] = 0.0f;
        b[2] = TILE_C1 * z;
        db[6] = 0.0f; db[7] = 0.0f; db[8] = TILE_C1;
        b[3] = TILE_C1 * x;
        db[9] = TILE_C1; db[10] = 0.0f; db[11] = 0.0f;
    }
    if (deg >= 2) {
        b[4] = TILE_C2 * x * y;
        db[12] = TILE_C2 * y; db[13] = TILE_C2 * x; db[14] = 0.0f;
        b[5] = TILE_C2 * y * z;
        db[15] = 0.0f; db[16] = TILE_C2 * z; db[17] = TILE_C2 * y;
        b[6] = TILE_C2B * z * z + TILE_C2C;
        db[18] = 0.0f; db[19] = 0.0f; db[20] = 2.0f * TILE_C2B * z;
        b[7] = TILE_C2 * x * z;
        db[21] = TILE_C2 * z; db[22] = 0.0f; db[23] = TILE_C2 * x;
        b[8] = TILE_C2D * (x * x - y * y);
        db[24] = 2.0f * TILE_C2D * x; db[25] = -2.0f * TILE_C2D * y; db[26] = 0.0f;
    }
    if (deg >= 3) {
        b[9] = TILE_C3A * y * (3.0f * x * x - y * y);
        db[27] = 6.0f * TILE_C3A * x * y;
        db[28] = 3.0f * TILE_C3A * (x * x - y * y);
        db[29] = 0.0f;
        b[10] = TILE_C3B * x * y * z;
        db[30] = TILE_C3B * y * z; db[31] = TILE_C3B * x * z; db[32] = TILE_C3B * x * y;
        b[11] = TILE_C3C * y * (5.0f * z * z - 1.0f);
        db[33] = 0.0f; db[34] = TILE_C3C * (5.0f * z * z - 1.0f); db[35] = 10.0f * TILE_C3C * y * z;
        b[12] = TILE_C3D * z * (5.0f * z * z - 3.0f);
        db[36] = 0.0f; db[37] = 0.0f; db[38] = TILE_C3D * (15.0f * z * z - 3.0f);
        b[13] = TILE_C3C * x * (5.0f * z * z - 1.0f);
        db[39] = TILE_C3C * (5.0f * z * z - 1.0f); db[40] = 0.0f; db[41] = 10.0f * TILE_C3C * x * z;
        b[14] = TILE_C3E * z * (x * x - y * y);
        db[42] = 2.0f * TILE_C3E * x * z; db[43] = -2.0f * TILE_C3E * y * z;
        db[44] = TILE_C3E * (x * x - y * y);
        b[15] = TILE_C3A * x * (x * x - 3.0f * y * y);
        db[45] = 3.0f * TILE_C3A * (x * x - y * y);
        db[46] = -6.0f * TILE_C3A * x * y;
        db[47] = 0.0f;
    }
}

extern "C" __global__ void tile_preprocess(
    const float* __restrict__ positions,
    const float* __restrict__ cov3d,
    const float* __restrict__ sh_coeffs,
    const float* __restrict__ view_matrix,
    const float* __restrict__ K,
    float* __restrict__ mu_u,
    float* __restrict__ mu_v,
    float* __restrict__ conic,
    float* __restrict__ color_out,
    int* __restrict__ bbox,
    int* __restrict__ flags,
    float* __restrict__ depth,
    int* __restrict__ tile_counts,
    int* __restrict__ total_valid,
    int N, int sh_count, int sh_degree,
    int H, int W, int tiles_x, int tiles_y, int radius_max,
    int view_cols, int K_cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    flags[i] = 0;

    float p0 = positions[3 * i + 0];
    float p1 = positions[3 * i + 1];
    float p2 = positions[3 * i + 2];

    float R00 = view_matrix[0 * view_cols + 0];
    float R01 = view_matrix[0 * view_cols + 1];
    float R02 = view_matrix[0 * view_cols + 2];
    float R10 = view_matrix[1 * view_cols + 0];
    float R11 = view_matrix[1 * view_cols + 1];
    float R12 = view_matrix[1 * view_cols + 2];
    float R20 = view_matrix[2 * view_cols + 0];
    float R21 = view_matrix[2 * view_cols + 1];
    float R22 = view_matrix[2 * view_cols + 2];
    float t0 = view_matrix[0 * view_cols + 3];
    float t1 = view_matrix[1 * view_cols + 3];
    float t2 = view_matrix[2 * view_cols + 3];
    float R[9] = {R00, R01, R02, R10, R11, R12, R20, R21, R22};

    float cp0 = R00 * p0 + R01 * p1 + R02 * p2 + t0;
    float cp1 = R10 * p0 + R11 * p1 + R12 * p2 + t1;
    float cp2 = R20 * p0 + R21 * p1 + R22 * p2 + t2;

    float fx = K[0];
    float cx = K[2];
    float fy = K[K_cols + 1];
    float cy = K[K_cols + 2];

    float zr = cp2;
    float z = zr > 0.01f ? zr : 0.01f;
    float u = fx * (cp0 / z) + cx;
    float v = fy * (cp1 / z) + cy;

    float C[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) C[k] = cov3d[9 * i + k];

    float Bmat[6];
    float M[9];
    float cov[3];
    tile_cov2d(C, R, cp0, cp1, z, fx, fy, Bmat, M, cov);
    float A = cov[0];
    float Bb = cov[1];
    float Cc = cov[2];

    float det = A * Cc - Bb * Bb;
    float trace = A + Cc;
    float disc = trace * trace - 4.0f * det;
    if (disc < 1e-8f) disc = 1e-8f;
    float sigma = sqrtf(0.5f * (trace + sqrtf(disc)) + 1e-6f);
    float rceil = ceilf(sigma * 3.0f);

    int rad = 0;
    if (rceil == rceil) {
        if (rceil > (float)radius_max) {
            rad = radius_max;
        } else if (rceil >= -2147483000.0f && rceil <= 2147483000.0f) {
            rad = (int)rceil;
        }
    }
    bool valid = (zr > 0.01f) && (rad > 0) && (rad < 1000);

    if (!valid) return;

    atomicAdd(total_valid, 1);
    flags[i] = 1;

    float ylo = v - (float)rad;
    if (ylo < 0.0f) ylo = 0.0f;
    float yhi = v + (float)rad + 1.0f;
    if (yhi > (float)H) yhi = (float)H;
    float xlo = u - (float)rad;
    if (xlo < 0.0f) xlo = 0.0f;
    float xhi = u + (float)rad + 1.0f;
    if (xhi > (float)W) xhi = (float)W;

    bool finite_bbox = (ylo == ylo) && (yhi == yhi) && (xlo == xlo) && (xhi == xhi)
                    && (ylo < 2147483000.0f) && (xlo < 2147483000.0f)
                    && (yhi > -2147483000.0f) && (xhi > -2147483000.0f);
    if (!finite_bbox) return;

    int y_min = (int)ylo;
    int y_max = (int)yhi;
    int x_min = (int)xlo;
    int x_max = (int)xhi;
    if (!(y_min < y_max && x_min < x_max)) return;

    flags[i] = 3;
    mu_u[i] = u;
    mu_v[i] = v;
    bbox[4 * i + 0] = x_min;
    bbox[4 * i + 1] = y_min;
    bbox[4 * i + 2] = x_max;
    bbox[4 * i + 3] = y_max;
    depth[i] = zr;

    float det_inv = 1.0f / (A * Cc - Bb * Bb + 1e-6f);
    conic[3 * i + 0] = det_inv * Cc;
    conic[3 * i + 1] = -det_inv * Bb;
    conic[3 * i + 2] = det_inv * A;

    // SH color
    float center0 = -(R00 * t0 + R10 * t1 + R20 * t2);
    float center1 = -(R01 * t0 + R11 * t1 + R21 * t2);
    float center2 = -(R02 * t0 + R12 * t1 + R22 * t2);
    float wx = p0 - center0;
    float wy = p1 - center1;
    float wz = p2 - center2;
    float nw = sqrtf(wx * wx + wy * wy + wz * wz);
    float den1 = nw > 1e-12f ? nw : 1e-12f;
    float d1x = wx / den1;
    float d1y = wy / den1;
    float d1z = wz / den1;
    float nd1 = sqrtf(d1x * d1x + d1y * d1y + d1z * d1z);
    float den2 = nd1 > 1e-12f ? nd1 : 1e-12f;
    float dx = d1x / den2;
    float dy = d1y / den2;
    float dz = d1z / den2;

    float basis[16];
    tile_sh_basis(dx, dy, dz, sh_degree, basis);
    int n_basis = (sh_degree + 1) * (sh_degree + 1);
    int sh_base = i * sh_count * 3;
    for (int c = 0; c < 3; ++c) {
        float acc = 0.0f;
        for (int m = 0; m < n_basis; ++m) {
            acc += basis[m] * sh_coeffs[sh_base + m * 3 + c];
        }
        float val = acc + 0.5f;
        if (val < 0.0f) val = 0.0f;
        if (val > 1.0f) val = 1.0f;
        color_out[3 * i + c] = val;
    }

    int tx0 = x_min >> 4;
    int tx1 = (x_max - 1) >> 4;
    int ty0 = y_min >> 4;
    int ty1 = (y_max - 1) >> 4;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            atomicAdd(&tile_counts[ty * tiles_x + tx], 1);
        }
    }
}

extern "C" __global__ void tile_fill(
    const int* __restrict__ bbox,
    const int* __restrict__ flags,
    const float* __restrict__ depth,
    const int* __restrict__ offsets,
    int* __restrict__ cursor,
    int* __restrict__ unsorted_idx,
    long long* __restrict__ keys,
    int N, int tiles_x)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if ((flags[i] & 3) != 3) return;

    int x_min = bbox[4 * i + 0];
    int y_min = bbox[4 * i + 1];
    int x_max = bbox[4 * i + 2];
    int y_max = bbox[4 * i + 3];
    int tx0 = x_min >> 4;
    int tx1 = (x_max - 1) >> 4;
    int ty0 = y_min >> 4;
    int ty1 = (y_max - 1) >> 4;
    unsigned int dbits = __float_as_uint(depth[i]);
    long long low = (long long)(unsigned long long)dbits;

    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            int t = ty * tiles_x + tx;
            int pos = offsets[t] + atomicAdd(&cursor[t], 1);
            keys[pos] = ((long long)t << 32) | low;
            unsorted_idx[pos] = i;
        }
    }
}

extern "C" __global__ void tile_render_fwd(
    const float* __restrict__ mu_u,
    const float* __restrict__ mu_v,
    const float* __restrict__ conic,
    const float* __restrict__ color,
    const float* __restrict__ opacities,
    const int* __restrict__ bbox,
    const int* __restrict__ offsets,
    const int* __restrict__ counts,
    const int* __restrict__ sorted_idx,
    const float* __restrict__ background,
    float* __restrict__ out_color,
    float* __restrict__ out_alpha,
    float* __restrict__ out_logT,
    int H, int W, int tiles_x, int tiles_y)
{
    __shared__ TileSplat sbatch[256];
    int tile = blockIdx.x;
    if (tile >= tiles_x * tiles_y) return;

    int tx = tile % tiles_x;
    int ty = tile / tiles_x;
    int tid = threadIdx.x;
    int lx = tid & 15;
    int ly = tid >> 4;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool in_img = (px < W) && (py < H);

    int start = offsets[tile];
    int n = counts[tile];
    float bg0 = background[0];
    float bg1 = background[1];
    float bg2 = background[2];
    float logT = 0.0f;
    float ar = 0.0f, ag = 0.0f, ab = 0.0f;

    for (int base = 0; base < n; base += 256) {
        int nb = n - base;
        if (nb > 256) nb = 256;
        if (tid < nb) {
            int g = sorted_idx[start + base + tid];
            TileSplat s;
            s.mu_u = mu_u[g];
            s.mu_v = mu_v[g];
            s.iA = conic[3 * g + 0];
            s.iB = conic[3 * g + 1];
            s.iC = conic[3 * g + 2];
            s.opa = opacities[g];
            s.c0 = color[3 * g + 0];
            s.c1 = color[3 * g + 1];
            s.c2 = color[3 * g + 2];
            s.xmin = bbox[4 * g + 0];
            s.ymin = bbox[4 * g + 1];
            s.xmax = bbox[4 * g + 2];
            s.ymax = bbox[4 * g + 3];
            s.g = g;
            sbatch[tid] = s;
        }
        __syncthreads();
        if (in_img) {
            for (int k = 0; k < nb; ++k) {
                TileSplat s = sbatch[k];
                if (px >= s.xmin && px < s.xmax && py >= s.ymin && py < s.ymax) {
                    float dx = (float)px - s.mu_u;
                    float dy = (float)py - s.mu_v;
                    float raw = -(s.iA * dx * dx + 2.0f * s.iB * dx * dy + s.iC * dy * dy) * 0.5f;
                    float e = raw > 0.0f ? 0.0f : raw;
                    float a = expf(e) * s.opa;
                    float a_safe = a < TILE_ALPHA_CAP ? a : TILE_ALPHA_CAP;
                    float T = expf(logT > -50.0f ? logT : -50.0f);
                    float w = a * T;
                    ar += w * s.c0;
                    ag += w * s.c1;
                    ab += w * s.c2;
                    logT += log1pf(-a_safe);
                }
            }
        }
        __syncthreads();
    }

    if (in_img) {
        int p = py * W + px;
        float alpha = 1.0f - expf(logT > -50.0f ? logT : -50.0f);
        float inv = 1.0f - alpha;
        out_color[3 * p + 0] = ar + bg0 * inv;
        out_color[3 * p + 1] = ag + bg1 * inv;
        out_color[3 * p + 2] = ab + bg2 * inv;
        out_alpha[p] = alpha;
        out_logT[p] = logT;
    }
}

extern "C" __global__ void tile_render_bwd(
    const float* __restrict__ mu_u,
    const float* __restrict__ mu_v,
    const float* __restrict__ conic,
    const float* __restrict__ color,
    const float* __restrict__ opacities,
    const int* __restrict__ bbox,
    const int* __restrict__ offsets,
    const int* __restrict__ counts,
    const int* __restrict__ sorted_idx,
    const float* __restrict__ background,
    const float* __restrict__ out_alpha,
    const float* __restrict__ out_logT,
    const float* __restrict__ grad_color,
    const float* __restrict__ grad_alpha,
    float* __restrict__ g_proj,
    float* __restrict__ g_background,
    int H, int W, int tiles_x, int tiles_y)
{
    __shared__ TileSplat sbatch[256];
    __shared__ float s_red[8][9];
    __shared__ float s_bg[8][3];

    int tile = blockIdx.x;
    if (tile >= tiles_x * tiles_y) return;

    int tx = tile % tiles_x;
    int ty = tile / tiles_x;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int lx = tid & 15;
    int ly = tid >> 4;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool in_img = (px < W) && (py < H);

    float bg0 = background[0];
    float bg1 = background[1];
    float bg2 = background[2];

    float gcr = 0.0f, gcg = 0.0f, gcb = 0.0f;
    float gA = 0.0f, gL_total = 0.0f, log_remaining = 0.0f;
    float bg_r = 0.0f, bg_g = 0.0f, bg_b = 0.0f;
    if (in_img) {
        int p = py * W + px;
        if (grad_color) {
            gcr = grad_color[3 * p + 0];
            gcg = grad_color[3 * p + 1];
            gcb = grad_color[3 * p + 2];
        }
        float ga = grad_alpha ? grad_alpha[p] : 0.0f;
        float L = out_logT[p];
        float Tfin = expf(L > -50.0f ? L : -50.0f);
        gA = ga - (gcr * bg0 + gcg * bg1 + gcb * bg2);
        gL_total = (L > -50.0f) ? (-gA * Tfin) : 0.0f;
        log_remaining = L;
        float inv_alpha = 1.0f - out_alpha[p];
        bg_r = gcr * inv_alpha;
        bg_g = gcg * inv_alpha;
        bg_b = gcb * inv_alpha;
    }

    float suffix = 0.0f;
    int start = offsets[tile];
    int n = counts[tile];
    int nb_batches = (n + 255) >> 8;
    for (int bb = nb_batches - 1; bb >= 0; --bb) {
        int base = bb * 256;
        int nb = n - base;
        if (nb > 256) nb = 256;
        if (tid < nb) {
            int g = sorted_idx[start + base + tid];
            TileSplat s;
            s.mu_u = mu_u[g];
            s.mu_v = mu_v[g];
            s.iA = conic[3 * g + 0];
            s.iB = conic[3 * g + 1];
            s.iC = conic[3 * g + 2];
            s.opa = opacities[g];
            s.c0 = color[3 * g + 0];
            s.c1 = color[3 * g + 1];
            s.c2 = color[3 * g + 2];
            s.xmin = bbox[4 * g + 0];
            s.ymin = bbox[4 * g + 1];
            s.xmax = bbox[4 * g + 2];
            s.ymax = bbox[4 * g + 3];
            s.g = g;
            sbatch[tid] = s;
        }
        __syncthreads();
        for (int k = nb - 1; k >= 0; --k) {
            TileSplat s = sbatch[k];
            float lmu = 0.0f, lmv = 0.0f;
            float liA = 0.0f, liB = 0.0f, liC = 0.0f;
            float lopa = 0.0f, lcr = 0.0f, lcg = 0.0f, lcb = 0.0f;
            if (in_img && px >= s.xmin && px < s.xmax && py >= s.ymin && py < s.ymax) {
                float dx = (float)px - s.mu_u;
                float dy = (float)py - s.mu_v;
                float raw = -(s.iA * dx * dx + 2.0f * s.iB * dx * dy + s.iC * dy * dy) * 0.5f;
                float e = raw > 0.0f ? 0.0f : raw;
                float ex = expf(e);
                float a = ex * s.opa;
                float a_safe = a < TILE_ALPHA_CAP ? a : TILE_ALPHA_CAP;
                float log_ta = log1pf(-a_safe);
                log_remaining -= log_ta;
                float S = log_remaining;
                float T = expf(S > -50.0f ? S : -50.0f);
                float w = a * T;
                float maskT = (S > -50.0f) ? 1.0f : 0.0f;
                float gw = gcr * s.c0 + gcg * s.c1 + gcb * s.c2;
                float g_logta = gL_total + suffix;
                float mask_a = (a < TILE_ALPHA_CAP) ? 1.0f : 0.0f;
                float g_a = gw * T + g_logta * (-1.0f / (1.0f - a_safe)) * mask_a;
                float g_raw = (raw < 0.0f) ? (g_a * a) : 0.0f;

                lmu = g_raw * (s.iA * dx + s.iB * dy);
                lmv = g_raw * (s.iB * dx + s.iC * dy);
                liA = g_raw * (-0.5f * dx * dx);
                liB = g_raw * (-dx * dy);
                liC = g_raw * (-0.5f * dy * dy);
                lopa = g_a * ex;
                lcr = w * gcr;
                lcg = w * gcg;
                lcb = w * gcb;
                suffix += gw * w * maskT;
            }

            float vals[9] = {lmu, lmv, liA, liB, liC, lopa, lcr, lcg, lcb};
#pragma unroll
            for (int j = 0; j < 9; ++j) vals[j] = tile_warp_sum(vals[j]);
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 9; ++j) s_red[warp][j] = vals[j];
            }
            __syncthreads();
            if (tid < 9) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += s_red[w][tid];
                atomicAdd(&g_proj[9 * s.g + tid], sum);
            }
            __syncthreads();
        }
    }

    bg_r = tile_warp_sum(bg_r);
    bg_g = tile_warp_sum(bg_g);
    bg_b = tile_warp_sum(bg_b);
    if (lane == 0) {
        s_bg[warp][0] = bg_r;
        s_bg[warp][1] = bg_g;
        s_bg[warp][2] = bg_b;
    }
    __syncthreads();
    if (tid == 0) {
        float sr = 0.0f, sg = 0.0f, sb = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sr += s_bg[w][0];
            sg += s_bg[w][1];
            sb += s_bg[w][2];
        }
        atomicAdd(&g_background[0], sr);
        atomicAdd(&g_background[1], sg);
        atomicAdd(&g_background[2], sb);
    }
}

extern "C" __global__ void tile_preprocess_bwd(
    const float* __restrict__ positions,
    const float* __restrict__ cov3d,
    const float* __restrict__ sh_coeffs,
    const float* __restrict__ view_matrix,
    const float* __restrict__ K,
    const float* __restrict__ g_proj,
    float* __restrict__ d_positions,
    float* __restrict__ d_cov3d,
    float* __restrict__ d_sh,
    float* __restrict__ d_opacities,
    float* __restrict__ d_view,
    float* __restrict__ d_K,
    int N, int sh_count, int sh_degree,
    int view_cols, int K_cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float* gpi = g_proj + 9 * i;
    float gmu = gpi[0], gmv = gpi[1];
    float giA = gpi[2], giB = gpi[3], giC = gpi[4];
    float gop = gpi[5];
    float gcr = gpi[6], gcg = gpi[7], gcb = gpi[8];
    if (gmu == 0.0f && gmv == 0.0f && giA == 0.0f && giB == 0.0f && giC == 0.0f
        && gop == 0.0f && gcr == 0.0f && gcg == 0.0f && gcb == 0.0f) {
        return;
    }

    float p0 = positions[3 * i + 0];
    float p1 = positions[3 * i + 1];
    float p2 = positions[3 * i + 2];
    float C[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) C[k] = cov3d[9 * i + k];

    float R00 = view_matrix[0 * view_cols + 0];
    float R01 = view_matrix[0 * view_cols + 1];
    float R02 = view_matrix[0 * view_cols + 2];
    float R10 = view_matrix[1 * view_cols + 0];
    float R11 = view_matrix[1 * view_cols + 1];
    float R12 = view_matrix[1 * view_cols + 2];
    float R20 = view_matrix[2 * view_cols + 0];
    float R21 = view_matrix[2 * view_cols + 1];
    float R22 = view_matrix[2 * view_cols + 2];
    float t0 = view_matrix[0 * view_cols + 3];
    float t1 = view_matrix[1 * view_cols + 3];
    float t2 = view_matrix[2 * view_cols + 3];
    float R[9] = {R00, R01, R02, R10, R11, R12, R20, R21, R22};
    float t[3] = {t0, t1, t2};

    float cp0 = R00 * p0 + R01 * p1 + R02 * p2 + t0;
    float cp1 = R10 * p0 + R11 * p1 + R12 * p2 + t1;
    float cp2 = R20 * p0 + R21 * p1 + R22 * p2 + t2;
    if (!(cp2 > 0.01f)) return;
    float z = cp2;

    float fx = K[0];
    float cx = K[2];
    float fy = K[K_cols + 1];
    float cy = K[K_cols + 2];

    float Bmat[6];
    float M[9];
    float cov[3];
    tile_cov2d(C, R, cp0, cp1, z, fx, fy, Bmat, M, cov);
    float A = cov[0];
    float Bb = cov[1];
    float Cc = cov[2];
    float di = 1.0f / (A * Cc - Bb * Bb + 1e-6f);

    float Ginv = giA * Cc - giB * Bb + giC * A;
    float ga = giC * di - Ginv * di * di * Cc;
    float gb = -giB * di + Ginv * di * di * 2.0f * Bb;
    float gc = giA * di - Ginv * di * di * A;

    // G2 = [[ga, gb], [0, gc]] -> (dA, dB, dC)
    float GB1[6]; // G2 * B
    GB1[0] = ga * Bmat[0] + gb * Bmat[3];
    GB1[1] = ga * Bmat[1] + gb * Bmat[4];
    GB1[2] = ga * Bmat[2] + gb * Bmat[5];
    GB1[3] = gc * Bmat[3];
    GB1[4] = gc * Bmat[4];
    GB1[5] = gc * Bmat[5];
    float GB2[6]; // G2^T * B
    GB2[0] = ga * Bmat[0];
    GB2[1] = ga * Bmat[1];
    GB2[2] = ga * Bmat[2];
    GB2[3] = gb * Bmat[0] + gc * Bmat[3];
    GB2[4] = gb * Bmat[1] + gc * Bmat[4];
    GB2[5] = gb * Bmat[2] + gc * Bmat[5];

    // gB = G2 * B * M^T + G2^T * B * M
    float gB[6];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#pragma unroll
        for (int k = 0; k < 3; ++k) {
            float t1v = 0.0f, t2v = 0.0f;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                t1v += GB1[p * 3 + j] * M[k * 3 + j];
                t2v += GB2[p * 3 + j] * M[j * 3 + k];
            }
            gB[p * 3 + k] = t1v + t2v;
        }
    }

    // gM = B^T * G2 * B = B^T * GB1
    float gM[9];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            gM[k * 3 + j] = Bmat[0 * 3 + k] * GB1[0 * 3 + j]
                          + Bmat[1 * 3 + k] * GB1[1 * 3 + j];
        }
    }

    // gC = R^T * gM * R
    float Rt[9] = {R00, R10, R20, R01, R11, R21, R02, R12, R22};
    float tmpM[9];
    tile_mat3_mul(Rt, gM, tmpM);
    float gC[9];
    tile_mat3_mul(tmpM, R, gC);
#pragma unroll
    for (int k = 0; k < 9; ++k) d_cov3d[9 * i + k] = gC[k];

    // gR = gM * R * C^T + gM^T * R * C
    float gMR[9];
    tile_mat3_mul(gM, R, gMR);
    float termA[9];
    tile_mat3_mul_bt(gMR, C, termA);
    float gMt[9] = {gM[0], gM[3], gM[6], gM[1], gM[4], gM[7], gM[2], gM[5], gM[8]};
    float gMtR[9];
    tile_mat3_mul(gMt, R, gMtR);
    float termB[9];
    tile_mat3_mul(gMtR, C, termB);
    float gR[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) gR[k] = termA[k] + termB[k];

    float gB00 = gB[0];
    float gB02 = gB[2];
    float gB11 = gB[4];
    float gB12 = gB[5];
    float z2 = z * z;
    float z3 = z2 * z;
    float g_fx = gB00 / z + gB02 * (-cp0 / z2);
    float g_fy = gB11 / z + gB12 * (-cp1 / z2);
    float g_x = gB02 * (-fx / z2);
    float g_y = gB12 * (-fy / z2);
    float g_z = gB00 * (-fx / z2) + gB02 * (2.0f * fx * cp0 / z3)
              + gB11 * (-fy / z2) + gB12 * (2.0f * fy * cp1 / z3);

    g_fx += gmu * (cp0 / z);
    g_fy += gmv * (cp1 / z);
    float g_cx = gmu;
    float g_cy = gmv;
    g_x += gmu * (fx / z);
    g_y += gmv * (fy / z);
    g_z += -gmu * fx * cp0 / z2 - gmv * fy * cp1 / z2;

    d_opacities[i] = gop;

    // SH backward
    float center0 = -(R00 * t0 + R10 * t1 + R20 * t2);
    float center1 = -(R01 * t0 + R11 * t1 + R21 * t2);
    float center2 = -(R02 * t0 + R12 * t1 + R22 * t2);
    float wx = p0 - center0;
    float wy = p1 - center1;
    float wz = p2 - center2;
    float nw = sqrtf(wx * wx + wy * wy + wz * wz);
    float den1 = nw > 1e-12f ? nw : 1e-12f;
    float d1x = wx / den1;
    float d1y = wy / den1;
    float d1z = wz / den1;
    float nd1 = sqrtf(d1x * d1x + d1y * d1y + d1z * d1z);
    float den2 = nd1 > 1e-12f ? nd1 : 1e-12f;
    float d2x = d1x / den2;
    float d2y = d1y / den2;
    float d2z = d1z / den2;

    int Msz = (sh_degree + 1) * (sh_degree + 1);
    int sh_base = i * sh_count * 3;
    float gd2x = 0.0f, gd2y = 0.0f, gd2z = 0.0f;

    if (sh_degree == 0) {
        float sh0 = sh_coeffs[sh_base + 0];
        float sh1 = sh_coeffs[sh_base + 1];
        float sh2 = sh_coeffs[sh_base + 2];
        float r0 = sh0 * TILE_C0 + 0.5f;
        float r1 = sh1 * TILE_C0 + 0.5f;
        float r2 = sh2 * TILE_C0 + 0.5f;
        float gu0 = (r0 > 0.0f && r0 < 1.0f) ? gcr : 0.0f;
        float gu1 = (r1 > 0.0f && r1 < 1.0f) ? gcg : 0.0f;
        float gu2 = (r2 > 0.0f && r2 < 1.0f) ? gcb : 0.0f;
        d_sh[sh_base + 0] = TILE_C0 * gu0;
        d_sh[sh_base + 1] = TILE_C0 * gu1;
        d_sh[sh_base + 2] = TILE_C0 * gu2;
    } else {
        float basis[16];
        float dbasis[48];
        tile_sh_basis_deriv(d2x, d2y, d2z, sh_degree, basis, dbasis);
        float g_un[3];
        float gcol[3] = {gcr, gcg, gcb};
        for (int c = 0; c < 3; ++c) {
            float acc = 0.0f;
            for (int m = 0; m < Msz; ++m) {
                acc += basis[m] * sh_coeffs[sh_base + m * 3 + c];
            }
            float uc = acc + 0.5f;
            g_un[c] = (uc > 0.0f && uc < 1.0f) ? gcol[c] : 0.0f;
        }
        for (int m = 0; m < Msz; ++m) {
            float s0 = sh_coeffs[sh_base + m * 3 + 0];
            float s1 = sh_coeffs[sh_base + m * 3 + 1];
            float s2 = sh_coeffs[sh_base + m * 3 + 2];
            d_sh[sh_base + m * 3 + 0] = basis[m] * g_un[0];
            d_sh[sh_base + m * 3 + 1] = basis[m] * g_un[1];
            d_sh[sh_base + m * 3 + 2] = basis[m] * g_un[2];
            float gb = g_un[0] * s0 + g_un[1] * s1 + g_un[2] * s2;
            gd2x += gb * dbasis[m * 3 + 0];
            gd2y += gb * dbasis[m * 3 + 1];
            gd2z += gb * dbasis[m * 3 + 2];
        }
    }

    float gd1x, gd1y, gd1z;
    if (nd1 > 1e-12f) {
        float dot = d2x * gd2x + d2y * gd2y + d2z * gd2z;
        gd1x = (gd2x - d2x * dot) / nd1;
        gd1y = (gd2y - d2y * dot) / nd1;
        gd1z = (gd2z - d2z * dot) / nd1;
    } else {
        gd1x = gd2x / 1e-12f;
        gd1y = gd2y / 1e-12f;
        gd1z = gd2z / 1e-12f;
    }
    float gwx, gwy, gwz;
    if (nw > 1e-12f) {
        float dot = d1x * gd1x + d1y * gd1y + d1z * gd1z;
        gwx = (gd1x - d1x * dot) / nw;
        gwy = (gd1y - d1y * dot) / nw;
        gwz = (gd1z - d1z * dot) / nw;
    } else {
        gwx = gd1x / 1e-12f;
        gwy = gd1y / 1e-12f;
        gwz = gd1z / 1e-12f;
    }
    float gc0 = -gwx, gc1 = -gwy, gc2 = -gwz;

    float gcp0 = g_x, gcp1 = g_y, gcp2 = g_z;
    float gcp[3] = {gcp0, gcp1, gcp2};
    float gw[3] = {gwx, gwy, gwz};
    float gcent[3] = {gc0, gc1, gc2};
    float gp[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        gp[j] = gcp[0] * R[0 * 3 + j] + gcp[1] * R[1 * 3 + j]
              + gcp[2] * R[2 * 3 + j] + gw[j];
        d_positions[3 * i + j] = gp[j];
    }

#pragma unroll
    for (int k = 0; k < 3; ++k) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            float val = gR[k * 3 + j] + gcp[k] * positions[3 * i + j] - t[k] * gcent[j];
            atomicAdd(&d_view[k * view_cols + j], val);
        }
        float tval = gcp[k] - (R[k * 3 + 0] * gcent[0]
                             + R[k * 3 + 1] * gcent[1]
                             + R[k * 3 + 2] * gcent[2]);
        atomicAdd(&d_view[k * view_cols + 3], tval);
    }

    atomicAdd(&d_K[0 * K_cols + 0], g_fx);
    atomicAdd(&d_K[1 * K_cols + 1], g_fy);
    atomicAdd(&d_K[0 * K_cols + 2], g_cx);
    atomicAdd(&d_K[1 * K_cols + 2], g_cy);
}
