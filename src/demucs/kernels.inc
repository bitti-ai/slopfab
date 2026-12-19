// Shared CUDA/GLSL kernel body. One group of 256 lanes handles a
// normalization region or softmax row. Other operations use one lane per item.
int i = group * 256 + lane;
if (p.op == DM_NORM || p.op == DM_SOFTMAX) {
  bool soft = p.op == DM_SOFTMAX;
  int n = soft ? p.t : p.u == 1 ? p.c : p.u == 2 ? p.c * p.t : p.count;
  if (group >= p.count / n) return;
  float scale = soft ? 1.0f / sqrt(float(p.c)) : 1.0f;
  float mean = 0.0f;
  for (int pass = 0; pass < 3; ++pass) {
    float sum = soft && pass == 0 ? -3.4e38f : 0.0f;
    for (int j = lane; j < n; j += 256) {
      int at = soft ? group * n + j : p.u == 1 ? j * p.t + group :
               p.u == 2 ? (j / p.t * p.f + group) * p.t + j % p.t : j;
      float v = X[at] * scale;
      if (pass == 0) sum = soft ? max(sum, v) : sum + v;
      else if (pass == 1) sum += soft ? DM_EXP(v - mean) : (v - mean) * (v - mean);
      else if (soft) D[at] = DM_EXP(v - mean) / scratch[0];
      else {
        int c = at / (p.f * p.t);
        D[at] = (v - mean) * (1.0f / sqrt(scratch[0] / float(n) + 1e-5f)) * Y[c] + Z[c];
      }
    }
    if (pass == 2) break;
    DM_SYNC();
    scratch[lane] = sum;
    DM_SYNC();
    for (int step = 128; step > 0; step /= 2) {
      if (lane < step)
        scratch[lane] = soft && pass == 0 ? max(scratch[lane], scratch[lane + step])
                                          : scratch[lane] + scratch[lane + step];
      DM_SYNC();
    }
    if (pass == 0) mean = soft ? scratch[0] : scratch[0] / float(n);
  }
  return;
}
if (i >= p.count) return;
if (p.op == DM_COLUMNS) {
  int tap = i / p.w, at = i % p.w + p.v;
  int a = (tap / p.kt) % p.kf, b = tap % p.kt, c = tap / (p.kt * p.kf);
  int f = at / p.u, t = at % p.u;
  if (p.transposeFlag != 0) {
    f = f + p.pf - a;
    t = t + p.pt - b;
    if (f < 0 || t < 0 || f % p.sf != 0 || t % p.st != 0) {
      D[i] = 0.0f;
      return;
    }
    f /= p.sf;
    t /= p.st;
  } else {
    f = f * p.sf + a - p.pf;
    t = t * p.st + b * p.dilation - p.pt;
  }
  D[i] = f >= 0 && f < p.f && t >= 0 && t < p.t ? X[(c * p.f + f) * p.t + t] : 0.0f;
  return;
}
int c = i / (p.f * p.t);
float v = X[i];
if (p.op == DM_GELU) D[i] = 0.5f * v * (1.0f + DM_ERF(v * 0.7071067811865475f));
else if (p.op == DM_GLU) D[i] = v / (1.0f + DM_EXP(-X[i + p.count]));
else if (p.op == DM_ADD) D[i] = v + Y[i];
else if (p.op == DM_RESIDUAL) D[i] = v + Y[i] * Z[c];
else if (p.op == DM_EMBED) D[i] = v + 2.0f * Y[(i / p.t % p.f) * p.c + c];
else if (p.op == DM_TOKENS) D[i] = X[(c * p.f + i % p.f) * p.t + (i / p.f) % p.t];
else if (p.op == DM_FREQ) D[i] = X[c * p.t + (i % (p.t / p.u)) * p.u + i / (p.t / p.u) % p.u];
else if (p.op == DM_BIAS) D[i] = v + Y[c + p.u];
