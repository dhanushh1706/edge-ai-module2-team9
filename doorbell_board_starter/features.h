// features.h -- Optimized feature pipeline for Module 2 "The Doorbell's Ears"
// Team 9: OPTIMA
// Pipeline: frame -> Hann (symmetric) -> zero-pad to nfft -> radix-2 FFT -> |X[k]|^2 / nfft
//   -> sparse HTK mel triangles (20 Hz .. fs/2) -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
// Optimization: precomputed bit-reversal + twiddle tables in begin() (zero cosf/sinf in compute())
//   and non-zero mel bin spans [kStart[m], kEnd[m]).
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    window = alloc(c.win); re = alloc(c.nfft); im = alloc(c.nfft); pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb); melv = alloc(c.mels);
    twCos = alloc(c.nfft / 2); twSin = alloc(c.nfft / 2);
    bitrev = (int *)malloc(sizeof(int) * c.nfft);
    kStart = (int *)malloc(sizeof(int) * c.mels);
    kEnd = (int *)malloc(sizeof(int) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !re || !im || !pw || !melw || !melv || !twCos || !twSin ||
        !bitrev || !kStart || !kEnd || (c.mfcc && !dct)) { end(); return false; }

    for (int n = 0; n < c.win; n++) window[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (c.win - 1));

    // Precompute bit-reversal indices and radix-2 twiddle factors once
    int bits = 0;
    while ((1 << bits) < c.nfft) bits++;
    for (int i = 0; i < c.nfft; i++) {
      int r = 0;
      for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= (1 << (bits - 1 - b));
      bitrev[i] = r;
    }
    for (int k = 0; k < c.nfft / 2; k++) {
      double a = 2.0 * M_PI * k / c.nfft;
      twCos[k] = (float)cos(a);
      twSin[k] = (float)(-sin(a));
    }

    // HTK mel filterbank + active non-zero bin span per band
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    for (int m = 0; m < c.mels; m++) {
      int ks = nb, ke = 0;
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft, lo = edge[m], ce = edge[m + 1], hi = edge[m + 2], w = 0;
        if (f > lo && f <= ce) w = (f - lo) / (ce - lo);
        else if (f > ce && f < hi) w = (hi - f) / (hi - ce);
        melw[(size_t)m * nb + k] = (float)w;
        if (w > 0.0) {
          if (k < ks) ks = k;
          ke = k + 1;
        }
      }
      kStart[m] = ks;
      kEnd[m] = ke;
    }
    free(edge);
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    for (int n = 0; n < c.win; n++) {
      int r = bitrev[n];
      re[r] = frame[n] * window[n];
      im[r] = 0.0f;
    }
    for (int n = c.win; n < c.nfft; n++) {
      int r = bitrev[n];
      re[r] = 0.0f;
      im[r] = 0.0f;
    }

    fftRadix2();

    const float invN = 1.0f / c.nfft;
    for (int k = 0; k < nb; k++) pw[k] = (re[k] * re[k] + im[k] * im[k]) * invN;

    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb;
      float s = 0.0f;
      int ks = kStart[m], ke = kEnd[m];
      for (int k = ks; k < ke; k++) s += w[k] * pw[k];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels;
      float s = 0.0f;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &re, &im, &pw, &melw, &melv, &dct, &twCos, &twSin};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(bitrev); bitrev = nullptr;
    free(kStart); kStart = nullptr;
    free(kEnd); kEnd = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0;
  float *window = nullptr, *re = nullptr, *im = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *twCos = nullptr, *twSin = nullptr;
  int *bitrev = nullptr, *kStart = nullptr, *kEnd = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }

  void fftRadix2() {
    for (int len = 2, step = c.nfft >> 1; len <= c.nfft; len <<= 1, step >>= 1) {
      int half = len >> 1;
      for (int i = 0; i < c.nfft; i += len) {
        int tw = 0;
        for (int j = 0; j < half; j++, tw += step) {
          int u = i + j;
          int v = u + half;
          float wr = twCos[tw], wi = twSin[tw];
          float vr = re[v], vi = im[v];
          float tr = wr * vr - wi * vi;
          float ti = wr * vi + wi * vr;
          float ur = re[u], ui = im[u];
          re[u] = ur + tr; im[u] = ui + ti;
          re[v] = ur - tr; im[v] = ui - ti;
        }
      }
    }
  }
};
