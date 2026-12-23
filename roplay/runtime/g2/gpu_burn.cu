// Dummy GPU load for the G2 watchdog gate: keeps the Thor GPU busy with FMA kernels and
// periodic host<->device copies (copies exercise the interrupt path).
//   nvcc -O2 -o /tmp/gpu_burn gpu_burn.cu && /tmp/gpu_burn <seconds> [copy_mb]
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>

__global__ void burn(float *a, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  for (int k = 0; k < iters; ++k) x = fmaf(x, 1.0000001f, 0.0000001f);
  a[i] = x;
}

int main(int argc, char **argv) {
  double secs = argc > 1 ? atof(argv[1]) : 60.0;
  size_t copy_mb = argc > 2 ? atoi(argv[2]) : 64;
  const int n = 1 << 24;
  float *d, *dc, *h;
  cudaMalloc(&d, n * sizeof(float));
  cudaMemset(d, 0, n * sizeof(float));
  cudaMalloc(&dc, copy_mb << 20);
  cudaMallocHost(&h, copy_mb << 20);
  auto t0 = std::chrono::steady_clock::now();
  long launches = 0;
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) {
    burn<<<(n + 255) / 256, 256>>>(d, n, 2000);
    if (copy_mb) {
      cudaMemcpy(dc, h, copy_mb << 20, cudaMemcpyHostToDevice);
      cudaMemcpy(h, dc, copy_mb << 20, cudaMemcpyDeviceToHost);
    }
    cudaDeviceSynchronize();
    ++launches;
  }
  cudaError_t e = cudaGetLastError();
  printf("gpu_burn: %ld launches in %.1fs, %s\n", launches, secs, cudaGetErrorString(e));
  return e == cudaSuccess ? 0 : 1;
}
