// leeai's MPS runtime: kernels that MLIR programs call (see `Leeai.Mlir`, target `mps`).
// Built by Leeai.Mlir with the system clang:
//   /usr/bin/clang -fobjc-arc -dynamiclib -isysroot $(xcrun --show-sdk-path) \
//     -framework Metal -framework MetalPerformanceShaders -framework Foundation leeai_mps.m -o libleeai_mps.dylib
// and loaded by mlir-runner with -shared-libs. Every entry point takes MLIR memref descriptors
// (`llvm.emit_c_interface`), copies its operands into shared Metal buffers, runs the kernel on the GPU and
// copies the result back. Apple GPUs have no f64: operands are f32.
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <stdint.h>
#include <string.h>

typedef struct { float *alloc; float *data; int64_t offset; int64_t sizes[2]; int64_t strides[2]; } Mem2;

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableDictionary *kernels;   // "m,k,n" -> MPSMatrixMultiplication
static NSMutableDictionary *buffers;   // byte length -> NSMutableArray of buffers, reused across calls
static int64_t calls;

static void setup(void) {
  if (dev) return;
  dev = MTLCreateSystemDefaultDevice();
  queue = [dev newCommandQueue];
  kernels = [NSMutableDictionary dictionary];
  buffers = [NSMutableDictionary dictionary];
}

// Buffer `slot` (0, 1, 2) of `len` bytes.
static id<MTLBuffer> buffer(NSUInteger len, int slot) {
  NSString *key = [NSString stringWithFormat:@"%lu.%d", (unsigned long)len, slot];
  id<MTLBuffer> b = buffers[key];
  if (!b) { b = [dev newBufferWithLength:len options:MTLResourceStorageModeShared]; buffers[key] = b; }
  return b;
}

static void pack(float *dst, const Mem2 *a) {
  int64_t r = a->sizes[0], c = a->sizes[1];
  const float *src = a->data + a->offset;
  if (a->strides[1] == 1 && a->strides[0] == c) { memcpy(dst, src, (size_t)(r * c) * sizeof(float)); return; }
  for (int64_t i = 0; i < r; i++)
    for (int64_t j = 0; j < c; j++) dst[i * c + j] = src[i * a->strides[0] + j * a->strides[1]];
}

static void unpack(const Mem2 *a, const float *src) {
  int64_t r = a->sizes[0], c = a->sizes[1];
  float *dst = a->data + a->offset;
  if (a->strides[1] == 1 && a->strides[0] == c) { memcpy(dst, src, (size_t)(r * c) * sizeof(float)); return; }
  for (int64_t i = 0; i < r; i++)
    for (int64_t j = 0; j < c; j++) dst[i * a->strides[0] + j * a->strides[1]] = src[i * c + j];
}

/// c (m × n) := a (m × k) · b (k × n) on the GPU.
void _mlir_ciface_leeai_mps_matmul(Mem2 *a, Mem2 *b, Mem2 *c) {
  @autoreleasepool {
    setup();
    calls++;
    NSUInteger m = (NSUInteger)a->sizes[0], k = (NSUInteger)a->sizes[1], n = (NSUInteger)b->sizes[1];
    id<MTLBuffer> A = buffer(m * k * 4, 0), B = buffer(k * n * 4, 1), C = buffer(m * n * 4, 2);
    pack(A.contents, a);
    pack(B.contents, b);
    NSString *key = [NSString stringWithFormat:@"%lu,%lu,%lu", (unsigned long)m, (unsigned long)k, (unsigned long)n];
    MPSMatrixMultiplication *mm = kernels[key];
    if (!mm) {
      mm = [[MPSMatrixMultiplication alloc] initWithDevice:dev transposeLeft:NO transposeRight:NO
            resultRows:m resultColumns:n interiorColumns:k alpha:1.0 beta:0.0];
      kernels[key] = mm;
    }
    MPSMatrixDescriptor *da = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:k rowBytes:k * 4 dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *db = [MPSMatrixDescriptor matrixDescriptorWithRows:k columns:n rowBytes:n * 4 dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *dc = [MPSMatrixDescriptor matrixDescriptorWithRows:m columns:n rowBytes:n * 4 dataType:MPSDataTypeFloat32];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    [mm encodeToCommandBuffer:cb
                   leftMatrix:[[MPSMatrix alloc] initWithBuffer:A descriptor:da]
                  rightMatrix:[[MPSMatrix alloc] initWithBuffer:B descriptor:db]
                 resultMatrix:[[MPSMatrix alloc] initWithBuffer:C descriptor:dc]];
    [cb commit];
    [cb waitUntilCompleted];
    unpack(c, C.contents);
  }
}

/// How many kernels ran on the GPU (printed by tests to show the GPU was used).
int64_t leeai_mps_calls(void) { return calls; }
