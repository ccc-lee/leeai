// leeai's Metal runner: runs a whole tape on the Apple GPU (see `Leeai.Metal`).
// Built by Leeai.Metal with the system clang:
//   /usr/bin/clang -O2 -fobjc-arc -isysroot $(xcrun --show-sdk-path) \
//     -framework Metal -framework Foundation leeai_metal.m -o leeai_metal
//
//   leeai_metal SRC.metal PLAN DATA [REPEAT]
//
// SRC.metal holds one kernel per node (written by Leeai.Metal.emit). PLAN is text, one item per line:
//   B id size          a float buffer of `size` elements
//   D id               buffer `id` starts with the next `size` values of DATA
//   K name n out a...  kernel `name` over `n` threads, writing buffer `out`, reading buffers `a...`
//                      (bound as buffer(0) = out, buffer(1..) = a...)
//   O id               print buffer `id`
// DATA is binary: little-endian doubles (stored as floats).
// Every printed element is the 64 bits of the float widened to double, as a signed decimal, one per line
// (Leeai reads them with `Mlir.bitsOf` and `Float.ofBits`). All kernels go into one command buffer;
// it runs REPEAT times (default 1). Timings go to stderr:
//   metal compile_ms C first_ms F avg_ms A kernels K
// (A: the mean over runs 2..REPEAT, or F when REPEAT is 1). Apple GPUs have no f64: buffers are f32.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

static double nowMs(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static void fail(NSString *msg) {
  fprintf(stderr, "leeai_metal: %s\n", msg.UTF8String);
  exit(1);
}

typedef struct { NSString *name; NSUInteger n; int out; NSMutableArray *args; } Kernel;

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 4) fail(@"usage: leeai_metal SRC.metal PLAN DATA [REPEAT]");
    int repeat = argc > 4 ? atoi(argv[4]) : 1;
    if (repeat < 1) repeat = 1;
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
    if (!src) fail([NSString stringWithFormat:@"cannot read %s", argv[1]]);
    NSString *plan = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&err];
    if (!plan) fail([NSString stringWithFormat:@"cannot read %s", argv[2]]);
    FILE *data = fopen(argv[3], "rb");
    if (!data) fail([NSString stringWithFormat:@"cannot read %s", argv[3]]);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) fail(@"no Metal device");
    id<MTLCommandQueue> queue = [dev newCommandQueue];

    double t0 = nowMs();
    MTLCompileOptions *opts = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!lib) fail([NSString stringWithFormat:@"compile error: %@", err]);

    NSMutableDictionary *bufs = [NSMutableDictionary dictionary];   // id -> MTLBuffer
    NSMutableDictionary *sizes = [NSMutableDictionary dictionary];  // id -> elements
    NSMutableArray *kernels = [NSMutableArray array];               // NSArray [pipeline, n, out, args...]
    NSMutableArray *outs = [NSMutableArray array];
    for (NSString *line in [plan componentsSeparatedByString:@"\n"]) {
      NSArray *w = [[line stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet]
                    componentsSeparatedByString:@" "];
      if (w.count == 0 || [w[0] length] == 0) continue;
      NSString *tag = w[0];
      if ([tag isEqualToString:@"B"]) {
        NSUInteger n = (NSUInteger)[w[2] longLongValue];
        id<MTLBuffer> b = [dev newBufferWithLength:(n ? n : 1) * sizeof(float) options:MTLResourceStorageModeShared];
        memset(b.contents, 0, (n ? n : 1) * sizeof(float));
        bufs[w[1]] = b;
        sizes[w[1]] = @(n);
      } else if ([tag isEqualToString:@"D"]) {
        id<MTLBuffer> b = bufs[w[1]];
        if (!b) fail([NSString stringWithFormat:@"D before B: %@", line]);
        NSUInteger n = [sizes[w[1]] unsignedIntegerValue];
        float *p = (float *)b.contents;
        double *tmp = malloc((n ? n : 1) * sizeof(double));
        if (fread(tmp, sizeof(double), n, data) != n) fail(@"data file too short");
        for (NSUInteger i = 0; i < n; i++) p[i] = (float)tmp[i];
        free(tmp);
      } else if ([tag isEqualToString:@"K"]) {
        id<MTLFunction> f = [lib newFunctionWithName:w[1]];
        if (!f) fail([NSString stringWithFormat:@"no kernel %@", w[1]]);
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&err];
        if (!ps) fail([NSString stringWithFormat:@"pipeline %@: %@", w[1], err]);
        NSMutableArray *k = [NSMutableArray arrayWithObject:ps];
        for (NSUInteger i = 2; i < w.count; i++) {
          if (i >= 3 && !bufs[w[i]]) fail([NSString stringWithFormat:@"unknown buffer in %@", line]);
          [k addObject:w[i]];
        }
        [kernels addObject:k];
      } else if ([tag isEqualToString:@"O"]) {
        if (!bufs[w[1]]) fail([NSString stringWithFormat:@"unknown buffer in %@", line]);
        [outs addObject:w[1]];
      } else {
        fail([NSString stringWithFormat:@"bad plan line: %@", line]);
      }
    }
    fclose(data);
    double compileMs = nowMs() - t0;

    double first = 0, total = 0;
    for (int r = 0; r < repeat; r++) {
      double t1 = nowMs();
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      for (NSArray *k in kernels) {
        id<MTLComputePipelineState> ps = k[0];
        NSUInteger n = (NSUInteger)[k[1] longLongValue];
        [enc setComputePipelineState:ps];
        for (NSUInteger i = 2; i < k.count; i++) [enc setBuffer:bufs[k[i]] offset:0 atIndex:i - 2];
        NSUInteger tg = ps.maxTotalThreadsPerThreadgroup;
        if (tg > 256) tg = 256;
        if (tg > n) tg = n ? n : 1;
        // a serial encoder (the default) runs each dispatch after the previous one has finished
        [enc dispatchThreads:MTLSizeMake(n ? n : 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
      }
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status == MTLCommandBufferStatusError) fail([NSString stringWithFormat:@"GPU error: %@", cb.error]);
      double dt = nowMs() - t1;
      if (r == 0) first = dt; else total += dt;
    }
    double avg = repeat > 1 ? total / (repeat - 1) : first;

    NSMutableString *outText = [NSMutableString string];
    for (NSString *o in outs) {
      id<MTLBuffer> b = bufs[o];
      NSUInteger n = [sizes[o] unsignedIntegerValue];
      const float *p = (const float *)b.contents;
      for (NSUInteger i = 0; i < n; i++) {
        double d = (double)p[i];
        int64_t bits;
        memcpy(&bits, &d, sizeof bits);
        [outText appendFormat:@"%lld\n", (long long)bits];
      }
    }
    fputs(outText.UTF8String, stdout);
    fprintf(stderr, "metal compile_ms %.3f first_ms %.3f avg_ms %.3f kernels %lu\n", compileMs, first, avg,
            (unsigned long)kernels.count);
  }
  return 0;
}
