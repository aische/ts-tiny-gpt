/**
 * WebGPU matmul benchmark (issue 902): a tiled WGSL kernel on the shapes of
 * one training step, against our CPU and WebAssembly SIMD kernels in the same
 * browser. Dev only: open /bench-webgpu.html under `pnpm lab`.
 *
 * WebGPU is asynchronous (results come back through mapAsync), so it cannot
 * sit behind the synchronous Backend interface the autograd engine calls.
 * The page reports both the GPU time alone and the full round trip (upload,
 * compute, read back) that each synchronous call would have to pay.
 */
import { cpuBackend } from '../../../src/tensor/backend';
import { createWasmBackend } from '../../../src/tensor/wasm/backend';
import { Rng } from '../../../src/util/rng';

const CASES = [
  { label: 'MLP in', M: 2048, K: 128, N: 512, tb: false },
  { label: 'MLP out', M: 2048, K: 512, N: 128, tb: false },
  { label: 'LM head, logits = h·wteᵀ', M: 2048, K: 128, N: 8000, tb: true },
  { label: 'LM head, dh = dlogits·wte', M: 2048, K: 8000, N: 128, tb: false },
  { label: 'attention-sized', M: 128, K: 32, N: 128, tb: true },
];

/** 64 × 64 output tile per workgroup of 16 × 16 threads, 4 × 4 outputs per thread. */
const SHADER = /* wgsl */ `
struct Dims { M: u32, K: u32, N: u32, tb: u32 }
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
var<workgroup> tA: array<array<f32, 16>, 64>;
var<workgroup> tB: array<array<f32, 64>, 16>;

fn b(k: u32, n: u32) -> f32 {
  if (k >= d.K || n >= d.N) { return 0.0; }
  if (d.tb == 1u) { return B[n * d.K + k]; }
  return B[k * d.N + n];
}

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let row0 = wg.y * 64u;
  let col0 = wg.x * 64u;
  var acc: array<array<f32, 4>, 4>;
  let tid = lid.y * 16u + lid.x;
  for (var k0 = 0u; k0 < d.K; k0 += 16u) {
    // 256 threads load a 64 × 16 tile of A and a 16 × 64 tile of B (4 values each).
    for (var i = 0u; i < 4u; i++) {
      let e = tid * 4u + i;
      let r = e / 16u; let c = e % 16u;
      let gr = row0 + r; let gk = k0 + c;
      tA[r][c] = select(0.0, A[gr * d.K + gk], gr < d.M && gk < d.K);
      let br = e / 64u; let bc = e % 64u;
      tB[br][bc] = b(k0 + br, col0 + bc);
    }
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      for (var i = 0u; i < 4u; i++) {
        let a = tA[lid.y * 4u + i][k];
        for (var j = 0u; j < 4u; j++) { acc[i][j] += a * tB[k][lid.x * 4u + j]; }
      }
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) {
    for (var j = 0u; j < 4u; j++) {
      let r = row0 + lid.y * 4u + i; let c = col0 + lid.x * 4u + j;
      if (r < d.M && c < d.N) { C[r * d.N + c] = acc[i][j]; }
    }
  }
}`;

/** WebGPU flag values (from the spec; TypeScript's DOM library leaves these constants out). */
const Usage = { MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80 };
const MAP_READ_MODE = 0x1;

interface Row {
  label: string;
  shape: string;
  cpu: number;
  wasm: number;
  gpuOnly: number;
  roundTrip: number;
  deviation: number;
}

async function main() {
  const status = document.getElementById('status') as HTMLElement;
  const gpu = (navigator as unknown as { gpu?: GPU }).gpu;
  const adapter = await gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    status.textContent = 'WebGPU is not available in this browser.';
    (window as unknown as { benchResult: unknown }).benchResult = { error: 'no WebGPU' };
    return;
  }
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: SHADER });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  const wasm = createWasmBackend();
  const rng = new Rng('webgpu');
  const rows: Row[] = [];
  const gflops = (flops: number, ms: number) => flops / (ms / 1000) / 1e9;
  const time = async (fn: () => unknown | Promise<unknown>, iters: number) => {
    await fn();
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) await fn();
    return (performance.now() - t0) / iters;
  };

  for (const { label, M, K, N, tb } of CASES) {
    const a = Float32Array.from({ length: M * K }, () => rng.normal());
    const bData = Float32Array.from({ length: K * N }, () => rng.normal());
    const flops = 2 * M * K * N;
    const iters = flops > 1e9 ? 3 : 10;
    const ref = new Float32Array(M * N);
    const cpuFn = () => (tb ? cpuBackend.matmulABt : cpuBackend.matmul)(a, bData, ref, M, K, N);
    const cpuMs = await time(cpuFn, Math.min(iters, 2));
    const w = new Float32Array(M * N);
    const wasmMs = await time(
      () => (tb ? wasm.matmulABt : wasm.matmul)(a, bData, w, M, K, N),
      iters,
    );

    const buffer = (size: number, usage: number) => device.createBuffer({ size, usage });
    const S = Usage;
    const bufA = buffer(a.byteLength, S.STORAGE | S.COPY_DST);
    const bufB = buffer(bData.byteLength, S.STORAGE | S.COPY_DST);
    const bufC = buffer(M * N * 4, S.STORAGE | S.COPY_SRC);
    const read = buffer(M * N * 4, S.MAP_READ | S.COPY_DST);
    const dims = buffer(16, S.UNIFORM | S.COPY_DST);
    device.queue.writeBuffer(dims, 0, new Uint32Array([M, K, N, tb ? 1 : 0]));
    const bind = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [bufA, bufB, bufC, dims].map((buf, binding) => ({
        binding,
        resource: { buffer: buf },
      })),
    });
    const dispatch = (copyOut: boolean) => {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bind);
      pass.dispatchWorkgroups(Math.ceil(N / 64), Math.ceil(M / 64));
      pass.end();
      if (copyOut) enc.copyBufferToBuffer(bufC, 0, read, 0, M * N * 4);
      device.queue.submit([enc.finish()]);
    };
    device.queue.writeBuffer(bufA, 0, a);
    device.queue.writeBuffer(bufB, 0, bData);
    const gpuOnly = await time(async () => {
      dispatch(false);
      await device.queue.onSubmittedWorkDone();
    }, iters * 3);
    let out = new Float32Array(0);
    const roundTrip = await time(async () => {
      device.queue.writeBuffer(bufA, 0, a);
      device.queue.writeBuffer(bufB, 0, bData);
      dispatch(true);
      await read.mapAsync(MAP_READ_MODE);
      out = new Float32Array(read.getMappedRange().slice(0));
      read.unmap();
    }, iters);
    let dev = 0;
    let max = 0;
    for (let i = 0; i < ref.length; i++) {
      dev = Math.max(dev, Math.abs((out[i] as number) - (ref[i] as number)));
      max = Math.max(max, Math.abs(ref[i] as number));
    }
    rows.push({
      label,
      shape: `${M}×${K}×${N}`,
      cpu: gflops(flops, cpuMs),
      wasm: gflops(flops, wasmMs),
      gpuOnly: gflops(flops, gpuOnly),
      roundTrip: gflops(flops, roundTrip),
      deviation: dev / max,
    });
    for (const buf of [bufA, bufB, bufC, read, dims]) buf.destroy();
  }

  const table = document.getElementById('results') as HTMLTableElement;
  table.innerHTML = `<tr><th>case</th><th>M×K×N</th><th>cpu</th><th>wasm</th><th>WebGPU (GPU only)</th><th>WebGPU (round trip)</th><th>max rel. dev.</th></tr>${rows
    .map(
      (r) =>
        `<tr><td>${r.label}</td><td>${r.shape}</td><td>${r.cpu.toFixed(2)}</td><td>${r.wasm.toFixed(2)}</td><td>${r.gpuOnly.toFixed(1)}</td><td>${r.roundTrip.toFixed(1)}</td><td>${r.deviation.toExponential(2)}</td></tr>`,
    )
    .join('')}`;
  status.textContent = `GFLOP/s · adapter: ${JSON.stringify((adapter as unknown as { info?: object }).info ?? {})}`;
  (window as unknown as { benchResult: unknown }).benchResult = {
    adapter: (adapter as unknown as { info?: object }).info ?? null,
    rows,
  };
}

main().catch((e: Error) => {
  (document.getElementById('status') as HTMLElement).textContent = `error: ${e.message}`;
  (window as unknown as { benchResult: unknown }).benchResult = { error: e.message };
});
