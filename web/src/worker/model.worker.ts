/**
 * The model runs here, off the main thread (D-12), so the UI stays
 * responsive during forward passes. Requests are handled one at a time;
 * generation streams its text back as 'token' events. Recorded activation
 * arrays are transferred, not copied.
 */
import { setBackend } from '../../../src/tensor/backend';
import { createWasmBackend, wasmSimdSupported } from '../../../src/tensor/wasm/backend';
import { ModelService, type WorkerMessage, type WorkerRequest } from './service';

/**
 * Matmuls on the WebAssembly SIMD kernels, about 20× the plain JavaScript
 * ones (issue 902). Lab records saved from here say so ('wasm-simd'), and
 * `pnpm exp rerun` uses the same kernels.
 */
export const NUMERICS = wasmSimdSupported() ? 'wasm-simd' : 'cpu';
if (NUMERICS === 'wasm-simd') setBackend(createWasmBackend());

interface WorkerScope {
  onmessage: ((event: MessageEvent<WorkerRequest>) => void) | null;
  postMessage(message: WorkerMessage, transfer?: Transferable[]): void;
}
const scope = self as unknown as WorkerScope;
const service = new ModelService(async (dataset, file) => {
  const response = await fetch(`/api/data/${dataset}/${file}`);
  if (!response.ok) throw new Error(`${dataset}/${file}: HTTP ${response.status}`);
  return response.arrayBuffer();
});

async function fetchFile(base: string, file: string, as: 'text' | 'bytes') {
  const response = await fetch(`/api/checkpoints/${base}/${file}`);
  if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
  return as === 'text' ? response.text() : response.arrayBuffer();
}

async function handle(
  request: WorkerRequest,
): Promise<{ result: unknown; transfer: Transferable[] }> {
  switch (request.method) {
    case 'load': {
      const [path] = request.args;
      const info = await service.load(path, (file, as) => fetchFile(path, file, as));
      return { result: { ...info, numerics: NUMERICS }, transfer: [] };
    }
    case 'tokenize':
      return { result: service.tokenize(...request.args), transfer: [] };
    case 'nextTokens':
      return { result: service.nextTokens(...request.args), transfer: [] };
    case 'generate': {
      const [prompt, options] = request.args;
      const result = service.generate(prompt, options, (token) =>
        scope.postMessage({ id: request.id, event: 'token', token }),
      );
      return { result, transfer: [] };
    }
    case 'embeddingPca': {
      const result = service.embeddingPca();
      return { result, transfer: [result.x.buffer, result.y.buffer] };
    }
    case 'conceptScore':
      return { result: service.conceptScore(...request.args), transfer: [] };
    case 'headSummaries':
      return { result: service.headSummaries(...request.args), transfer: [] };
    case 'ablationProbe':
      return { result: await service.ablationProbe(...request.args), transfer: [] };
    case 'steeringProbe':
      return { result: service.steeringProbe(...request.args), transfer: [] };
    case 'similarityProbe':
      return { result: await service.similarityProbe(...request.args), transfer: [] };
    case 'weightStats':
      return { result: service.weightStats(...request.args), transfer: [] };
    case 'record': {
      const result = service.record(...request.args);
      return { result, transfer: result.records.map((r) => r.data.buffer as ArrayBuffer) };
    }
  }
}

scope.onmessage = async (event) => {
  const request = event.data;
  try {
    const { result, transfer } = await handle(request);
    scope.postMessage({ id: request.id, ok: true, result }, transfer);
  } catch (e) {
    scope.postMessage({ id: request.id, ok: false, error: (e as Error).message });
  }
};
