/**
 * The safetensors file format (https://github.com/huggingface/safetensors),
 * implemented from its specification (.notes/decisions.md D-8):
 *
 *   8 bytes   N, the header size (unsigned 64-bit little-endian integer)
 *   N bytes   JSON header, padded with spaces:
 *               { "<name>": { "dtype": "F32", "shape": [2, 3], "data_offsets": [start, end] },
 *                 "__metadata__": { "<key>": "<string value>" } }
 *   rest      the tensors' raw little-endian bytes; offsets are relative to the start of this part
 *
 * It's simple, safe to load (no code execution, unlike Python pickles) and
 * readable from Python, so our weights can be compared with PyTorch (issue 404).
 *
 * Pure: works on ArrayBuffers, so the browser can load weights too.
 */
import { allocate, type DType, Tensor } from '../tensor/tensor';
import { checkShape, fmtShape, numel } from '../util/shape';

export type Metadata = Record<string, string>;

interface HeaderEntry {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

const DTYPES: Record<DType, { name: string; bytes: number }> = {
  f32: { name: 'F32', bytes: 4 },
  f64: { name: 'F64', bytes: 8 },
};
const FROM_NAME: Record<string, DType> = { F32: 'f32', F64: 'f64' };

// Typed arrays use the platform's byte order; the format is little-endian.
const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

export class SafetensorsError extends Error {
  override name = 'SafetensorsError';
}

/** Serialize named tensors (in the given order) and optional string metadata. */
export function encodeSafetensors(
  tensors: Record<string, Tensor>,
  metadata?: Metadata,
): Uint8Array {
  if (!LITTLE_ENDIAN)
    throw new SafetensorsError('safetensors: big-endian platforms are not supported');
  const header: Record<string, HeaderEntry | Metadata> = {};
  if (metadata && Object.keys(metadata).length > 0) header.__metadata__ = { ...metadata };

  let offset = 0;
  const entries = Object.entries(tensors);
  for (const [name, t] of entries) {
    if (name === '__metadata__')
      throw new SafetensorsError('safetensors: "__metadata__" is reserved');
    const size = t.numel * DTYPES[t.dtype].bytes;
    header[name] = {
      dtype: DTYPES[t.dtype].name,
      shape: [...t.shape],
      data_offsets: [offset, offset + size],
    };
    offset += size;
  }

  // Pad the header with spaces so the data starts at a multiple of 8 bytes.
  let json = new TextEncoder().encode(JSON.stringify(header));
  const padded = Math.ceil(json.length / 8) * 8;
  if (padded > json.length) {
    const withPadding = new Uint8Array(padded).fill(0x20);
    withPadding.set(json);
    json = withPadding;
  }

  const out = new Uint8Array(8 + json.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let position = 8 + json.length;
  for (const [, t] of entries) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), position);
    position += t.data.byteLength;
  }
  return out;
}

/** Parse a safetensors file. Tensors are copied out, so they don't keep the file buffer alive. */
export function decodeSafetensors(input: ArrayBuffer | Uint8Array): {
  tensors: Record<string, Tensor>;
  metadata: Metadata;
} {
  if (!LITTLE_ENDIAN)
    throw new SafetensorsError('safetensors: big-endian platforms are not supported');
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const fail = (msg: string): never => {
    throw new SafetensorsError(`Invalid safetensors file: ${msg}`);
  };
  if (bytes.length < 8) fail(`only ${bytes.length} bytes`);

  const headerSize = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  if (headerSize < 2 || 8 + headerSize > bytes.length)
    fail(`header size ${headerSize} doesn't fit in ${bytes.length} bytes`);
  let header: unknown;
  try {
    header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerSize)));
  } catch (e) {
    fail(`header is not valid JSON (${(e as Error).message})`);
  }
  if (typeof header !== 'object' || header === null || Array.isArray(header))
    fail('header is not a JSON object');

  const dataStart = 8 + headerSize;
  const dataLength = bytes.length - dataStart;
  const { __metadata__: rawMetadata = {}, ...entries } = header as Record<string, unknown>;
  if (
    typeof rawMetadata !== 'object' ||
    rawMetadata === null ||
    Object.values(rawMetadata).some((v) => typeof v !== 'string')
  ) {
    fail('"__metadata__" must map strings to strings');
  }

  const tensors: Record<string, Tensor> = {};
  const ranges: [number, number, string][] = [];
  for (const [name, value] of Object.entries(entries)) {
    const entry = value as Partial<HeaderEntry> | null;
    const dtype = FROM_NAME[entry?.dtype ?? ''];
    if (!dtype)
      fail(
        `tensor "${name}" has unsupported dtype ${JSON.stringify(entry?.dtype)} (supported: F32, F64)`,
      );
    const shape = entry?.shape;
    if (!Array.isArray(shape)) fail(`tensor "${name}" has no shape`);
    try {
      checkShape(shape as number[]);
    } catch {
      fail(`tensor "${name}" has invalid shape ${JSON.stringify(shape)}`);
    }
    const [start, end] = (entry?.data_offsets ?? []) as number[];
    if (
      !Number.isInteger(start) ||
      !Number.isInteger(end) ||
      (start as number) < 0 ||
      (end as number) > dataLength
    ) {
      fail(
        `tensor "${name}" has data offsets ${JSON.stringify(entry?.data_offsets)} outside the ${dataLength} data bytes`,
      );
    }
    const size = numel(shape as number[]) * DTYPES[dtype as DType].bytes;
    if ((end as number) - (start as number) !== size) {
      fail(
        `tensor "${name}" ${fmtShape(shape as number[])} needs ${size} bytes, offsets give ${(end as number) - (start as number)}`,
      );
    }
    // Copy into a fresh, correctly aligned array.
    const data = allocate(dtype as DType, numel(shape as number[]));
    new Uint8Array(data.buffer).set(
      bytes.subarray(dataStart + (start as number), dataStart + (end as number)),
    );
    tensors[name] = new Tensor(data, shape as number[]);
    ranges.push([start as number, end as number, name]);
  }

  // The data must be covered exactly: no overlaps, no gaps (the format forbids holes).
  ranges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let covered = 0;
  for (const [start, end, name] of ranges) {
    if (start !== covered)
      fail(`tensor "${name}" starts at byte ${start}, expected ${covered} (overlap or gap)`);
    covered = end;
  }
  if (covered !== dataLength) fail(`tensors cover ${covered} of ${dataLength} data bytes`);

  return { tensors, metadata: { ...(rawMetadata as Metadata) } };
}
