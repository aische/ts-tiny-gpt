import { readFile } from 'node:fs/promises';
import { decodeSafetensors, encodeSafetensors, type Metadata } from '../io/safetensors';
import type { Tensor } from '../tensor/tensor';
import { writeFileAtomic } from './fs-io';

export async function saveSafetensors(
  path: string,
  tensors: Record<string, Tensor>,
  metadata?: Metadata,
): Promise<void> {
  await writeFileAtomic(path, encodeSafetensors(tensors, metadata));
}

export async function loadSafetensors(path: string) {
  return decodeSafetensors(await readFile(path));
}
