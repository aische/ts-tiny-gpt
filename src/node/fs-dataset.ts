/**
 * Prepared datasets on disk (issue 501):
 *
 *   <dir>/train.bin       training token ids, uint16 little-endian
 *   <dir>/val.bin         validation token ids
 *   <dir>/tokenizer.json  the tokenizer that produced them
 *   <dir>/manifest.json   where everything came from (see DatasetManifest)
 *
 * The manifest contains no timestamps, so preparing the same input with the
 * same options gives byte-identical files; its SHA-256 identifies the dataset
 * in checkpoints and experiment records.
 */
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { join } from 'node:path';
import type { Tokenizer } from '../tokenizer/tokenizer';
import type { CleanOptions, PreparedDataset } from '../training/dataset';
import { writeFileAtomic } from './fs-io';
import { loadTokenizer, saveTokenizer } from './fs-tokenizer';

export interface DatasetManifest {
  version: 1;
  source: { file: string; sha256: string; bytes: number };
  cleaning: Required<CleanOptions> & { charsBefore: number; charsAfter: number };
  split: {
    mode: 'tail' | 'documents';
    valFraction: number;
    documentSeparator: string | null;
    trainDocuments: number;
    valDocuments: number;
  };
  tokenizer: { file: string; sha256: string; vocabSize: number; trainedOnTrainSplit: boolean };
  files: Record<'train' | 'val', { file: string; sha256: string; tokens: number; chars: number }>;
  /** How token ids are stored. */
  tokenFormat: 'uint16-le';
}

export const sha256 = (data: string | Uint8Array) =>
  createHash('sha256').update(data).digest('hex');

const asBytes = (ids: Uint16Array) => new Uint8Array(ids.buffer, ids.byteOffset, ids.byteLength);

/** Write a prepared dataset and its manifest. Returns the manifest and its hash. */
export async function writePreparedDataset(
  dir: string,
  prepared: PreparedDataset,
  inputs: {
    sourceFile: string;
    sourceBytes: Uint8Array;
    clean: Required<CleanOptions>;
    valFraction: number;
    documentSeparator: string | null;
    trainedTokenizer: boolean;
  },
): Promise<{ manifest: DatasetManifest; manifestHash: string }> {
  const tokPath = join(dir, 'tokenizer.json');
  await saveTokenizer(tokPath, prepared.tokenizer, {
    trainedOn: {
      file: `${inputs.sourceFile}#train`,
      sha256: sha256(prepared.trainText),
      bytes: new TextEncoder().encode(prepared.trainText).length,
    },
  });
  await writeFileAtomic(join(dir, 'train.bin'), asBytes(prepared.trainIds));
  await writeFileAtomic(join(dir, 'val.bin'), asBytes(prepared.valIds));

  const manifest: DatasetManifest = {
    version: 1,
    source: {
      file: inputs.sourceFile,
      sha256: sha256(inputs.sourceBytes),
      bytes: inputs.sourceBytes.length,
    },
    cleaning: {
      ...inputs.clean,
      charsBefore: prepared.info.charsBefore,
      charsAfter: prepared.info.charsAfter,
    },
    split: {
      mode: prepared.info.mode,
      valFraction: inputs.valFraction,
      documentSeparator: inputs.documentSeparator,
      trainDocuments: prepared.info.trainDocuments,
      valDocuments: prepared.info.valDocuments,
    },
    tokenizer: {
      file: 'tokenizer.json',
      sha256: sha256(await readFile(tokPath)),
      vocabSize: prepared.tokenizer.vocabSize,
      trainedOnTrainSplit: inputs.trainedTokenizer,
    },
    files: {
      train: {
        file: 'train.bin',
        sha256: sha256(asBytes(prepared.trainIds)),
        tokens: prepared.trainIds.length,
        chars: prepared.trainText.length,
      },
      val: {
        file: 'val.bin',
        sha256: sha256(asBytes(prepared.valIds)),
        tokens: prepared.valIds.length,
        chars: prepared.valText.length,
      },
    },
    tokenFormat: 'uint16-le',
  };
  const text = `${JSON.stringify(manifest, null, 2)}\n`;
  await writeFileAtomic(join(dir, 'manifest.json'), text);
  return { manifest, manifestHash: sha256(text) };
}

/** Token ids from a .bin file, without copying when the buffer is suitably aligned. */
export async function loadTokens(path: string): Promise<Uint16Array> {
  const buf = await readFile(path);
  if (buf.length % 2 !== 0)
    throw new Error(`${path}: odd byte length ${buf.length}, not uint16 data`);
  if (buf.byteOffset % 2 === 0) return new Uint16Array(buf.buffer, buf.byteOffset, buf.length / 2);
  return new Uint16Array(Uint8Array.from(buf).buffer);
}

export interface LoadedDataset {
  manifest: DatasetManifest;
  manifestHash: string;
  train: Uint16Array;
  val: Uint16Array;
  tokenizer: Tokenizer;
}

/** Load a prepared dataset, checking file hashes against the manifest. */
export async function loadDataset(dir: string): Promise<LoadedDataset> {
  const manifestText = await readFile(join(dir, 'manifest.json'), 'utf8');
  const manifest = JSON.parse(manifestText) as DatasetManifest;
  if (manifest.version !== 1 || manifest.tokenFormat !== 'uint16-le') {
    throw new Error(`${dir}: unsupported dataset manifest`);
  }
  const train = await loadTokens(join(dir, manifest.files.train.file));
  const val = await loadTokens(join(dir, manifest.files.val.file));
  for (const [name, ids] of [
    ['train', train],
    ['val', val],
  ] as const) {
    if (sha256(asBytes(ids)) !== manifest.files[name].sha256) {
      throw new Error(
        `${dir}: ${name}.bin doesn't match its hash in manifest.json (modified or truncated?)`,
      );
    }
  }
  const { tokenizer } = await loadTokenizer(join(dir, manifest.tokenizer.file));
  return { manifest, manifestHash: sha256(manifestText), train, val, tokenizer };
}
