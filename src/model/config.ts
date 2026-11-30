/**
 * Model configuration and presets (spec §3.1; .notes/decisions.md D-10).
 */
import { MAX_VOCAB_SIZE } from '../tokenizer/vocab';

export interface ModelConfig {
  /** Number of token ids (256 bytes + merges + special tokens). */
  vocabSize: number;
  /** Maximum sequence length (positions in wpe). */
  nCtx: number;
  /** Width of the residual stream. */
  dModel: number;
  nHead: number;
  nLayer: number;
  /** Hidden width of each MLP (4·dModel in GPT-2). */
  dFF: number;
  /** LayerNorm epsilon. Default 1e-5. */
  lnEps?: number;
}

/** The spec's model: 4 layers, 4 heads of 32 dimensions, 8,000-token vocabulary (1,833,728 parameters). */
export const DEFAULT_CONFIG: ModelConfig = Object.freeze({
  vocabSize: 8000,
  nCtx: 128,
  dModel: 128,
  nHead: 4,
  nLayer: 4,
  dFF: 512,
});

/** A very small model for fast tests and gradient checks. */
export const TEST_TINY_CONFIG: ModelConfig = Object.freeze({
  vocabSize: 64,
  nCtx: 16,
  dModel: 16,
  nHead: 2,
  nLayer: 2,
  dFF: 64,
});

/** The same model with another vocabulary size (e.g. 4,000 for Tiny Shakespeare, D-11). */
export function withVocab(config: ModelConfig, vocabSize: number): ModelConfig {
  return { ...config, vocabSize };
}

/** Throw a clear error for an inconsistent configuration. */
export function validateConfig(config: ModelConfig): void {
  const { vocabSize, nCtx, dModel, nHead, nLayer, dFF, lnEps } = config;
  const positiveInts = { vocabSize, nCtx, dModel, nHead, nLayer, dFF };
  for (const [name, value] of Object.entries(positiveInts)) {
    if (!Number.isInteger(value) || value < 1) {
      throw new RangeError(`model config: ${name} must be a positive integer, got ${value}`);
    }
  }
  if (vocabSize > MAX_VOCAB_SIZE) {
    throw new RangeError(
      `model config: vocabSize ${vocabSize} exceeds ${MAX_VOCAB_SIZE} (token ids are stored as Uint16)`,
    );
  }
  if (dModel % nHead !== 0) {
    throw new RangeError(`model config: dModel ${dModel} is not divisible by nHead ${nHead}`);
  }
  if (lnEps !== undefined && !(lnEps > 0))
    throw new RangeError(`model config: lnEps must be > 0, got ${lnEps}`);
}

/** Parameter count from the config alone (D-10 breakdown); equals `new GPT(config).paramCount()`. */
export function countParams(config: ModelConfig): number {
  const { vocabSize: V, nCtx, dModel: d, nLayer: L, dFF: ff } = config;
  const perBlock = 4 * d + (3 * d * d + 3 * d) + (d * d + d) + (d * ff + ff) + (ff * d + d);
  return V * d + nCtx * d + L * perBlock + 2 * d;
}

export interface FlopEstimate {
  /** Forward FLOPs per token, by part. */
  perToken: { blocks: number; head: number; attention: number; total: number };
  /** Forward + backward FLOPs for one training step (≈ 3 × forward). */
  trainingStep: number;
}

/**
 * FLOPs of one training step on B sequences of T tokens (D-11). Counts
 * multiply-adds as 2 FLOPs and assumes backward costs twice the forward:
 *   block matmuls  2 · L · (4d² + 2·d·d_ff)   per token
 *   tied LM head   2 · d · V                   per token
 *   attention      4 · L · T · d               per token (q·kᵀ and P·v over the full T)
 * Small elementwise work (LayerNorm, GELU, softmax) is ignored.
 */
export function estimateFlops(config: ModelConfig, B: number, T: number): FlopEstimate {
  const { vocabSize: V, dModel: d, nLayer: L, dFF: ff } = config;
  const blocks = 2 * L * (4 * d * d + 2 * d * ff);
  const head = 2 * d * V;
  const attention = 4 * L * T * d;
  const total = blocks + head + attention;
  return { perToken: { blocks, head, attention, total }, trainingStep: 3 * total * B * T };
}

export interface MemoryEstimate {
  /** Bytes, assuming f32. */
  parameters: number;
  gradients: number;
  /** AdamW's two moment arrays. */
  optimizer: number;
  /** Activations kept for the backward pass (rough; issue 405 measures the real peak). */
  activations: number;
  total: number;
}

/**
 * Rough memory needed to train on B sequences of T tokens (f32). Activations
 * count the tensors each layer keeps for its backward pass, per token: about
 * 18·d values (LayerNorm outputs, q/k/v and their per-head copies, attention
 * output, residuals) + 2·d_ff (MLP before and after GELU) + H·T (attention
 * pattern); plus 2·V for logits and probabilities, and 3·d for embeddings.
 */
export function estimateMemory(config: ModelConfig, B: number, T: number): MemoryEstimate {
  const { vocabSize: V, dModel: d, nHead: H, nLayer: L, dFF: ff } = config;
  const bytes = 4;
  const parameters = countParams(config) * bytes;
  const perToken = L * (18 * d + 2 * ff + H * T) + 2 * V + 3 * d;
  const activations = perToken * B * T * bytes;
  const total = 4 * parameters + activations;
  return { parameters, gradients: parameters, optimizer: 2 * parameters, activations, total };
}
