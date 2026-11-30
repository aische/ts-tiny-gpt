/**
 * Hooks: named points inside the model where activations can be observed or
 * replaced (.notes/decisions.md D-6). Recording (issue 701), ablation (802)
 * and steering (803) are all built on this one mechanism.
 *
 * Model code passes each interesting intermediate through a hook site:
 *
 *   q = this.hook('hook_q', q)      // site name "blocks.0.attn.hook_q"
 *
 * A hook is a function (activation, context) => replacement | undefined:
 *   - return nothing to only look (recording);
 *   - return a tensor of the same shape and dtype to replace the activation
 *     for everything downstream (ablation, steering, patching).
 *
 * Gradients: a replacement computed from the activation with ops, e.g.
 * `add(act, direction)`, stays in the graph, so gradients flow through it.
 * A replacement built from scratch (e.g. `zeros(...)`) has no graph, so no
 * gradient flows back through that site to anything before it.
 */
import type { Tensor } from '../tensor/tensor';
import { fmtShape, shapeEq } from '../util/shape';

export interface HookContext {
  /** Full site name, e.g. "blocks.2.mlp.hook_post". */
  name: string;
  /** Transformer layer index, when the site belongs to a layer. */
  layer?: number;
}

export type Hook = (activation: Tensor, ctx: HookContext) => Tensor | undefined;

/** Which sites a hook applies to: an exact name, a regular expression, or a predicate. */
export type SiteMatcher = string | RegExp | ((name: string) => boolean);

interface Entry {
  matches: (name: string) => boolean;
  hook: Hook;
}

function toPredicate(matcher: SiteMatcher): (name: string) => boolean {
  if (typeof matcher === 'string') return (name) => name === matcher;
  if (matcher instanceof RegExp) return (name) => matcher.test(name);
  return matcher;
}

export class HookManager {
  private entries: Entry[] = [];

  /** Register a hook. Returns a function that removes it again. */
  add(matcher: SiteMatcher, hook: Hook): () => void {
    const entry = { matches: toPredicate(matcher), hook };
    this.entries.push(entry);
    return () => {
      this.entries = this.entries.filter((e) => e !== entry);
    };
  }

  /** Remove all hooks. */
  clear(): void {
    this.entries = [];
  }

  /** Number of registered hooks. */
  get size(): number {
    return this.entries.length;
  }

  /** Whether any registered hook applies to the site `name`. */
  has(name: string): boolean {
    return this.entries.some((e) => e.matches(name));
  }

  /**
   * Run the hooks that match `ctx.name`, in registration order. Each sees the
   * activation as left by the previous one. With no hooks registered at all,
   * this returns immediately.
   */
  run(activation: Tensor, ctx: HookContext): Tensor {
    if (this.entries.length === 0) return activation;
    let current = activation;
    for (const { matches, hook } of this.entries) {
      if (!matches(ctx.name)) continue;
      const replacement = hook(current, ctx);
      if (!replacement) continue;
      if (replacement.dtype !== current.dtype || !shapeEq(replacement.shape, current.shape)) {
        throw new Error(
          `Hook at "${ctx.name}" returned ${replacement.dtype} ${fmtShape(replacement.shape)}; ` +
            `it must keep ${current.dtype} ${fmtShape(current.shape)}`,
        );
      }
      current = replacement;
    }
    return current;
  }

  /**
   * Run `fn` with extra hooks that are removed afterwards, even if `fn` throws.
   *
   *   const logits = model.hooks.scoped([['blocks.0.mlp.hook_post', zeroNeuron7]], () => model.forward(ids));
   */
  scoped<T>(hooks: readonly (readonly [SiteMatcher, Hook])[], fn: () => T): T {
    const removers = hooks.map(([matcher, hook]) => this.add(matcher, hook));
    try {
      return fn();
    } finally {
      for (const remove of removers) remove();
    }
  }
}

export interface HookPoint {
  name: string;
  shape: readonly number[];
  layer?: number;
}

/**
 * Every hook site that a forward pass goes through, in order, with the shape
 * of its activation. `run` performs the forward pass (any input works). UIs
 * use this to list the available sites.
 */
export function listHookPoints(hooks: HookManager, run: () => void): HookPoint[] {
  const points: HookPoint[] = [];
  hooks.scoped(
    [
      [
        () => true,
        (act, ctx) => {
          points.push({
            name: ctx.name,
            shape: act.shape,
            ...(ctx.layer !== undefined ? { layer: ctx.layer } : {}),
          });
        },
      ],
    ],
    run,
  );
  return points;
}
