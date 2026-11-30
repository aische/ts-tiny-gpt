/**
 * Reverse-mode automatic differentiation (.notes/decisions.md D-5).
 *
 * Forward: every op whose inputs need gradients records how it was computed
 * on its output (`tensor.gradFn`): the op name, the inputs, and a backward
 * function. Those records form a graph from the inputs to the loss.
 *
 * Backward: starting from the loss with gradient 1, visit the graph in reverse
 * topological order (every tensor after all tensors computed from it). Each
 * tensor's gradient is then complete when its backward function runs and
 * passes gradients on to its inputs (the chain rule). A tensor used in
 * several places receives the *sum* of the gradients from each use.
 *
 * Gradients accumulate in place (`+=`) into `.grad`. Leaves (parameters,
 * inputs) keep their gradients until `zeroGrad`. Intermediate tensors drop
 * theirs as soon as they've passed them on, to save memory.
 *
 * After backward the graph is released: every node forgets its inputs, so
 * activations can be garbage-collected. Rule: never modify a tensor's data
 * in place after it has been used by a recorded op; backward functions rely on
 * the values they saw in the forward pass.
 */
import { type GradFn, Tensor, zeros } from '../tensor/tensor';

let gradEnabled = true;

/** Whether ops currently record the graph. */
export function isGradEnabled(): boolean {
  return gradEnabled;
}

/**
 * Run `fn` without recording the graph (inference, evaluation, analysis).
 * Nests, and restores the previous mode even if `fn` throws.
 */
export function noGrad<T>(fn: () => T): T {
  const previous = gradEnabled;
  gradEnabled = false;
  try {
    return fn();
  } finally {
    gradEnabled = previous;
  }
}

/**
 * Called by ops after computing `out`: if gradients are enabled and any input
 * needs one, attach the backward function to `out`. Returns `out`.
 */
export function record(
  out: Tensor,
  op: string,
  inputs: readonly Tensor[],
  backward: (grad: Tensor) => void,
): Tensor {
  if (gradEnabled && inputs.some((t) => t.requiresGrad)) {
    out.requiresGrad = true;
    out.gradFn = { op, inputs, backward };
  }
  return out;
}

/** The gradient of `t`, created as zeros on first use. For backward functions to add into. */
export function gradOf(t: Tensor): Tensor {
  if (!t.grad) t.grad = zeros(t.shape, t.dtype);
  return t.grad;
}

export interface BackwardOptions {
  /** Gradient to start from; required when `root` isn't a single value. Default: 1. */
  grad?: Tensor;
  /** Keep the graph so backward can run through it again. Default false. */
  retainGraph?: boolean;
}

/** Compute gradients of `root` (usually the loss) with respect to every tensor it depends on. */
export function backward(root: Tensor, options: BackwardOptions = {}): void {
  const { grad, retainGraph = false } = options;
  if (!root.requiresGrad) {
    throw new Error('backward(): this tensor does not depend on anything that requires a gradient');
  }
  if (grad) {
    if (grad.shape.join() !== root.shape.join()) {
      throw new RangeError(
        `backward(): seed gradient shape [${grad.shape}] doesn't match [${root.shape}]`,
      );
    }
  } else if (root.numel !== 1) {
    throw new RangeError(
      `backward(): pass { grad } for a tensor with ${root.numel} elements (only a single value gets the default gradient 1)`,
    );
  }

  const seed = gradOf(root);
  if (grad)
    for (let i = 0; i < seed.numel; i++)
      seed.data[i] = (seed.data[i] as number) + (grad.data[i] as number);
  else seed.data[0] = (seed.data[0] as number) + 1;

  const order = topologicalOrder(root);
  for (let i = order.length - 1; i >= 0; i--) {
    const t = order[i] as Tensor;
    const fn = t.gradFn;
    if (!fn) continue; // a leaf: its gradient is the result
    if (t.grad) fn.backward(t.grad);
    t.grad = null; // intermediate gradient no longer needed
    if (!retainGraph) t.gradFn = freedNode(fn);
  }
}

/**
 * Every tensor that `root` depends on (and that requires a gradient), with
 * each tensor listed after all of its inputs. Iterative depth-first search, so
 * long chains (deep graphs) can't overflow the call stack.
 */
export function topologicalOrder(root: Tensor): Tensor[] {
  const order: Tensor[] = [];
  const visited = new Set<Tensor>();
  const stack: [Tensor, boolean][] = [[root, false]];
  while (stack.length > 0) {
    const [t, inputsDone] = stack.pop() as [Tensor, boolean];
    if (inputsDone) {
      order.push(t);
      continue;
    }
    if (visited.has(t)) continue;
    visited.add(t);
    stack.push([t, true]); // revisit after its inputs
    // Push inputs in reverse, so they're visited (and listed) in their written order.
    const inputs = t.gradFn?.inputs ?? [];
    for (let i = inputs.length - 1; i >= 0; i--) {
      const input = inputs[i] as Tensor;
      if (input.requiresGrad && !visited.has(input)) stack.push([input, false]);
    }
  }
  return order;
}

/** Replacement for a released node: forgets its inputs and refuses a second backward. */
function freedNode(fn: GradFn): GradFn {
  return {
    op: fn.op,
    inputs: [],
    freed: true,
    backward: () => {
      throw new Error(
        `backward(): the graph through "${fn.op}" was already freed by an earlier backward(). ` +
          'Pass { retainGraph: true } to that call to backpropagate through it again.',
      );
    },
  };
}

/** Reset gradients before the next step (they accumulate otherwise). */
export function zeroGrad(params: Iterable<Tensor>): void {
  for (const p of params) p.grad?.data.fill(0);
}

/** A tensor sharing `t`'s data but cut off from the graph: no gradients flow through it. */
export function detach(t: Tensor): Tensor {
  return new Tensor(t.data, t.shape);
}

/**
 * A readable listing of the graph behind `root`, inputs first, e.g.
 *
 *   #0 leaf  [2, 3] "w"
 *   #1 leaf  [3]    "x"
 *   #2 matmul [2]   ← #0, #1
 */
export function printGraph(root: Tensor): string {
  const order = topologicalOrder(root);
  const id = new Map(order.map((t, i) => [t, i]));
  return order
    .map((t, i) => {
      const shape = `[${t.shape.join(', ')}]`;
      const name = t.name ? ` "${t.name}"` : '';
      const fn = t.gradFn;
      if (!fn) return `#${i} leaf ${shape}${name}`;
      const inputs = fn.inputs.map((x) => (id.has(x) ? `#${id.get(x)}` : 'const')).join(', ');
      return `#${i} ${fn.op} ${shape}${name}${fn.freed ? ' (freed)' : ` ← ${inputs}`}`;
    })
    .join('\n');
}
