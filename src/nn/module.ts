/**
 * Modules: named containers of parameters and sub-modules
 * (.notes/decisions.md D-6).
 *
 * Every parameter has a stable dotted name, its path from the top-level
 * model, e.g. "blocks.0.attn.w_qkv". The name is used for checkpoints
 * (safetensors keys), optimizer groups, parameter tables, and the
 * interpretability tools.
 *
 * Models are built bottom-up (a block is created before the model registers
 * it), so a module doesn't know its final path when created. Whenever a
 * module is registered, its path is set and pushed down to all of its
 * descendants, which keeps every `tensor.name` equal to the full path from
 * the outermost module built so far.
 */
import type { Tensor } from '../tensor/tensor';
import { fmtShape } from '../util/shape';
import { HookManager } from './hooks';

export interface ParamOptions {
  /**
   * Whether AdamW should apply weight decay. Default: true for matrices (2+
   * dimensions), false for vectors (biases, LayerNorm γ and β). Embedding
   * tables pass false explicitly (D-10).
   */
  decay?: boolean;
}

export interface ParamRow {
  name: string;
  shape: readonly number[];
  count: number;
  /** Fraction of all parameters of the module. */
  share: number;
}

const join = (prefix: string, name: string) => (prefix ? `${prefix}.${name}` : name);

/** Weight-decay flag of every registered parameter. */
const decayFlags = new WeakMap<Tensor, boolean>();

/** Whether weight decay applies to a registered parameter. */
export function decays(param: Tensor): boolean {
  const flag = decayFlags.get(param);
  if (flag === undefined)
    throw new Error(`${param.name ?? 'tensor'} is not a registered parameter`);
  return flag;
}

export abstract class Module {
  private _path = '';
  private _hooks = new HookManager();
  private readonly params = new Map<string, Tensor>();
  private readonly children = new Map<string, Module>();

  /** Dotted path of this module inside the outermost module ('' for the top level). */
  get path(): string {
    return this._path;
  }

  /**
   * The hooks of the whole model this module belongs to. The outermost module
   * owns the manager; registering a child shares it with the child.
   */
  get hooks(): HookManager {
    return this._hooks;
  }

  /**
   * Pass an activation through the hook site `site` (named by this module's
   * path, e.g. "blocks.0.attn.hook_q"). Returns the activation, or a hook's
   * replacement.
   */
  protected hook(site: string, activation: Tensor, layer?: number): Tensor {
    if (this._hooks.size === 0) return activation;
    return this._hooks.run(activation, {
      name: join(this._path, site),
      ...(layer !== undefined ? { layer } : {}),
    });
  }

  /** Register a parameter: it will require gradients and be named by its path. */
  protected registerParam(name: string, tensor: Tensor, options: ParamOptions = {}): Tensor {
    this.checkName(name);
    tensor.requiresGrad = true;
    tensor.name = join(this._path, name);
    this.params.set(name, tensor);
    decayFlags.set(tensor, options.decay ?? tensor.ndim >= 2);
    return tensor;
  }

  /** Register a sub-module under `name`. Returns it, for `this.x = this.registerModule('x', new X())`. */
  protected registerModule<M extends Module>(name: string, module: M): M {
    this.checkName(name);
    this.children.set(name, module);
    module.setContext(join(this._path, name), this._hooks);
    return module;
  }

  private checkName(name: string) {
    if (!/^[A-Za-z0-9_]+$/.test(name)) {
      throw new Error(`Invalid name "${name}": use letters, digits and _ (no dots)`);
    }
    if (this.params.has(name) || this.children.has(name)) {
      throw new Error(`"${join(this._path, name)}" is already registered`);
    }
  }

  /** Set this module's path and hook manager, and push both down to all descendants. */
  private setContext(path: string, hooks: HookManager): void {
    this._path = path;
    this._hooks = hooks;
    for (const [name, t] of this.params) t.name = join(path, name);
    for (const [name, child] of this.children) child.setContext(join(path, name), hooks);
  }

  /** All parameters with their dotted names relative to this module, in registration order. */
  *namedParameters(prefix = ''): Generator<[string, Tensor]> {
    for (const [name, t] of this.params) yield [join(prefix, name), t];
    for (const [name, child] of this.children) yield* child.namedParameters(join(prefix, name));
  }

  /** Direct and nested sub-modules with their dotted names, in registration order. */
  *namedModules(prefix = ''): Generator<[string, Module]> {
    for (const [name, child] of this.children) {
      const path = join(prefix, name);
      yield [path, child];
      yield* child.namedModules(path);
    }
  }

  parameters(): Tensor[] {
    return [...this.namedParameters()].map(([, t]) => t);
  }

  paramCount(): number {
    let n = 0;
    for (const [, t] of this.namedParameters()) n += t.numel;
    return n;
  }

  /** All parameters by dotted name, in registration order (the weights to save). */
  stateDict(): Record<string, Tensor> {
    return Object.fromEntries(this.namedParameters());
  }

  /**
   * Copy saved weights into this module's parameters (the tensors stay the
   * same objects, so an optimizer built on them keeps working). Names and
   * shapes must match exactly; otherwise nothing is loaded and the error
   * lists every missing, unexpected and mismatched name. Values are
   * converted if the saved dtype differs.
   */
  loadStateDict(weights: Record<string, Tensor>): void {
    const own = this.stateDict();
    const missing = Object.keys(own).filter((n) => !(n in weights));
    const unexpected = Object.keys(weights).filter((n) => !(n in own));
    const mismatched = Object.entries(own)
      .filter(
        ([n, t]) => n in weights && fmtShape((weights[n] as Tensor).shape) !== fmtShape(t.shape),
      )
      .map(
        ([n, t]) =>
          `${n}: saved ${fmtShape((weights[n] as Tensor).shape)}, model ${fmtShape(t.shape)}`,
      );
    if (missing.length + unexpected.length + mismatched.length > 0) {
      const lines = ['Cannot load weights:'];
      if (missing.length) lines.push(`  missing: ${missing.join(', ')}`);
      if (unexpected.length) lines.push(`  unexpected: ${unexpected.join(', ')}`);
      for (const m of mismatched) lines.push(`  shape mismatch: ${m}`);
      throw new Error(lines.join('\n'));
    }
    for (const [name, t] of Object.entries(own)) t.data.set((weights[name] as Tensor).data);
  }

  /** One row per parameter: name, shape, count and share of the total. */
  paramRows(): ParamRow[] {
    const total = this.paramCount();
    return [...this.namedParameters()].map(([name, t]) => ({
      name,
      shape: t.shape,
      count: t.numel,
      share: total > 0 ? t.numel / total : 0,
    }));
  }

  /** The parameter rows as a printable table with a total line. */
  paramTable(): string {
    const rows = this.paramRows();
    const fmt = (n: number) => n.toLocaleString('en');
    const cells = rows.map((r) => [
      r.name,
      fmtShape(r.shape),
      fmt(r.count),
      `${(100 * r.share).toFixed(1)}%`,
    ]);
    cells.push(['total', '', fmt(this.paramCount()), '100.0%']);
    const header = ['parameter', 'shape', 'count', 'share'];
    const widths = header.map((h, i) =>
      Math.max(h.length, ...cells.map((c) => (c[i] as string).length)),
    );
    const line = (c: string[]) =>
      c
        .map((v, i) => (i >= 2 ? v.padStart(widths[i] as number) : v.padEnd(widths[i] as number)))
        .join('  ');
    const rule = widths.map((w) => '-'.repeat(w)).join('  ');
    return [
      line(header),
      rule,
      ...cells.slice(0, -1).map(line),
      rule,
      line(cells.at(-1) as string[]),
    ].join('\n');
  }
}

/** A list of sub-modules named "0", "1", … (e.g. the Transformer blocks). */
export class ModuleList<M extends Module> extends Module {
  readonly items: readonly M[];

  constructor(modules: M[]) {
    super();
    this.items = modules.map((m, i) => this.registerModule(String(i), m));
  }

  get length(): number {
    return this.items.length;
  }

  [Symbol.iterator](): Iterator<M> {
    return this.items[Symbol.iterator]();
  }
}

/**
 * AdamW parameter groups following each parameter's decay flag: matrices
 * decay, while biases, LayerNorm parameters and embedding tables don't (D-10).
 */
export function defaultParamGroups(module: Module, weightDecay: number) {
  const decay: Tensor[] = [];
  const noDecay: Tensor[] = [];
  for (const [, t] of module.namedParameters()) (decays(t) ? decay : noDecay).push(t);
  return [
    { params: decay, weightDecay },
    { params: noDecay, weightDecay: 0 },
  ];
}
