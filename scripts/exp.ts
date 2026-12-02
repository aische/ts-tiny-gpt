/**
 * Experiments as records (issue 804, D-13).
 *
 *   pnpm exp list
 *   pnpm exp run <name> [--ckpt <dir>] [--data <dir|file>] [--config <file.json>] [--set key=value]… [--backend cpu|wasm-simd]
 *   pnpm exp rerun <record dir> [--restore]
 *   pnpm exp migrate [<record dir>…]
 *
 * run      runs an experiment and writes experiments/<name>/<run-id>/ (manifest.json,
 *          results.json, report.md and any further files). --set overrides one config
 *          value (dotted keys for nested values; the value is JSON if it parses).
 *          --backend picks the matmul numerics: cpu (default; run on the worker
 *          threads, bit-identical) or wasm-simd (WebAssembly SIMD, issue 902).
 *          A rerun uses the numerics the record was made with.
 * rerun    verifies that the record's checkpoint and data are present and unchanged
 *          (by hash), runs the experiment again from its manifest, and compares the
 *          results (exactly, except the runner's volatile values such as timings).
 *          --restore writes generated files the record is missing (e.g. a gitignored
 *          store); it never overwrites anything.
 * migrate  converts records written before issue 804 to the current manifest format.
 */
import { existsSync } from 'node:fs';
import { readdir, readFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { NUMERICS, type Numerics } from '../src/interp/experiment';
import {
  InputError,
  migrateRecord,
  prepareContext,
  rerunRecord,
  runExperiment,
  writeRecord,
} from '../src/node/experiments/framework';
import { REGISTRY, RUNNERS } from '../src/node/experiments/registry';
import { writeFileAtomic } from '../src/node/fs-io';

const ROOT = join(import.meta.dirname, '..');
const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    ckpt: { type: 'string' },
    data: { type: 'string' },
    config: { type: 'string' },
    set: { type: 'string', multiple: true },
    restore: { type: 'boolean', default: false },
    backend: { type: 'string', default: 'cpu' },
  },
});
const [command, ...args] = positionals;
const t0 = performance.now();
const log = (m: string) => console.log(`[${((performance.now() - t0) / 1000).toFixed(0)} s] ${m}`);

/** Set a dotted key in a (copied) config: "caseStudy.neuron=12". */
function setValue(config: Record<string, unknown>, assignment: string): Record<string, unknown> {
  const eq = assignment.indexOf('=');
  if (eq < 0) throw new InputError(`--set expects key=value, got "${assignment}"`);
  const keys = assignment.slice(0, eq).split('.');
  const raw = assignment.slice(eq + 1);
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    value = raw;
  }
  const out = structuredClone(config);
  let node = out as Record<string, unknown>;
  for (const k of keys.slice(0, -1)) {
    if (typeof node[k] !== 'object' || node[k] === null)
      throw new InputError(`--set: "${keys.join('.')}" is not a config key`);
    node = node[k] as Record<string, unknown>;
  }
  const last = keys.at(-1) as string;
  if (!(last in node)) throw new InputError(`--set: unknown config key "${keys.join('.')}"`);
  node[last] = value;
  return out;
}

async function records(): Promise<string[]> {
  const base = join(ROOT, 'experiments');
  const out: string[] = [];
  for (const exp of await readdir(base, { withFileTypes: true })) {
    if (!exp.isDirectory()) continue;
    for (const run of await readdir(join(base, exp.name), { withFileTypes: true })) {
      if (run.isDirectory() && existsSync(join(base, exp.name, run.name, 'manifest.json')))
        out.push(join(base, exp.name, run.name));
    }
  }
  return out.sort();
}

async function main() {
  if (command === 'list') {
    for (const r of RUNNERS) console.log(`${r.name.padEnd(22)} ${r.description}`);
    console.log('\nRecords:');
    for (const dir of await records()) console.log(`  ${relative(ROOT, dir)}`);
    return;
  }

  if (command === 'run') {
    const runner = REGISTRY[args[0] ?? ''];
    if (!runner) throw new InputError(`unknown experiment "${args[0]}"; see pnpm exp list`);
    let config: Record<string, unknown> = { ...runner.defaults };
    if (values.config)
      config = { ...config, ...JSON.parse(await readFile(resolve(values.config), 'utf8')) };
    for (const s of values.set ?? []) config = setValue(config, s);
    const ctx = await prepareContext(ROOT, runner, {
      ...(values.ckpt ? { ckpt: values.ckpt } : {}),
      ...(values.data ? { data: values.data } : {}),
      log,
    });
    const cmd = `pnpm exp ${process.argv.slice(2).join(' ')}`;
    if (!(NUMERICS as readonly string[]).includes(values.backend))
      throw new InputError(`--backend must be one of ${NUMERICS.join(', ')}`);
    const { manifest, output } = await runExperiment(
      ROOT,
      runner,
      ctx,
      config,
      cmd,
      values.backend as Numerics,
    );
    const dir = await writeRecord(ROOT, manifest, output);
    log(`wrote ${relative(ROOT, dir)}/`);
    return;
  }

  if (command === 'rerun') {
    const dir = resolve(args[0] ?? '');
    if (!existsSync(join(dir, 'manifest.json')))
      throw new InputError(`${args[0]} is not an experiment record (no manifest.json)`);
    const outcome = await rerunRecord(ROOT, dir, REGISTRY, log);
    const runner = REGISTRY[outcome.manifest.experiment];
    const ignored = runner?.volatile.length ? ` (ignoring ${runner.volatile.join(', ')})` : '';
    if (outcome.differences.length === 0)
      console.log(`✓ results identical to the record${ignored}`);
    else if (outcome.roundingOnly) {
      const largest = Math.max(
        ...outcome.differences.map(
          (d) =>
            Math.abs((d.expected as number) - (d.actual as number)) /
            Math.max(Math.abs(d.expected as number), Math.abs(d.actual as number)),
        ),
      );
      console.log(
        `≈ results match the record up to rounding${ignored}: ${outcome.differences.length} number(s) differ in the last digits (largest relative difference ${largest.toExponential(1)}).`,
      );
      console.log(
        `  The record was computed in ${outcome.engines.recorded}, this rerun in ${outcome.engines.rerun}; JavaScript engines may round Math.exp differently in the last bit.`,
      );
      for (const d of outcome.differences.slice(0, 5))
        console.log(`  ${d.path}: recorded ${d.expected}, now ${d.actual}`);
    } else {
      console.log(`✗ ${outcome.differences.length} difference(s)${ignored}:`);
      for (const d of outcome.differences)
        console.log(
          `  ${d.path}: recorded ${JSON.stringify(d.expected)}, now ${JSON.stringify(d.actual)}`,
        );
    }
    for (const f of outcome.files)
      console.log(
        `${f.identical ? '✓' : '✗'} ${f.name} ${f.identical ? 'byte-identical' : 'differs'}`,
      );
    if (values.restore) {
      for (const [name, content] of Object.entries(outcome.output.files ?? {})) {
        if (!existsSync(join(dir, name))) {
          await writeFileAtomic(join(dir, name), content);
          console.log(`restored ${name}`);
        }
      }
    }
    if (
      (outcome.differences.length > 0 && !outcome.roundingOnly) ||
      outcome.files.some((f) => !f.identical)
    )
      process.exitCode = 1;
    return;
  }

  if (command === 'migrate') {
    const dirs = args.length ? args.map((a) => resolve(a)) : await records();
    for (const dir of dirs)
      console.log(`${relative(ROOT, dir)}: ${await migrateRecord(ROOT, dir, REGISTRY)}`);
    return;
  }

  console.error(
    'Usage: pnpm exp list | run <name> [--ckpt] [--data] [--config f] [--set k=v] | rerun <record> [--restore] | migrate [<record>…]',
  );
  process.exitCode = 1;
}

main().catch((e) => {
  console.error(e instanceof InputError ? `✗ ${e.message}` : e);
  process.exitCode = 1;
});
