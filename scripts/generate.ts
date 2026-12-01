/**
 * Generate text from checkpoints (issue 603, spec §8).
 *
 *   pnpm generate --ckpt checkpoints/shakespeare-baseline --prompt "ROMEO:\n"
 *   pnpm generate --ckpt checkpoints/shakespeare-baseline --steps 250,1000,2250 --prompt "ROMEO:\n"
 *   pnpm generate --ckpt <dir>,<dir> --interactive
 *
 * --ckpt      checkpoint directories, or run directories (their latest checkpoint), comma-separated
 * --steps     with a run directory: these steps instead of the latest (e.g. 250,1000,3000)
 * --prompt    "\n" and "\t" are turned into a newline and a tab (default "\n")
 * --n 1 --max 200 --temp 0.8 --top-k 40 --top-p 1 --seed 1
 * --show-probs   colour each token by the model's probability for it, then list the least
 *                likely choices with what the model preferred
 * --interactive  read prompts from the terminal; ":temp 0.5", ":max 100", ":seed 3", ":quit"
 * --backend workers|cpu
 *
 * Every checkpoint gets the same prompt and seeds, so the differences come from the weights.
 */
import { existsSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { createInterface } from 'node:readline/promises';
import { parseArgs, styleText } from 'node:util';
import { type GenerationStep, generate } from '../src/inference/generate';
import { modelFromCheckpoint } from '../src/io/checkpoint';
import type { GPT } from '../src/model/gpt';
import { checkpointName, loadCheckpoint } from '../src/node/fs-checkpoint';
import { createWorkerBackend } from '../src/node/matmul-workers';
import { setBackend } from '../src/tensor/backend';
import type { Tokenizer } from '../src/tokenizer/tokenizer';

const ROOT = join(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    ckpt: { type: 'string' },
    steps: { type: 'string' },
    prompt: { type: 'string', default: '\\n' },
    n: { type: 'string', default: '1' },
    max: { type: 'string', default: '200' },
    temp: { type: 'string', default: '0.8' },
    'top-k': { type: 'string', default: '40' },
    'top-p': { type: 'string', default: '1' },
    seed: { type: 'string', default: '1' },
    'show-probs': { type: 'boolean', default: false },
    interactive: { type: 'boolean', default: false },
    backend: { type: 'string', default: 'workers' },
  },
});
const fail = (message: string): never => {
  console.error(message);
  process.exit(1);
};
if (!values.ckpt) {
  fail(
    'Usage: pnpm generate --ckpt <checkpoint or run dir>[,<dir>…] [--steps 250,1000] [--prompt "ROMEO:\\n"] [--n 1] [--max 200]\n' +
      '                     [--temp 0.8] [--top-k 40] [--top-p 1] [--seed 1] [--show-probs] [--interactive]',
  );
}

// --- Checkpoints ---
const dirs = (values.ckpt as string).split(',').map((d) => resolve(d.trim()));
const paths = values.steps
  ? dirs.flatMap(
      (d) => values.steps?.split(',').map((s) => join(d, checkpointName(Number(s)))) ?? [],
    )
  : dirs;
interface Loaded {
  label: string;
  model: GPT;
  tokenizer: Tokenizer;
}
const loaded: Loaded[] = [];
for (const path of paths) {
  if (!existsSync(path)) fail(`${path} does not exist`);
  const ckpt = await loadCheckpoint(path, { optimizer: false }).catch((e: Error) =>
    fail(e.message),
  );
  if (!ckpt.tokenizer) fail(`${ckpt.dir} has no tokenizer.json`);
  const t = ckpt.meta.training;
  const val = t?.lastEval
    ? `, val loss ${t.lastEval.valLoss.toFixed(2)} at step ${t.lastEval.step}`
    : '';
  loaded.push({
    label: `${relative(ROOT, ckpt.dir)}${t ? ` (step ${t.step}${val})` : ''}`,
    model: modelFromCheckpoint(ckpt),
    tokenizer: ckpt.tokenizer as Tokenizer,
  });
}

if (values.backend === 'workers') setBackend(await createWorkerBackend());
else if (values.backend !== 'cpu')
  fail(`Unknown --backend "${values.backend}" (use workers or cpu)`);

// --- Settings (changeable in interactive mode) ---
const settings = {
  n: Number(values.n),
  max: Number(values.max),
  temp: Number(values.temp),
  topK: Number(values['top-k']),
  topP: Number(values['top-p']),
  seed: Number(values.seed),
};
const expandEscapes = (s: string) => s.replace(/\\n/g, '\n').replace(/\\t/g, '\t');

/** Colour by the model's probability for the token: likely, plausible, surprising. */
function colour(text: string, prob: number): string {
  const c = prob >= 0.5 ? 'green' : prob >= 0.1 ? 'yellow' : 'red';
  return styleText(c, text);
}

function run(prompt: string): void {
  for (const { label, model, tokenizer } of loaded) {
    if (loaded.length > 1) console.log(styleText('bold', `\n── ${label} ──`));
    for (let i = 0; i < settings.n; i++) {
      const seed = settings.seed + i;
      if (settings.n > 1) console.log(styleText('dim', `[seed ${seed}]`));
      process.stdout.write(styleText('dim', prompt));
      const result = generate(model, tokenizer, prompt, {
        maxNewTokens: settings.max,
        temperature: settings.temp,
        ...(settings.topK > 0 ? { topK: Math.min(settings.topK, tokenizer.vocabSize) } : {}),
        topP: settings.topP,
        seed,
        onToken: (delta, step) => {
          process.stdout.write(values['show-probs'] ? colour(delta, step.prob) : delta);
        },
      });
      process.stdout.write(
        result.stopReason === 'eot' ? styleText('dim', ' <|endoftext|>\n') : '\n',
      );
      if (values['show-probs']) printSurprises(result.steps, tokenizer);
    }
  }
}

/** Mean probability, perplexity, and the least likely tokens with what the model preferred. */
function printSurprises(steps: GenerationStep[], tokenizer: Tokenizer): void {
  if (steps.length === 0) return;
  const show = (id: number) => JSON.stringify(tokenizer.decode([id]));
  const nll = steps.reduce((s, st) => s - Math.log(st.prob), 0) / steps.length;
  console.log(
    styleText(
      'dim',
      `probability: ${styleText('green', '≥ 0.5')} ${styleText('yellow', '≥ 0.1')} ${styleText('red', '< 0.1')}; ` +
        `mean ${(steps.reduce((s, st) => s + st.prob, 0) / steps.length).toFixed(2)}, ` +
        `perplexity ${Math.exp(nll).toFixed(1)} (${nll.toFixed(2)} nats/token)`,
    ),
  );
  const surprising = [...steps.entries()].sort(([, a], [, b]) => a.prob - b.prob).slice(0, 5);
  for (const [i, st] of surprising) {
    const preferred = st.alternatives
      .slice(0, 3)
      .map((a) => `${show(a.id)} ${a.prob.toFixed(2)}`)
      .join(', ');
    console.log(
      styleText(
        'dim',
        `  token ${i + 1}: ${show(st.id)} p=${st.prob.toFixed(3)}; model preferred ${preferred}`,
      ),
    );
  }
}

if (!values.interactive) {
  run(expandEscapes(values.prompt));
  process.exit(0);
}

console.log(
  `Interactive: type a prompt ("\\n" for a newline). Commands: :temp <t>, :max <n>, :n <n>, :seed <s>, :top-k <k>, :top-p <p>, :quit`,
);
const rl = createInterface({ input: process.stdin, output: process.stdout });
const keys: Record<string, keyof typeof settings> = {
  temp: 'temp',
  max: 'max',
  n: 'n',
  seed: 'seed',
  'top-k': 'topK',
  'top-p': 'topP',
};
// Async iteration buffers lines, so piped input (several lines at once) works too.
rl.setPrompt('> ');
rl.prompt();
for await (const line of rl) {
  if (line.trim() === ':quit' || line.trim() === ':q') break;
  const command = /^:(\S+)\s+(\S+)$/.exec(line.trim());
  if (command) {
    const key = keys[command[1] as string];
    const value = Number(command[2]);
    if (!key || !Number.isFinite(value)) console.log(`Unknown command or value: ${line.trim()}`);
    else {
      settings[key] = value;
      console.log(styleText('dim', JSON.stringify(settings)));
    }
  } else if (line !== '') {
    try {
      run(expandEscapes(line));
    } catch (e) {
      console.log(`Error: ${(e as Error).message}`);
    }
  }
  rl.prompt();
}
rl.close();
process.exit(0);
