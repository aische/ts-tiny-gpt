import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from 'node:fs';
import { dirname } from 'node:path';

/**
 * Appends one JSON object per line (JSONL). Writes synchronously: a line per
 * training step is cheap, and every line is on disk even if the process is
 * killed. Infinity is written as the string "Infinity" (JSON has no infinity).
 */
export class JsonlWriter {
  constructor(readonly path: string) {
    mkdirSync(dirname(path), { recursive: true });
  }

  append(record: object): void {
    appendFileSync(this.path, `${toJson(record)}\n`);
  }
}

/** JSON.stringify that keeps Infinity readable instead of turning it into null. */
export function toJson(value: unknown, indent?: number): string {
  return JSON.stringify(value, (_, v) => (v === Number.POSITIVE_INFINITY ? 'Infinity' : v), indent);
}

/**
 * Drop the records after `step` from a metrics file (when a run resumes from
 * a checkpoint at that step, those steps are trained again). Returns how many
 * lines were removed.
 */
export function truncateMetrics(path: string, step: number): number {
  if (!existsSync(path)) return 0;
  const lines = readFileSync(path, 'utf8')
    .split('\n')
    .filter((l) => l.trim() !== '');
  const kept = lines.filter((l) => (JSON.parse(l) as { step: number }).step <= step);
  const tmp = `${path}.tmp-${process.pid}`;
  writeFileSync(tmp, kept.map((l) => `${l}\n`).join(''));
  renameSync(tmp, path); // the old file stays intact until the new one is complete
  return lines.length - kept.length;
}
