import { appendFileSync, mkdirSync } from 'node:fs';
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
