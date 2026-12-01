/** Client for the lab server's read-only API (web/lab-server.ts). */

export interface CheckpointSummary {
  name: string;
  /** "<run>/<checkpoint>", the id used to load it. */
  path: string;
  step: number | null;
  valLoss: number | null;
  valStep: number | null;
  params: number | null;
  createdAt: string | null;
}

export interface RunCheckpoints {
  run: string;
  latest: string | null;
  checkpoints: CheckpointSummary[];
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return (await response.json()) as T;
}

export const api = {
  checkpoints: () => getJson<RunCheckpoints[]>('/api/checkpoints'),
};
