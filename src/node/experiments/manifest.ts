/** Building a record's manifest (issue 804), shared by `pnpm exp` and the lab server's save (805). */
import { execFileSync } from 'node:child_process';
import {
  type CheckpointRef,
  type DatasetRef,
  type Environment,
  EXPERIMENT_FORMAT,
  EXPERIMENT_VERSION,
  type ExperimentManifest,
  runIdFor,
} from '../../interp/experiment';

function git(root: string, ...args: string[]): string | null {
  try {
    return execFileSync('git', args, {
      cwd: root,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
  } catch {
    return null;
  }
}

/** This Node process as an experiment environment. */
export const NODE_ENVIRONMENT: Environment = {
  runtime: 'node',
  engine: `Node ${process.versions.node} (V8 ${process.versions.v8})`,
};

/** The commit the code was at, and whether tracked files had uncommitted changes. */
export function gitInfo(root: string): ExperimentManifest['git'] {
  return {
    sha: git(root, 'rev-parse', 'HEAD'),
    dirty: (git(root, 'status', '--porcelain', '--untracked-files=no') ?? '') !== '',
  };
}

export function buildManifest(
  root: string,
  parts: {
    experiment: string;
    createdAt: Date;
    command: string;
    checkpoint?: CheckpointRef;
    dataset?: DatasetRef;
    config: Record<string, unknown>;
    inputs?: Record<string, unknown>;
    /** Where the results were computed (default: this Node process). */
    environment?: Environment;
  },
): ExperimentManifest {
  return {
    format: EXPERIMENT_FORMAT,
    version: EXPERIMENT_VERSION,
    experiment: parts.experiment,
    runId: runIdFor(parts.createdAt),
    createdAt: parts.createdAt.toISOString(),
    git: gitInfo(root),
    command: parts.command,
    ...(parts.checkpoint ? { checkpoint: parts.checkpoint } : {}),
    ...(parts.dataset ? { dataset: parts.dataset } : {}),
    config: parts.config,
    ...(parts.inputs ? { inputs: parts.inputs } : {}),
    environment: parts.environment ?? NODE_ENVIRONMENT,
  };
}
