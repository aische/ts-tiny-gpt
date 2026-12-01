/** App-wide singletons. Created once per page (outside React, so StrictMode's double effects don't start two workers). */
import { ModelClient } from './worker/client';

/** The worker holding the checkpoint chosen in the top bar. */
export const modelClient = new ModelClient();

/** Another worker, e.g. for a comparison column (each runs on its own core). */
export const createModelClient = () => new ModelClient();

// Expose the client for automated checks in development (e.g. the 702 responsiveness test).
if (import.meta.env.DEV) (globalThis as { __lab?: unknown }).__lab = { modelClient };
