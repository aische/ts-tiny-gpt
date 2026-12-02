/**
 * Run the whole test suite on another matmul backend (issue 902):
 *
 *   TINYGPT_BACKEND=wasm pnpm test
 *
 * Tests that set a backend themselves still do; everything else uses this one.
 */
import { setBackend } from '../../src/tensor/backend';
import { createWasmBackend } from '../../src/tensor/wasm/backend';

const choice = process.env.TINYGPT_BACKEND;
if (choice === 'wasm') setBackend(createWasmBackend());
else if (choice && choice !== 'cpu') throw new Error(`TINYGPT_BACKEND=${choice}: use cpu or wasm`);
