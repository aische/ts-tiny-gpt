import { describe, expect, it } from 'vitest';
import { parseNeuron } from '../../web/src/neuron-ref';

describe('parseNeuron', () => {
  it('reads the usual ways of naming a neuron', () => {
    for (const text of ['L3N264', 'l3n264', '3.264', '3 264', 'layer 3 N 264', ' 3/264 ']) {
      expect(parseNeuron(text), text).toEqual({ layer: 3, neuron: 264 });
    }
    for (const text of ['', 'L3', '264', 'L3N', 'neuron 264'])
      expect(parseNeuron(text), text).toBeNull();
  });
});
