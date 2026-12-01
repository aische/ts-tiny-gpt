/** Parsing the Neuron Explorer's "jump to neuron" box. */

/** "L3N264", "3.264" or "3 264" → { layer, neuron }. */
export function parseNeuron(text: string): { layer: number; neuron: number } | null {
  const m = /^\s*(?:L|layer\s*)?(\d+)\s*(?:N|[.\s/:])\s*(\d+)\s*$/i.exec(text);
  return m ? { layer: Number(m[1]), neuron: Number(m[2]) } : null;
}
