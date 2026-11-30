import { describe, expect, it } from 'vitest';
import { splitTrainVal } from '../../src/training/dataset';

describe('splitTrainVal', () => {
  const text = Array.from({ length: 100 }, (_, i) => `line ${i}`).join('\n');

  it('holds out roughly the requested tail, cut after a newline', () => {
    const { train, val, splitIndex } = splitTrainVal(text, 0.1);
    expect(train + val).toBe(text);
    expect(train.length).toBe(splitIndex);
    expect(train.endsWith('\n')).toBe(true);
    expect(val.startsWith('line ')).toBe(true);
    expect(Math.abs(val.length / text.length - 0.1)).toBeLessThan(0.02);
  });

  it('falls back to the exact index when no newline follows', () => {
    const { train, val } = splitTrainVal('abcdefghij', 0.3);
    expect(train).toBe('abcdefg');
    expect(val).toBe('hij');
  });

  it('is deterministic', () => {
    expect(splitTrainVal(text, 0.2)).toEqual(splitTrainVal(text, 0.2));
  });

  it('rejects fractions outside (0, 1)', () => {
    for (const f of [0, 1, -0.1, 1.5, Number.NaN]) {
      expect(() => splitTrainVal(text, f)).toThrow(RangeError);
    }
  });
});
