import { describe, expect, it } from 'vitest';
import { AssertionError, assert, assertFinite, assertShape } from '../../src/util/assert';
import { checkShape, fmtShape, numel, shapeEq } from '../../src/util/shape';

describe('shape helpers', () => {
  it('numel multiplies dimensions; a scalar has one element', () => {
    expect(numel([])).toBe(1);
    expect(numel([4])).toBe(4);
    expect(numel([2, 3, 4])).toBe(24);
    expect(numel([5, 0, 3])).toBe(0);
  });

  it('shapeEq compares length and every dimension', () => {
    expect(shapeEq([2, 3], [2, 3])).toBe(true);
    expect(shapeEq([], [])).toBe(true);
    expect(shapeEq([2, 3], [3, 2])).toBe(false);
    expect(shapeEq([2, 3], [2, 3, 1])).toBe(false);
  });

  it('fmtShape formats for messages', () => {
    expect(fmtShape([4, 128])).toBe('[4, 128]');
    expect(fmtShape([])).toBe('[]');
  });

  it('checkShape rejects negative, fractional and non-finite dimensions', () => {
    expect(() => checkShape([2, 0, 3])).not.toThrow();
    expect(() => checkShape([2, -1])).toThrow(/dimension 1 is -1/);
    expect(() => checkShape([2.5])).toThrow(RangeError);
    expect(() => checkShape([Number.NaN])).toThrow(RangeError);
  });
});

describe('assert', () => {
  it('passes on truthy and throws AssertionError with the message on falsy', () => {
    expect(() => assert(1)).not.toThrow();
    expect(() => assert(0, 'boom')).toThrow(new AssertionError('boom'));
    expect(() => assert(false)).toThrow(AssertionError);
  });

  it('only builds a lazy message when the assertion fails', () => {
    let built = 0;
    const msg = () => {
      built++;
      return 'lazy';
    };
    assert(true, msg);
    expect(built).toBe(0);
    expect(() => assert(false, msg)).toThrow('lazy');
    expect(built).toBe(1);
  });
});

describe('assertShape', () => {
  it('accepts matching shapes, from arrays or objects with a shape', () => {
    expect(() => assertShape([4, 128], [4, 128])).not.toThrow();
    expect(() => assertShape({ shape: [4, 128] }, [null, 128])).not.toThrow();
  });

  it('reports both shapes in the error, with * for wildcards', () => {
    expect(() => assertShape({ shape: [4, 64] }, [null, 128], 'x')).toThrow(
      'x: expected shape [*, 128], got [4, 64]',
    );
    expect(() => assertShape([4, 128], [4, 128, 1])).toThrow(
      'tensor: expected shape [4, 128, 1], got [4, 128]',
    );
  });
});

describe('assertFinite', () => {
  it('passes for finite values', () => {
    expect(() => assertFinite(new Float32Array([0, -1, 1e30]))).not.toThrow();
  });

  it('reports the count and the first non-finite value', () => {
    expect(() => assertFinite([1, Number.NaN, 2, Number.POSITIVE_INFINITY], 'grad')).toThrow(
      'grad: 2 non-finite value(s) of 4; first is NaN at index 1',
    );
  });
});
