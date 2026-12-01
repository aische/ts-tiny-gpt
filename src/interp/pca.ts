/**
 * Principal component analysis: the directions along which a set of vectors
 * varies most (used to draw the 128-dimensional token embeddings in 2-D, and
 * later for activation analysis).
 *
 * Method: center the data, form the covariance matrix C = XᵀX / (n − 1)
 * (d × d, cheap for d = 128), then find its top eigenvectors by power
 * iteration: repeatedly multiply a vector by C and normalize; it turns
 * towards the direction of largest variance. After each component, remove it
 * from C ("deflation") and repeat for the next.
 *
 * Signs are fixed so that each component's largest entry is positive, so the
 * result is deterministic.
 */

export interface PcaResult {
  /** k components of length d, each a unit vector. */
  components: Float64Array[];
  /** Variance of the data along each component (its eigenvalue). */
  variances: number[];
  /** Total variance (sum over all d dimensions), for "explained" fractions. */
  totalVariance: number;
  /** The data projected onto the components: n rows of k values. */
  projections: Float64Array;
  mean: Float64Array;
}

export function pca(
  data: ArrayLike<number>,
  n: number,
  d: number,
  k = 2,
  options: { iterations?: number; tolerance?: number } = {},
): PcaResult {
  const { iterations = 500, tolerance = 1e-12 } = options;
  if (data.length !== n * d) throw new RangeError(`pca: ${data.length} values, expected ${n}·${d}`);
  if (n < 2) throw new RangeError('pca: need at least 2 rows');
  if (!(Number.isInteger(k) && k >= 1 && k <= d)) throw new RangeError(`pca: k must be in 1..${d}`);

  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++) mean[j] = (mean[j] as number) + (data[i * d + j] as number) / n;

  // Covariance of the centered data.
  const C = new Float64Array(d * d);
  const row = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < d; j++) row[j] = (data[i * d + j] as number) - (mean[j] as number);
    for (let a = 0; a < d; a++) {
      const ra = row[a] as number;
      if (ra === 0) continue;
      for (let b = a; b < d; b++) C[a * d + b] = (C[a * d + b] as number) + ra * (row[b] as number);
    }
  }
  for (let a = 0; a < d; a++) {
    for (let b = a; b < d; b++) {
      const v = (C[a * d + b] as number) / (n - 1);
      C[a * d + b] = v;
      C[b * d + a] = v;
    }
  }
  let totalVariance = 0;
  for (let a = 0; a < d; a++) totalVariance += C[a * d + a] as number;

  const components: Float64Array[] = [];
  const variances: number[] = [];
  const next = new Float64Array(d);
  for (let c = 0; c < k; c++) {
    // Deterministic start that isn't orthogonal to typical eigenvectors.
    let v = Float64Array.from({ length: d }, (_, j) => 1 + ((j * 7919) % 13) / 13);
    normalize(v);
    let lambda = 0;
    for (let it = 0; it < iterations; it++) {
      for (let a = 0; a < d; a++) {
        let s = 0;
        for (let b = 0; b < d; b++) s += (C[a * d + b] as number) * (v[b] as number);
        next[a] = s;
      }
      const norm = normalize(next);
      if (norm === 0) break; // no variance left
      let change = 0;
      for (let a = 0; a < d; a++)
        change += Math.abs(Math.abs(next[a] as number) - Math.abs(v[a] as number));
      v = Float64Array.from(next);
      lambda = norm;
      if (change < tolerance) break;
    }
    // Fix the sign: largest-magnitude entry positive.
    let big = 0;
    for (let a = 1; a < d; a++) if (Math.abs(v[a] as number) > Math.abs(v[big] as number)) big = a;
    if ((v[big] as number) < 0) for (let a = 0; a < d; a++) v[a] = -(v[a] as number);
    components.push(v);
    variances.push(lambda);
    // Deflate: C ← C − λ v vᵀ.
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++)
        C[a * d + b] = (C[a * d + b] as number) - lambda * (v[a] as number) * (v[b] as number);
    }
  }

  const projections = new Float64Array(n * k);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < k; c++) {
      const comp = components[c] as Float64Array;
      let s = 0;
      for (let j = 0; j < d; j++)
        s += ((data[i * d + j] as number) - (mean[j] as number)) * (comp[j] as number);
      projections[i * k + c] = s;
    }
  }
  return { components, variances, totalVariance, projections, mean };
}

function normalize(v: Float64Array): number {
  let s = 0;
  for (const x of v) s += x * x;
  const norm = Math.sqrt(s);
  if (norm > 0) for (let i = 0; i < v.length; i++) v[i] = (v[i] as number) / norm;
  return norm;
}
