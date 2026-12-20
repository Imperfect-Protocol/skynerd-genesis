/**
 * Sparse tensor representation for GPU inference: CSR (compressed
 * sparse row) stores the row offset index map + column indices + values.
 * COO is accepted for construction and canonicalised to CSR, which is
 * the compact row-wise execution format used by the SpMV kernel.
 */
export interface SparseCsr {
  readonly rows: number;
  readonly cols: number;
  readonly nnz: number;
  readonly rowPtrs: Uint32Array;
  readonly colIndices: Uint32Array;
  readonly values: Float32Array;
}

export interface SparseCooEntry {
  readonly row: number;
  readonly col: number;
  readonly value: number;
}

export function sparseCsrFromCoo(rows: number, cols: number,
                                 entries: readonly SparseCooEntry[],
                                 tolerance: number = 0.0): SparseCsr {
  if (!Number.isSafeInteger(rows) || rows < 0
      || !Number.isSafeInteger(cols) || cols < 0) {
    throw new Error("sparse-csr: rows/cols must be non-negative integers");
  }
  const counts = new Uint32Array(rows + 1);
  const kept: SparseCooEntry[] = [];
  for (const entry of entries) {
    if (!Number.isSafeInteger(entry.row) || entry.row < 0
        || entry.row >= rows || !Number.isSafeInteger(entry.col)
        || entry.col < 0 || entry.col >= cols
        || !Number.isFinite(entry.value)) {
      throw new Error("sparse-csr: invalid COO entry");
    }
    if (Math.abs(entry.value) <= tolerance) {
      continue;
    }
    kept.push(entry);
    counts[entry.row + 1] += 1;
  }
  for (let row = 0; row < rows; row++) {
    counts[row + 1] += counts[row];
  }
  const rowPtrs = Uint32Array.from(counts);
  const cursor = Uint32Array.from(counts.subarray(0, rows));
  const colIndices = new Uint32Array(kept.length);
  const values = new Float32Array(kept.length);
  for (const entry of kept) {
    const at = cursor[entry.row];
    cursor[entry.row] += 1;
    colIndices[at] = entry.col;
    values[at] = entry.value;
  }
  return { rows, cols, nnz: kept.length, rowPtrs, colIndices, values };
}

export function sparseCsrFromDense(
  dense: readonly (readonly number[])[],
  tolerance: number = 0.0,
): SparseCsr {
  const rows = dense.length;
  const cols = rows === 0 ? 0 : dense[0].length;
  const entries: SparseCooEntry[] = [];
  for (let row = 0; row < rows; row++) {
    if (dense[row].length !== cols) {
      throw new Error("sparse-csr: ragged dense matrix");
    }
    for (let col = 0; col < cols; col++) {
      if (Math.abs(dense[row][col]) > tolerance) {
        entries.push({ row, col, value: dense[row][col] });
      }
    }
  }
  return sparseCsrFromCoo(rows, cols, entries, tolerance);
}

export function sparseCsrBytes(matrix: SparseCsr): number {
  return 4 * (matrix.rows + 1) + 8 * matrix.nnz;
}

export function denseBytes(rows: number, cols: number): number {
  return 4 * rows * cols;
}

export function sparseMatVecCpu(matrix: SparseCsr,
                                vector: readonly number[]): Float32Array {
  if (vector.length !== matrix.cols) {
    throw new Error("sparse-csr: vector length mismatch");
  }
  const output = new Float32Array(matrix.rows);
  for (let row = 0; row < matrix.rows; row++) {
    let sum = 0.0;
    const start = matrix.rowPtrs[row];
    const end = matrix.rowPtrs[row + 1];
    for (let k = start; k < end; k++) {
      sum += matrix.values[k] * vector[matrix.colIndices[k]];
    }
    output[row] = sum;
  }
  return output;
}
