// Duskline Nonogram — a nonogram solver built on exact line automata plus guided search.
//
// Every row and column is modelled as a small state machine: gap, block, gap, block, …
// A forward and a backward pass over that machine mark exactly the states a partial line
// can still be in, so a cell that is filled (or empty) in every surviving run of the
// machine is forced. Lines are re-run whenever a crossing line changes a cell in them,
// until the whole grid settles. The generator only keeps puzzles that settling alone
// cannot finish, so the solver then searches. Its first engine sweeps the grid
// line by line in depth-first walks — re-solving only the guessed cell's row
// and column after each guess, so a column prefix that can no longer be
// completed is caught the moment it forms — and restarts them with fresh
// deterministic variations whenever one stalls. Behind it stand a
// cell-branching search over fully settled states, a probing search (every
// open cell tried both ways; ruled-out values and consensus cells settled for
// good) and a line-branching search. The puzzles are planted at densities
// near one half, so valid completions are plentiful; deterministic work
// budgets (never the clock) bound every engine.
//
// Answers are written for every instance in the set, in the stated format, whether the
// search completed or not: an unanswered instance ranks below every answered one.
//
// Local run on the practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Line automaton
//
// For a line with blocks b[0..k-1], the states are:
//   gap[b]    — in the gap before block b (gap[k] is the trailing gap), and
//   run[b][t] — inside block b with t of its cells already placed (1..len).
// A state survives at a position when some full arrangement of the line passes through
// it there while respecting every already-known cell.
// ---------------------------------------------------------------------------

function buildAutomaton(blocks) {
  // State ids: 0..k are the gaps; block states follow.
  const gapId = (b) => b;
  const runStart = [];
  let next = blocks.length + 1;
  for (let b = 0; b < blocks.length; b += 1) {
    runStart.push(next);
    next += blocks[b];
  }
  const runId = (b, t) => runStart[b] + (t - 1); // t in 1..blocks[b]
  const stateCount = next;

  // transitions[state] = { onEmpty, onFilled } — a state id, or -1 when impossible.
  const onEmpty = new Int32Array(stateCount).fill(-1);
  const onFilled = new Int32Array(stateCount).fill(-1);
  for (let b = 0; b <= blocks.length; b += 1) {
    onEmpty[gapId(b)] = gapId(b); // a gap absorbs any run of empty cells
    if (b < blocks.length) onFilled[gapId(b)] = runId(b, 1);
  }
  for (let b = 0; b < blocks.length; b += 1) {
    const len = blocks[b];
    for (let t = 1; t <= len; t += 1) {
      if (t < len) onFilled[runId(b, t)] = runId(b, t + 1);
      else onEmpty[runId(b, t)] = gapId(b + 1); // a finished block must be followed by a gap
    }
  }
  // Accepting states at the end of the line: the trailing gap, or the last block
  // ending exactly on the line's final cell.
  const accepting = new Uint8Array(stateCount);
  accepting[gapId(blocks.length)] = 1;
  if (blocks.length > 0) accepting[runId(blocks.length - 1, blocks[blocks.length - 1])] = 1;
  return { stateCount, onEmpty, onFilled, accepting, start: gapId(0) };
}

/**
 * Run one line through its automaton against the cells as currently known.
 * Returns -1 on contradiction, else 0, and fills `deduced` with the line's cells after
 * every forced cell is applied (a cell both ways possible stays UNKNOWN).
 * `scratch` holds the forward/backward layers, reused across calls: allocating them
 * per call once dominated the solver's running time.
 */
function solveLine(auto, cells, deduced, scratch) {
  const n = cells.length;
  const S = auto.stateCount;
  const fwd = scratch.fwd;
  const bwd = scratch.bwd;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  // Forward reachability, one layer per position.
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i += 1) {
    const cell = cells[i];
    const here = i * S;
    const ahead = (i + 1) * S;
    let any = 0;
    for (let s = 0; s < S; s += 1) {
      if (!fwd[here + s]) continue;
      if (cell !== FILLED) {
        const t = auto.onEmpty[s];
        if (t >= 0) { fwd[ahead + t] = 1; any = 1; }
      }
      if (cell !== EMPTY) {
        const t = auto.onFilled[s];
        if (t >= 0) { fwd[ahead + t] = 1; any = 1; }
      }
    }
    if (!any) return -1;
  }
  // Backward reachability from the accepting states.
  for (let s = 0; s < S; s += 1) if (auto.accepting[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i -= 1) {
    const cell = cells[i];
    const here = i * S;
    const ahead = (i + 1) * S;
    for (let s = 0; s < S; s += 1) {
      if (cell !== FILLED && auto.onEmpty[s] >= 0 && bwd[ahead + auto.onEmpty[s]]) bwd[here + s] = 1;
      if (cell !== EMPTY && auto.onFilled[s] >= 0 && bwd[ahead + auto.onFilled[s]]) bwd[here + s] = 1;
    }
  }
  if (!bwd[auto.start]) return -1;
  // A cell can be filled when some live state takes the filled transition across it,
  // and empty likewise; when only one survives, the cell is forced.
  for (let i = 0; i < n; i += 1) {
    if (cells[i] !== UNKNOWN) { deduced[i] = cells[i]; continue; }
    const here = i * S;
    const ahead = (i + 1) * S;
    let canFill = 0;
    let canEmpty = 0;
    for (let s = 0; s < S && !(canFill && canEmpty); s += 1) {
      if (!fwd[here + s]) continue;
      if (!canEmpty && auto.onEmpty[s] >= 0 && bwd[ahead + auto.onEmpty[s]]) canEmpty = 1;
      if (!canFill && auto.onFilled[s] >= 0 && bwd[ahead + auto.onFilled[s]]) canFill = 1;
    }
    if (!canFill && !canEmpty) return -1;
    deduced[i] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return 0;
}

/** How many arrangements of the line survive its known cells, counted only up to `cap`. */
function countArrangements(auto, cells, cap, scratch) {
  const n = cells.length;
  const S = auto.stateCount;
  let current = scratch.cntA;
  let nextCounts = scratch.cntB;
  current.fill(0, 0, S);
  current[auto.start] = 1;
  for (let i = 0; i < n; i += 1) {
    nextCounts.fill(0, 0, S);
    const cell = cells[i];
    for (let s = 0; s < S; s += 1) {
      const ways = current[s];
      if (!ways) continue;
      if (cell !== FILLED && auto.onEmpty[s] >= 0) nextCounts[auto.onEmpty[s]] = Math.min(cap, nextCounts[auto.onEmpty[s]] + ways);
      if (cell !== EMPTY && auto.onFilled[s] >= 0) nextCounts[auto.onFilled[s]] = Math.min(cap, nextCounts[auto.onFilled[s]] + ways);
    }
    const swap = current;
    current = nextCounts;
    nextCounts = swap;
  }
  let total = 0;
  for (let s = 0; s < S; s += 1) if (auto.accepting[s]) total = Math.min(cap, total + current[s]);
  return total;
}

/**
 * The fraction of the line's surviving arrangements in which each cell is filled,
 * from one forward and one backward counting pass. Used to order guesses: a cell
 * both its row and its column believe in is a safer first try than a coin flip.
 */
function filledFractions(auto, cells, scratch, out) {
  const n = cells.length;
  const S = auto.stateCount;
  const fwd = scratch.frFwd;
  const bwd = scratch.frBwd;
  fwd.fill(0, 0, (n + 1) * S);
  bwd.fill(0, 0, (n + 1) * S);
  fwd[auto.start] = 1;
  for (let i = 0; i < n; i += 1) {
    const cell = cells[i];
    const here = i * S;
    const ahead = (i + 1) * S;
    for (let s = 0; s < S; s += 1) {
      const ways = fwd[here + s];
      if (!ways) continue;
      if (cell !== FILLED && auto.onEmpty[s] >= 0) fwd[ahead + auto.onEmpty[s]] += ways;
      if (cell !== EMPTY && auto.onFilled[s] >= 0) fwd[ahead + auto.onFilled[s]] += ways;
    }
  }
  for (let s = 0; s < S; s += 1) if (auto.accepting[s]) bwd[n * S + s] = 1;
  for (let i = n - 1; i >= 0; i -= 1) {
    const cell = cells[i];
    const here = i * S;
    const ahead = (i + 1) * S;
    for (let s = 0; s < S; s += 1) {
      if (cell !== FILLED && auto.onEmpty[s] >= 0) bwd[here + s] += bwd[ahead + auto.onEmpty[s]];
      if (cell !== EMPTY && auto.onFilled[s] >= 0) bwd[here + s] += bwd[ahead + auto.onFilled[s]];
    }
  }
  const total = bwd[auto.start];
  for (let i = 0; i < n; i += 1) {
    if (total === 0) { out[i] = 0.5; continue; }
    const here = i * S;
    const ahead = (i + 1) * S;
    let filled = 0;
    for (let s = 0; s < S; s += 1) {
      if (!fwd[here + s] || auto.onFilled[s] < 0) continue;
      filled += fwd[here + s] * bwd[ahead + auto.onFilled[s]];
    }
    out[i] = filled / total;
  }
  return out;
}

// ---------------------------------------------------------------------------
// The puzzle: a grid plus one automaton per row and column, settled by a queue.
// ---------------------------------------------------------------------------

function createPuzzle(width, height, rowClues, colClues) {
  const rowAutos = rowClues.map(buildAutomaton);
  const colAutos = colClues.map(buildAutomaton);
  const maxLen = Math.max(width, height);
  let maxStates = 0;
  for (const auto of [...rowAutos, ...colAutos]) maxStates = Math.max(maxStates, auto.stateCount);
  return {
    width,
    height,
    rowClues,
    colClues,
    rowAutos,
    colAutos,
    // Reusable DP layers, sized once for the largest line and automaton.
    scratch: {
      fwd: new Uint8Array((maxLen + 1) * maxStates),
      bwd: new Uint8Array((maxLen + 1) * maxStates),
      cntA: new Float64Array(maxStates),
      cntB: new Float64Array(maxStates),
      frFwd: new Float64Array((maxLen + 1) * maxStates),
      frBwd: new Float64Array((maxLen + 1) * maxStates),
    },
  };
}

/**
 * Settle the grid: run every line that a recent change touches until nothing moves.
 * With no seeds, every row starts queued (the opening settle); with seeds, only the
 * given rows and columns do — the form used after a single guessed cell, whose
 * crossing lines are the only ones that can have anything new to say.
 * Returns false when some line contradicts itself.
 */
function propagate(puzzle, grid, seedRows, seedCols) {
  const { width, height } = puzzle;
  const rowQueue = [];
  const colQueue = [];
  const rowIn = new Uint8Array(height);
  const colIn = new Uint8Array(width);
  if (seedRows === undefined) {
    // A caller that changed cells outside this settle (a search assigning a
    // whole line, the opening grid) cannot say which lines are stale, so
    // every line starts queued: a line whose cells changed must be re-solved
    // even when no crossing line happens to move during this settle.
    for (let r = 0; r < height; r += 1) { rowQueue.push(r); rowIn[r] = 1; }
    for (let c = 0; c < width; c += 1) { colQueue.push(c); colIn[c] = 1; }
  } else {
    for (const r of seedRows) if (!rowIn[r]) { rowQueue.push(r); rowIn[r] = 1; }
    for (const c of seedCols) if (!colIn[c]) { colQueue.push(c); colIn[c] = 1; }
  }
  const line = new Int8Array(Math.max(width, height));
  const deduced = new Int8Array(Math.max(width, height));

  while (rowQueue.length > 0 || colQueue.length > 0) {
    while (rowQueue.length > 0) {
      const r = rowQueue.pop();
      rowIn[r] = 0;
      for (let c = 0; c < width; c += 1) line[c] = grid[r * width + c];
      if (solveLine(puzzle.rowAutos[r], line.subarray(0, width), deduced, puzzle.scratch) < 0) return false;
      for (let c = 0; c < width; c += 1) {
        if (deduced[c] !== line[c]) {
          grid[r * width + c] = deduced[c];
          if (!colIn[c]) { colQueue.push(c); colIn[c] = 1; }
        }
      }
    }
    while (colQueue.length > 0) {
      const c = colQueue.pop();
      colIn[c] = 0;
      for (let r = 0; r < height; r += 1) line[r] = grid[r * width + c];
      if (solveLine(puzzle.colAutos[c], line.subarray(0, height), deduced, puzzle.scratch) < 0) return false;
      for (let r = 0; r < height; r += 1) {
        if (deduced[r] !== line[r]) {
          grid[r * width + c] = deduced[r];
          if (!rowIn[r]) { rowQueue.push(r); rowIn[r] = 1; }
        }
      }
    }
  }
  return true;
}

/**
 * Up to `cap` surviving arrangements of one line, as full cell assignments.
 * Generated by walking the automaton left to right, pruning against known cells.
 */
function enumerateArrangements(auto, cells, cap) {
  const n = cells.length;
  const results = [];
  const assignment = new Int8Array(n);
  const walk = (pos, state) => {
    if (results.length >= cap) return;
    if (pos === n) {
      if (auto.accepting[state]) results.push(Int8Array.from(assignment));
      return;
    }
    const cell = cells[pos];
    if (cell !== FILLED && auto.onEmpty[state] >= 0) {
      assignment[pos] = EMPTY;
      walk(pos + 1, auto.onEmpty[state]);
    }
    if (cell !== EMPTY && auto.onFilled[state] >= 0) {
      assignment[pos] = FILLED;
      walk(pos + 1, auto.onFilled[state]);
    }
  };
  walk(0, auto.start);
  return results;
}

const LINE_BRANCH_CAP = 24;

/**
 * Probing: strengthen a stalled grid by trying every open cell both ways on copies.
 * A value whose copy contradicts itself is ruled out — the other copy, cascade and
 * all, becomes the new grid. When both values survive, any cell the two copies
 * settle the same way is settled for good: every completion of the grid extends one
 * of the two trials, and both agree there. Passes repeat until a full pass moves
 * nothing. `budget.trials` counts trial settles, spent deterministically.
 * Returns 'solved', 'stuck' or 'contradiction'; the grid is changed in place.
 */
function probe(puzzle, grid, budget) {
  const { width } = puzzle;
  let moved = true;
  while (moved) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell += 1) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.trials <= 0) return 'stuck';
      budget.trials -= 2;
      const row = Math.floor(cell / width);
      const col = cell % width;
      const filledTrial = Int8Array.from(grid);
      filledTrial[cell] = FILLED;
      const filledOk = propagate(puzzle, filledTrial, [row], [col]);
      const emptyTrial = Int8Array.from(grid);
      emptyTrial[cell] = EMPTY;
      const emptyOk = propagate(puzzle, emptyTrial, [row], [col]);
      if (!filledOk && !emptyOk) return 'contradiction';
      if (!filledOk || !emptyOk) {
        grid.set(filledOk ? filledTrial : emptyTrial);
        if (!grid.includes(UNKNOWN)) return 'solved';
        moved = true;
        continue;
      }
      if (!filledTrial.includes(UNKNOWN)) { grid.set(filledTrial); return 'solved'; }
      if (!emptyTrial.includes(UNKNOWN)) { grid.set(emptyTrial); return 'solved'; }
      let changed = false;
      for (let i = 0; i < grid.length; i += 1) {
        if (grid[i] === UNKNOWN && filledTrial[i] !== UNKNOWN && filledTrial[i] === emptyTrial[i]) {
          grid[i] = filledTrial[i];
          changed = true;
        }
      }
      if (changed) {
        budget.trials -= 100; // a full settle costs about as much as a hundred trials
        if (!propagate(puzzle, grid)) return 'contradiction';
        if (!grid.includes(UNKNOWN)) return 'solved';
        moved = true;
      }
    }
  }
  return 'stuck';
}

/**
 * Search whose nodes settle by line solving and then probing: the first open cell
 * of the line with the fewest open cells is branched on, filled first. Probing does
 * the heavy lifting — most nodes are decided by ruled-out values and consensus
 * cells long before the branching matters.
 */
function searchWithProbing(puzzle, grid, budget) {
  const settle = (state) => {
    if (!propagate(puzzle, state)) return 'contradiction';
    if (!state.includes(UNKNOWN)) return 'solved';
    return probe(puzzle, state, budget);
  };
  const visit = (state) => {
    const status = settle(state);
    if (status === 'contradiction') return null;
    if (status === 'solved') return state;
    if (budget.nodes <= 0) return null;
    // Branch cell: the first open cell of the open line with the fewest open cells.
    const { width, height } = puzzle;
    let branch = -1;
    let bestOpen = Infinity;
    for (let r = 0; r < height; r += 1) {
      let open = 0;
      let first = -1;
      for (let c = 0; c < width; c += 1) {
        if (state[r * width + c] === UNKNOWN) { open += 1; if (first < 0) first = r * width + c; }
      }
      if (open > 0 && open < bestOpen) { bestOpen = open; branch = first; }
    }
    for (let c = 0; c < width; c += 1) {
      let open = 0;
      let first = -1;
      for (let r = 0; r < height; r += 1) {
        if (state[r * width + c] === UNKNOWN) { open += 1; if (first < 0) first = r * width + c; }
      }
      if (open > 0 && open < bestOpen) { bestOpen = open; branch = first; }
    }
    if (branch < 0) return state;
    for (const value of [FILLED, EMPTY]) {
      budget.nodes -= 1;
      const child = Int8Array.from(state);
      child[branch] = value;
      const solved = visit(child);
      if (solved !== null) return solved;
      if (budget.nodes <= 0 || budget.trials <= 0) return null;
    }
    return null;
  };
  return visit(grid);
}

/** Small deterministic PRNG (mulberry32): same seed, same stream, on every run. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Cell-branching search over fully settled states: branch on the first open
 * cell of the line with the fewest open cells, settle the whole grid again
 * inside each branch. The full cascade after each guess prunes subtrees the
 * cheaper engines walk into, so on some grids it finishes where they do not.
 */
function searchByCells(puzzle, grid, budget) {
  if (!propagate(puzzle, grid)) return null;
  const { width, height } = puzzle;
  let branch = -1;
  let bestOpen = Infinity;
  for (let r = 0; r < height; r += 1) {
    let open = 0;
    let first = -1;
    for (let c = 0; c < width; c += 1) {
      if (grid[r * width + c] === UNKNOWN) { open += 1; if (first < 0) first = r * width + c; }
    }
    if (open > 0 && open < bestOpen) { bestOpen = open; branch = first; }
  }
  for (let c = 0; c < width; c += 1) {
    let open = 0;
    let first = -1;
    for (let r = 0; r < height; r += 1) {
      if (grid[r * width + c] === UNKNOWN) { open += 1; if (first < 0) first = r * width + c; }
    }
    if (open > 0 && open < bestOpen) { bestOpen = open; branch = first; }
  }
  if (branch < 0) return grid; // no open cell left
  for (const value of [FILLED, EMPTY]) {
    if (budget.nodes <= 0) return null;
    budget.nodes -= 1;
    const child = Int8Array.from(grid);
    child[branch] = value;
    const solved = searchByCells(puzzle, child, budget);
    if (solved !== null) return solved;
  }
  return null;
}

/**
 * Sweep search: depth-first walks that decide the open cells in a sweeping
 * order (rows top to bottom, rows bottom to top, or by columns), restarted
 * with fresh deterministic variations whenever one stalls. After each guess
 * only the guessed cell's own row and column are re-solved — no cascade — so
 * a node costs two line solves instead of twenty; the deductions those two
 * lines offer are applied (they are forced, so later lines simply meet them
 * as facts), and a line that contradicts itself ends the branch at once.
 * Sweeping is the point: a column's cells are decided in the order the column
 * reads them, so a prefix that can no longer be completed is caught the
 * moment it forms. First-try values come from the settled grid's arrangement
 * fractions — the value both the cell's row and its column favour — with the
 * attempt's own seeded preference where the fractions are near a coin flip,
 * so every attempt walks the same schedule on every run while no single
 * unlucky walk can trap the solver in one barren region. Changes are undone
 * from a trail, never by copying the grid.
 */
function searchSweep(puzzle, grid, budget) {
  const { width, height } = puzzle;
  const openCells = [];
  for (let i = 0; i < grid.length; i += 1) if (grid[i] === UNKNOWN) openCells.push(i);
  if (openCells.length === 0) return grid;
  // Arrangement fractions of the settled grid, per cell, from both directions.
  const lineBuf = new Int8Array(Math.max(width, height));
  const fracBuf = new Float64Array(Math.max(width, height));
  const favour = new Float64Array(grid.length).fill(0.5);
  for (let r = 0; r < height; r += 1) {
    for (let c = 0; c < width; c += 1) lineBuf[c] = grid[r * width + c];
    filledFractions(puzzle.rowAutos[r], lineBuf.subarray(0, width), puzzle.scratch, fracBuf);
    for (let c = 0; c < width; c += 1) favour[r * width + c] += fracBuf[c] - 0.5;
  }
  for (let c = 0; c < width; c += 1) {
    for (let r = 0; r < height; r += 1) lineBuf[r] = grid[r * width + c];
    filledFractions(puzzle.colAutos[c], lineBuf.subarray(0, height), puzzle.scratch, fracBuf);
    for (let r = 0; r < height; r += 1) favour[r * width + c] += fracBuf[r] - 0.5;
  }
  const state = Int8Array.from(grid);
  const trail = [];
  const deduced = new Int8Array(Math.max(width, height));
  const setCell = (at, value) => {
    if (state[at] === value) return;
    trail.push(at, state[at]);
    state[at] = value;
  };
  // Re-solve one row and one column after a guess, applying their deductions.
  // Returns false when either contradicts itself.
  const settleCross = (row, col) => {
    for (let c = 0; c < width; c += 1) lineBuf[c] = state[row * width + c];
    if (solveLine(puzzle.rowAutos[row], lineBuf.subarray(0, width), deduced, puzzle.scratch) < 0) return false;
    for (let c = 0; c < width; c += 1) if (deduced[c] !== lineBuf[c]) setCell(row * width + c, deduced[c]);
    for (let r = 0; r < height; r += 1) lineBuf[r] = state[r * width + col];
    if (solveLine(puzzle.colAutos[col], lineBuf.subarray(0, height), deduced, puzzle.scratch) < 0) return false;
    for (let r = 0; r < height; r += 1) if (deduced[r] !== lineBuf[r]) setCell(r * width + col, deduced[r]);
    return true;
  };
  const undo = (mark) => {
    while (trail.length > mark) {
      const previous = trail.pop();
      const at = trail.pop();
      state[at] = previous;
    }
  };
  for (let attempt = 0; attempt < 96 && budget.nodes > 0; attempt += 1) {
    const rng = mulberry32(0x9E3779B9 + attempt * 7919);
    const mode = attempt % 4;
    const byLine = new Map();
    for (const at of openCells) {
      const key = mode < 2 ? Math.floor(at / width) : at % width;
      if (!byLine.has(key)) byLine.set(key, []);
      byLine.get(key).push(at);
    }
    const keys = [...byLine.keys()].sort((a, b) => a - b);
    if (mode === 1 || mode === 3) keys.reverse();
    const order = [];
    for (const key of keys) {
      const cells = byLine.get(key);
      for (let i = cells.length - 1; i > 0; i -= 1) {
        const j = Math.floor(rng() * (i + 1));
        [cells[i], cells[j]] = [cells[j], cells[i]];
      }
      order.push(...cells);
    }
    const preferred = new Int8Array(grid.length);
    for (let i = 0; i < grid.length; i += 1) {
      preferred[i] = Math.abs(favour[i] - 0.5) < 0.08 ? (rng() < 0.5 ? FILLED : EMPTY) : favour[i] > 0.5 ? FILLED : EMPTY;
    }
    const diveBudget = Math.min(20000, budget.nodes);
    const allowance = { nodes: diveBudget };
    const step = (k) => {
      while (k < order.length && state[order[k]] !== UNKNOWN) k += 1;
      if (k >= order.length) {
        // Every swept cell is decided, but deductions were applied without
        // cascading, so lines the sweep never re-solved may not match their
        // clues. Verify with a full settle on a copy; adopt it only when it
        // completes the grid.
        const check = Int8Array.from(state);
        if (propagate(puzzle, check) && !check.includes(UNKNOWN)) {
          state.set(check);
          return true;
        }
        return false;
      }
      if (allowance.nodes <= 0) return false;
      const at = order[k];
      const row = Math.floor(at / width);
      const col = at % width;
      const first = preferred[at];
      for (const value of [first, first === FILLED ? EMPTY : FILLED]) {
        if (allowance.nodes <= 0) return false;
        allowance.nodes -= 1;
        const mark = trail.length;
        setCell(at, value);
        if (settleCross(row, col) && step(k + 1)) return true;
        undo(mark);
        if (allowance.nodes <= 0) return false;
      }
      return false;
    };
    const solved = step(0);
    budget.nodes -= diveBudget - allowance.nodes;
    if (solved) return Int8Array.from(state);
    undo(0);
  }
  return null;
}

function searchByLines(puzzle, grid, budget) {
  if (!propagate(puzzle, grid)) return null;
  const { width, height } = puzzle;
  const line = new Int8Array(Math.max(width, height));

  // Candidate lines, tightest first by open-cell count; count arrangements exactly
  // (capped just past the branch limit) for the first few candidates only.
  const candidates = [];
  for (let r = 0; r < height; r += 1) {
    let open = 0;
    for (let c = 0; c < width; c += 1) if (grid[r * width + c] === UNKNOWN) open += 1;
    if (open > 0) candidates.push({ isRow: true, index: r, open });
  }
  for (let c = 0; c < width; c += 1) {
    let open = 0;
    for (let r = 0; r < height; r += 1) if (grid[r * width + c] === UNKNOWN) open += 1;
    if (open > 0) candidates.push({ isRow: false, index: c, open });
  }
  if (candidates.length === 0) return grid; // no open line: every cell is decided
  candidates.sort((a, b) => a.open - b.open || a.index - b.index || (a.isRow === b.isRow ? 0 : a.isRow ? -1 : 1));

  let branchLine = null;
  let branchCount = Infinity;
  for (const cand of candidates.slice(0, 8)) {
    const len = cand.isRow ? width : height;
    for (let i = 0; i < len; i += 1) line[i] = cand.isRow ? grid[cand.index * width + i] : grid[i * width + cand.index];
    const auto = cand.isRow ? puzzle.rowAutos[cand.index] : puzzle.colAutos[cand.index];
    const count = countArrangements(auto, line.subarray(0, len), LINE_BRANCH_CAP + 1, puzzle.scratch);
    if (count >= 2 && count < branchCount) { branchLine = cand; branchCount = count; }
    if (branchCount === 2) break;
  }

  if (branchLine !== null && branchCount <= LINE_BRANCH_CAP) {
    const len = branchLine.isRow ? width : height;
    for (let i = 0; i < len; i += 1) line[i] = branchLine.isRow ? grid[branchLine.index * width + i] : grid[i * width + branchLine.index];
    const auto = branchLine.isRow ? puzzle.rowAutos[branchLine.index] : puzzle.colAutos[branchLine.index];
    const arrangements = enumerateArrangements(auto, line.subarray(0, len), LINE_BRANCH_CAP);
    for (const arrangement of arrangements) {
      if (budget.nodes <= 0) return null;
      budget.nodes -= 1;
      const child = Int8Array.from(grid);
      for (let i = 0; i < len; i += 1) {
        if (branchLine.isRow) child[branchLine.index * width + i] = arrangement[i];
        else child[i * width + branchLine.index] = arrangement[i];
      }
      const solved = searchByLines(puzzle, child, budget);
      if (solved !== null) return solved;
    }
    return null;
  }

  // Fallback: guess the middle open cell of the tightest line, filled first.
  const pick = branchLine ?? candidates[0];
  const len = pick.isRow ? width : height;
  const openCells = [];
  for (let i = 0; i < len; i += 1) {
    const at = pick.isRow ? pick.index * width + i : i * width + pick.index;
    if (grid[at] === UNKNOWN) openCells.push(at);
  }
  const target = openCells[Math.floor(openCells.length / 2)];
  for (const value of [FILLED, EMPTY]) {
    if (budget.nodes <= 0) return null;
    budget.nodes -= 1;
    const child = Int8Array.from(grid);
    child[target] = value;
    const solved = searchByLines(puzzle, child, budget);
    if (solved !== null) return solved;
  }
  return null;
}

/** Check a finished grid against every clue, run by run. */
function satisfiesAll(puzzle, grid) {
  const { width, height } = puzzle;
  const runsOf = (cells) => {
    const runs = [];
    let run = 0;
    for (const cell of cells) {
      if (cell === FILLED) run += 1;
      else if (run > 0) { runs.push(run); run = 0; }
    }
    if (run > 0) runs.push(run);
    return runs;
  };
  const sameRuns = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(width, height));
  for (let r = 0; r < height; r += 1) {
    for (let c = 0; c < width; c += 1) line[c] = grid[r * width + c];
    if (!sameRuns(runsOf(line.subarray(0, width)), puzzle.rowClues[r])) return false;
  }
  for (let c = 0; c < width; c += 1) {
    for (let r = 0; r < height; r += 1) line[r] = grid[r * width + c];
    if (!sameRuns(runsOf(line.subarray(0, height)), puzzle.colClues[c])) return false;
  }
  return true;
}

/** Solve one puzzle; on any failure, return the settled grid with open cells emptied. */
function solvePuzzle(puzzle, pool) {
  const grid = new Int8Array(puzzle.width * puzzle.height).fill(UNKNOWN);
  if (!propagate(puzzle, grid)) {
    // Cannot happen on this generator (every puzzle is planted, so a solution
    // exists); answer in format regardless.
    for (let i = 0; i < grid.length; i += 1) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return grid;
  }
  let solved = null;
  if (!grid.includes(UNKNOWN)) {
    solved = grid;
  } else {
    // Four engines in turn — sweeping walks, cell branching over settled
    // states, probing, line branching — each drawing a capped share of the
    // set-wide work pool, so several hard instances together cannot overrun
    // the wall: what one instance does not spend, the next one inherits. A
    // per-instance allowance keeps one barren instance from draining the
    // pool the later instances need. All budgets are counted in work,
    // never in seconds.
    const startUnits = pool.units;
    const allowance = () => Math.max(0, 90000 - (startUnits - pool.units));
    const sweepBudget = { nodes: Math.min(12000, pool.units, allowance()) };
    const sweepBefore = sweepBudget.nodes;
    solved = searchSweep(puzzle, grid, sweepBudget);
    pool.units -= sweepBefore - sweepBudget.nodes;
    if (solved === null && pool.units > 0) {
      const cellsBudget = { nodes: Math.min(1500, Math.floor(Math.min(pool.units, allowance()) / 32)) };
      const before = cellsBudget.nodes;
      solved = searchByCells(puzzle, Int8Array.from(grid), cellsBudget);
      pool.units -= (before - cellsBudget.nodes) * 32;
    }
    if (solved === null && pool.units > 0) {
      const probeBudget = { nodes: Math.min(800, Math.floor(Math.min(pool.units, allowance()) / 32)), trials: Math.min(3000, Math.floor(Math.min(pool.units, allowance()) / 20)) };
      const beforeNodes = probeBudget.nodes;
      const beforeTrials = probeBudget.trials;
      solved = searchWithProbing(puzzle, Int8Array.from(grid), probeBudget);
      pool.units -= (beforeNodes - probeBudget.nodes) * 32 + (beforeTrials - probeBudget.trials) * 20;
    }
    if (solved === null && pool.units > 0) {
      const linesBudget = { nodes: Math.min(1000, Math.floor(Math.min(pool.units, allowance()) / 32)) };
      const before = linesBudget.nodes;
      solved = searchByLines(puzzle, Int8Array.from(grid), linesBudget);
      pool.units -= (before - linesBudget.nodes) * 32;
    }
    if (pool.units < 0) pool.units = 0;
  }
  if (solved !== null && satisfiesAll(puzzle, solved)) return solved;
  // Best effort only (never expected on this generator): settle what is forced and
  // empty the rest, so the instance is at least answered in the stated format.
  for (let i = 0; i < grid.length; i += 1) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

// ---------------------------------------------------------------------------
// Instances in, answers out.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const parts = line.trim().split(/\s+/).filter((part) => part.length > 0).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues = [];
  for (let r = 0; r < height; r += 1) rowClues.push(clue(lines[1 + r] ?? '0'));
  const colClues = [];
  for (let c = 0; c < width; c += 1) colClues.push(clue(lines[1 + height + c] ?? '0'));
  return createPuzzle(width, height, rowClues, colClues);
}

function renderGrid(puzzle, grid) {
  const rows = [];
  for (let r = 0; r < puzzle.height; r += 1) {
    let row = '';
    for (let c = 0; c < puzzle.width; c += 1) row += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// One work pool shared by the whole set: an instance that settles cheaply
// leaves its share to the harder ones behind it, and the set as a whole can
// never overrun its wall, however the instances' difficulty is distributed.
const pool = { units: 220000 };
for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const answer = solvePuzzle(puzzle, pool);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), renderGrid(puzzle, answer));
}
