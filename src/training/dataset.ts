/**
 * Dataset preparation helpers (issue 501 extends this file).
 */

export interface TrainValSplit {
  train: string;
  val: string;
  /** Index in the original text where the validation part starts. */
  splitIndex: number;
}

/**
 * Hold out the tail of a text for validation.
 *
 * The cut is moved forward to just after the next newline, so no line is
 * split between the two parts. Train and validation must be separated before
 * anything is learned from the text, including the tokenizer (spec §7.2).
 */
export function splitTrainVal(text: string, valFraction = 0.1): TrainValSplit {
  if (!(valFraction > 0 && valFraction < 1)) {
    throw new RangeError(`valFraction must be between 0 and 1, got ${valFraction}`);
  }
  const target = Math.floor(text.length * (1 - valFraction));
  const newline = text.indexOf('\n', target);
  const splitIndex = newline === -1 ? target : newline + 1;
  return { train: text.slice(0, splitIndex), val: text.slice(splitIndex), splitIndex };
}
