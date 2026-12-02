/**
 * Dataset preparation (spec §7.2): clean the text, split it into training and
 * validation parts *before* learning anything from it, train the tokenizer on
 * the training part only, and encode both parts as token ids.
 */
import { trainBpe } from '../tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../tokenizer/tokenizer';
import { MAX_VOCAB_SIZE } from '../tokenizer/vocab';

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

/**
 * Hold out whole documents for validation: documents are taken from the end
 * until they hold at least `valFraction` of the characters. Use this for
 * corpora of many separate texts, so no document is split in half.
 */
export function splitDocuments(
  documents: readonly string[],
  valFraction = 0.1,
): { train: string[]; val: string[] } {
  if (!(valFraction > 0 && valFraction < 1)) {
    throw new RangeError(`valFraction must be between 0 and 1, got ${valFraction}`);
  }
  if (documents.length < 2) throw new RangeError('splitDocuments: need at least 2 documents');
  const total = documents.reduce((n, d) => n + d.length, 0);
  let valChars = 0;
  let cut = documents.length;
  while (cut > 1 && valChars < valFraction * total) {
    cut--;
    valChars += (documents[cut] as string).length;
  }
  return { train: documents.slice(0, cut), val: documents.slice(cut) };
}

export interface CleanOptions {
  /** Turn \r\n and lone \r into \n. Default true. */
  normalizeNewlines?: boolean;
  /** Remove control characters other than \n and \t. Default true. */
  stripControl?: boolean;
  /** Unicode NFC normalization (one code point per accented letter; see pretokenize.ts). Default true. */
  nfc?: boolean;
  /** Shorten runs of 3+ blank lines to 2. Default true. */
  collapseBlankLines?: boolean;
}

/** Clean raw text. Each rule can be switched off; the options used are recorded in the manifest. */
export function cleanText(text: string, options: CleanOptions = {}): string {
  const {
    normalizeNewlines = true,
    stripControl = true,
    nfc = true,
    collapseBlankLines = true,
  } = options;
  let t = text;
  if (normalizeNewlines) t = t.replace(/\r\n?/g, '\n');
  // biome-ignore lint/suspicious/noControlCharactersInRegex: matching control characters is the point
  if (stripControl) t = t.replace(/[\u0000-\u0008\u000B-\u001F\u007F-\u009F]/g, '');
  if (nfc) t = t.normalize('NFC');
  if (collapseBlankLines) t = t.replace(/\n{4,}/g, '\n\n\n');
  return t;
}

export interface PrepareOptions {
  /** Vocabulary size when training a new tokenizer (including <|endoftext|>). */
  vocabSize?: number;
  /** Use this tokenizer instead of training one. */
  tokenizer?: Tokenizer;
  valFraction?: number;
  clean?: CleanOptions;
  /**
   * If given, the text is a corpus of documents separated by this string:
   * validation holds whole documents, and documents are joined with
   * <|endoftext|> tokens. Otherwise the text is one document and the tail is held out.
   */
  documentSeparator?: string;
  /**
   * With `documentSeparator`: hold out exactly the last N documents (instead
   * of as many as `valFraction` of the characters needs), e.g. a chosen set of
   * books placed at the end of a corpus (issue 903).
   */
  valDocuments?: number;
}

export interface PreparedDataset {
  tokenizer: Tokenizer;
  trainIds: Uint16Array;
  valIds: Uint16Array;
  /** The cleaned text each split encodes; documents are joined with "<|endoftext|>". decode(ids) equals it. */
  trainText: string;
  valText: string;
  info: {
    charsBefore: number;
    charsAfter: number;
    mode: 'tail' | 'documents';
    trainDocuments: number;
    valDocuments: number;
    /** Share of the cleaned documents' characters held out. */
    valShare: number;
  };
}

/** Clean → split → tokenizer (trained on the training part only) → encode. Pure. */
export function prepareDataset(rawText: string, options: PrepareOptions): PreparedDataset {
  const { valFraction = 0.1, clean = {}, documentSeparator, valDocuments } = options;
  if (valDocuments !== undefined && documentSeparator === undefined)
    throw new Error('prepareDataset: valDocuments needs a documentSeparator');
  const text = cleanText(rawText, clean);

  let trainDocs: string[];
  let valDocs: string[];
  if (documentSeparator !== undefined) {
    const docs = text.split(documentSeparator).filter((d) => d.length > 0);
    if (valDocuments !== undefined) {
      if (!(Number.isInteger(valDocuments) && valDocuments >= 1 && valDocuments < docs.length))
        throw new RangeError(`valDocuments must be 1..${docs.length - 1}, got ${valDocuments}`);
      trainDocs = docs.slice(0, docs.length - valDocuments);
      valDocs = docs.slice(docs.length - valDocuments);
    } else ({ train: trainDocs, val: valDocs } = splitDocuments(docs, valFraction));
  } else {
    const { train, val } = splitTrainVal(text, valFraction);
    trainDocs = [train];
    valDocs = [val];
  }

  let tokenizer = options.tokenizer;
  if (!tokenizer) {
    if (options.vocabSize === undefined)
      throw new Error('prepareDataset: pass vocabSize or a tokenizer');
    // Join documents with <|endoftext|>: trainBpe skips special tokens, so no merge crosses a document boundary.
    tokenizer = new Tokenizer(
      trainBpe(trainDocs.join(END_OF_TEXT), {
        vocabSize: options.vocabSize,
        specialTokens: [END_OF_TEXT],
      }),
    );
  }
  if (tokenizer.vocabSize > MAX_VOCAB_SIZE) {
    throw new RangeError(`vocabulary of ${tokenizer.vocabSize} doesn't fit in Uint16 token ids`);
  }
  const eot = tokenizer.eotId;
  if (eot === null && trainDocs.length + valDocs.length > 2) {
    throw new Error('prepareDataset: documents need a tokenizer with <|endoftext|>');
  }

  const tok = tokenizer;
  /** Encode documents (special-token text inside them stays plain text), joined by <|endoftext|>. */
  const encodeDocs = (docs: string[]): Uint16Array => {
    const ids: number[] = [];
    docs.forEach((doc, i) => {
      if (i > 0) ids.push(eot as number);
      for (const id of tok.encode(doc, { allowSpecial: false })) ids.push(id);
    });
    return Uint16Array.from(ids);
  };
  return {
    tokenizer,
    trainIds: encodeDocs(trainDocs),
    valIds: encodeDocs(valDocs),
    trainText: trainDocs.join(END_OF_TEXT),
    valText: valDocs.join(END_OF_TEXT),
    info: {
      charsBefore: rawText.length,
      charsAfter: text.length,
      mode: documentSeparator !== undefined ? 'documents' : 'tail',
      trainDocuments: trainDocs.length,
      valDocuments: valDocs.length,
      valShare:
        valDocs.reduce((n, d) => n + d.length, 0) /
        [...trainDocs, ...valDocs].reduce((n, d) => n + d.length, 0),
    },
  };
}
