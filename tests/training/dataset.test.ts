import { describe, expect, it } from 'vitest';
import { trainBpe } from '../../src/tokenizer/bpe-train';
import { END_OF_TEXT, Tokenizer } from '../../src/tokenizer/tokenizer';
import {
  cleanText,
  prepareDataset,
  splitDocuments,
  splitTrainVal,
} from '../../src/training/dataset';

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

// Written as code points so the two forms of "é" stay visible in the source.
const COMBINING_ACUTE = String.fromCodePoint(0x301); // e + this = é (decomposed)
const E_ACUTE = String.fromCodePoint(0xe9); // é as one code point (precomposed, NFC)

describe('cleanText', () => {
  it('normalizes newlines, strips control characters, applies NFC and collapses blank lines', () => {
    const raw = `a\r\nb\rc\u0000d\u0007\te\u0085f cafe${COMBINING_ACUTE}\n\n\n\n\n\ng`;
    expect(cleanText(raw)).toBe(`a\nb\ncd\tef caf${E_ACUTE}\n\n\ng`);
  });

  it('applies only the rules that are switched on', () => {
    expect(cleanText('a\r\nb', { normalizeNewlines: false })).toBe('a\r\nb'.replace('\r', '')); // \r is a control char
    expect(cleanText('a\r\nb', { normalizeNewlines: false, stripControl: false })).toBe('a\r\nb');
    expect(cleanText(`e${COMBINING_ACUTE}`, { nfc: false })).toBe(`e${COMBINING_ACUTE}`);
    expect(cleanText('a\n\n\n\n\nb', { collapseBlankLines: false })).toBe('a\n\n\n\n\nb');
    expect(cleanText('x\n\n\ny')).toBe('x\n\n\ny'); // two blank lines are kept
  });
});

describe('splitDocuments', () => {
  it('holds out whole documents from the end until they reach the fraction', () => {
    const docs = ['aaaa', 'bbbb', 'cc', 'dd']; // 12 chars
    expect(splitDocuments(docs, 0.25)).toEqual({ train: ['aaaa', 'bbbb'], val: ['cc', 'dd'] });
    expect(splitDocuments(docs, 0.1)).toEqual({ train: ['aaaa', 'bbbb', 'cc'], val: ['dd'] });
  });

  it('always keeps at least one training document', () => {
    expect(splitDocuments(['a', 'b'], 0.99)).toEqual({ train: ['a'], val: ['b'] });
    expect(() => splitDocuments(['only'], 0.1)).toThrow(/at least 2 documents/);
  });
});

describe('prepareDataset', () => {
  const sentence = 'The king walked to the castle, and the queen followed him home.\n';
  const marker = ' Zyxwvutsrqp';

  it('never lets the validation text reach the tokenizer', () => {
    // The marker appears many times, but only in the held-out tail.
    const text = sentence.repeat(200) + `${marker}\n`.repeat(30);
    const { tokenizer, valText } = prepareDataset(text, { vocabSize: 400, valFraction: 0.1 });
    expect(valText).toContain(marker.trim());
    // A tokenizer trained on the full text (the leak we must avoid) learns the marker as a token or two.
    const leaky = new Tokenizer(trainBpe(text, { vocabSize: 400, specialTokens: [END_OF_TEXT] }));
    expect(leaky.encode(marker).length).toBeLessThanOrEqual(2);
    // Ours has never seen it, so it falls back to small pieces.
    expect(tokenizer.encode(marker).length).toBeGreaterThanOrEqual(6);
  });

  it('encodes each split so that decoding gives back exactly the cleaned text', () => {
    const raw = `${sentence.repeat(50)}\r\nThe end.\r\n`;
    const { tokenizer, trainIds, valIds, trainText, valText } = prepareDataset(raw, {
      vocabSize: 300,
    });
    expect(tokenizer.decode(Array.from(trainIds))).toBe(trainText);
    expect(tokenizer.decode(Array.from(valIds))).toBe(valText);
    expect(trainText + valText).toBe(cleanText(raw));
    expect(splitTrainVal(cleanText(raw), 0.1).train).toBe(trainText);
  });

  it('joins documents with <|endoftext|> and holds out whole documents', () => {
    const docs = Array.from({ length: 10 }, (_, i) => `Document ${i}: ${sentence.repeat(3)}`);
    const { tokenizer, trainIds, valIds, info } = prepareDataset(docs.join('\n===\n'), {
      vocabSize: 300,
      documentSeparator: '\n===\n',
    });
    expect(info).toMatchObject({ mode: 'documents', trainDocuments: 9, valDocuments: 1 });
    const eot = tokenizer.eotId as number;
    expect(Array.from(trainIds).filter((id) => id === eot)).toHaveLength(8);
    expect(Array.from(valIds)).not.toContain(eot);
    expect(tokenizer.decode(Array.from(valIds))).toBe(docs[9]);
  });

  it('holds out exactly the last N documents with valDocuments, whatever their size', () => {
    // Uneven sizes: a 10% character share would take one or three documents, not two.
    const docs = Array.from(
      { length: 6 },
      (_, i) => `Doc ${i}: ${sentence.repeat(i === 5 ? 1 : 6)}`,
    );
    const { tokenizer, valIds, info } = prepareDataset(docs.join('\n===\n'), {
      vocabSize: 300,
      documentSeparator: '\n===\n',
      valDocuments: 2,
    });
    expect(info).toMatchObject({ trainDocuments: 4, valDocuments: 2 });
    expect(tokenizer.decode(Array.from(valIds))).toBe(`${docs[4]}<|endoftext|>${docs[5]}`);
    const share = ((docs[4] as string).length + (docs[5] as string).length) / docs.join('').length;
    expect(info.valShare).toBeCloseTo(share, 12);
    expect(() =>
      prepareDataset(docs.join('\n===\n'), {
        vocabSize: 300,
        documentSeparator: '\n===\n',
        valDocuments: 6,
      }),
    ).toThrow(/valDocuments must be 1..5/);
    expect(() => prepareDataset('no documents', { vocabSize: 300, valDocuments: 1 })).toThrow(
      /needs a documentSeparator/,
    );
  });

  it('reuses a given tokenizer and is deterministic', () => {
    const text = sentence.repeat(40);
    const first = prepareDataset(text, { vocabSize: 300 });
    const reused = prepareDataset(text, { tokenizer: first.tokenizer });
    expect(reused.tokenizer).toBe(first.tokenizer);
    expect(Array.from(reused.trainIds)).toEqual(Array.from(first.trainIds));
    expect(Array.from(prepareDataset(text, { vocabSize: 300 }).trainIds)).toEqual(
      Array.from(first.trainIds),
    );
    expect(() => prepareDataset(text, {})).toThrow(/pass vocabSize or a tokenizer/);
  });
});
