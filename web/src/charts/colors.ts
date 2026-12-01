/**
 * Colour ramps for charts (D-15), from the validated palette:
 *   sequential (magnitude, e.g. attention probabilities): one blue hue, light → dark;
 *   diverging (signed values, e.g. activations): blue ← neutral grey → red.
 * Dark mode has its own steps (near zero recedes into the dark surface).
 * Interpolation happens in OKLab, so equal steps look equally different.
 */
import { useEffect, useState } from 'react';

type RGB = [number, number, number];

const hex = (h: string): RGB => [1, 3, 5].map((i) => Number.parseInt(h.slice(i, i + 2), 16)) as RGB;
const toLinear = (c: number) => {
  const x = c / 255;
  return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4;
};
const fromLinear = (x: number) => {
  const c = x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055;
  return Math.round(Math.min(1, Math.max(0, c)) * 255);
};

function toOklab([r, g, b]: RGB): RGB {
  const [R, G, B] = [toLinear(r), toLinear(g), toLinear(b)];
  const l = Math.cbrt(0.4122214708 * R + 0.5363325363 * G + 0.0514459929 * B);
  const m = Math.cbrt(0.2119034982 * R + 0.6806995451 * G + 0.1073969566 * B);
  const s = Math.cbrt(0.0883024619 * R + 0.2817188376 * G + 0.6299787005 * B);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function fromOklab([L, a, b]: RGB): RGB {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [
    fromLinear(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    fromLinear(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    fromLinear(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}

/** A function from t ∈ [0, 1] to an RGB colour through the given stops, precomputed in 256 steps. */
function ramp(stops: string[]): (t: number) => RGB {
  const labs = stops.map((s) => toOklab(hex(s)));
  const table: RGB[] = Array.from({ length: 256 }, (_, i) => {
    const x = (i / 255) * (labs.length - 1);
    const k = Math.min(labs.length - 2, Math.floor(x));
    const f = x - k;
    const [a, b] = [labs[k] as RGB, labs[k + 1] as RGB];
    return fromOklab([
      a[0] + (b[0] - a[0]) * f,
      a[1] + (b[1] - a[1]) * f,
      a[2] + (b[2] - a[2]) * f,
    ]);
  });
  return (t) => table[Math.round(Math.min(1, Math.max(0, t)) * 255)] as RGB;
}

const SEQUENTIAL = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];

export const RAMPS = {
  light: {
    // Step 100 (lightest) means "near zero", receding towards the white surface.
    sequential: ramp(SEQUENTIAL),
    // Blue pole, neutral grey midpoint, red pole (equal arms).
    diverging: ramp(['#1757ac', '#efefef', '#ec4647']),
  },
  dark: {
    // Reversed: near zero is the darkest step, close to the dark surface.
    sequential: ramp([...SEQUENTIAL].reverse()),
    diverging: ramp(['#338ced', '#383838', '#eb6263']),
  },
};

export const css = ([r, g, b]: RGB) => `rgb(${r} ${g} ${b})`;

/** Whether the page is currently dark (the theme setting, or the OS preference for "system"). */
export function useDark(): boolean {
  const query = '(prefers-color-scheme: dark)';
  const read = () => {
    const forced = document.documentElement.dataset.theme;
    return forced ? forced === 'dark' : matchMedia(query).matches;
  };
  const [dark, setDark] = useState(read);
  useEffect(() => {
    const update = () => setDark(read());
    const media = matchMedia(query);
    media.addEventListener('change', update);
    const observer = new MutationObserver(update);
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
    return () => {
      media.removeEventListener('change', update);
      observer.disconnect();
    };
  });
  return dark;
}
