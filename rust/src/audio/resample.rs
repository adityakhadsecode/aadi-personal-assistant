//! Streaming sample-rate conversion for mono f32 audio.
//!
//! Windowed-sinc (Kaiser) interpolation from a precomputed polyphase table,
//! linearly interpolated between phases, so any rate pair works (48k -> 16k for
//! the mic, 24k -> 48k for TTS, 44.1k for odd devices). Chunk boundaries do not
//! matter: feeding audio in pieces gives the same output as one big call.

const PHASES: usize = 256;
const ZERO_CROSSINGS: f64 = 16.0;
const KAISER_BETA: f64 = 8.0;
const ROLLOFF: f64 = 0.94;

pub struct Resampler {
    from: u32,
    to: u32,
    /// Input samples advanced per output sample.
    step: f64,
    /// Taps on each side of the centre (in input samples).
    half: usize,
    /// `(PHASES + 1)` rows of `2 * half` taps.
    table: Vec<f32>,
    hist: Vec<f32>,
    /// Position of the next output sample, as an index into `hist`.
    pos: f64,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        assert!(from > 0 && to > 0, "sample rates must be positive");
        let step = from as f64 / to as f64;
        // Cutoff in cycles per input sample, below the lower of the two Nyquists.
        let cutoff = 0.5 * ROLLOFF * (to as f64 / from as f64).min(1.0);
        let half = (ZERO_CROSSINGS / (2.0 * cutoff)).ceil() as usize;
        let taps = 2 * half;
        let mut table = vec![0f32; (PHASES + 1) * taps];
        for phase in 0..=PHASES {
            let frac = phase as f64 / PHASES as f64;
            for j in 0..taps {
                // Tap j multiplies input sample (centre + j + 1 - half).
                let d = (j as f64 + 1.0 - half as f64) - frac;
                table[phase * taps + j] = kernel(d, cutoff, half as f64) as f32;
            }
        }
        let mut r = Self { from, to, step, half, table, hist: Vec::new(), pos: 0.0 };
        r.reset();
        r
    }

    pub fn is_identity(&self) -> bool {
        self.from == self.to
    }

    /// Forget all history (after a flush): the next sample starts clean.
    pub fn reset(&mut self) {
        self.hist.clear();
        // `half` zeros of history so output time 0 lines up with input sample 0.
        self.hist.resize(self.half, 0.0);
        self.pos = self.half as f64;
    }

    /// Convert `input`, appending the result to `out`.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.is_identity() {
            out.extend_from_slice(input);
            return;
        }
        self.hist.extend_from_slice(input);
        let taps = 2 * self.half;
        loop {
            let centre = self.pos.floor() as usize;
            if centre + self.half >= self.hist.len() {
                break;
            }
            let frac = self.pos - centre as f64;
            let p = frac * PHASES as f64;
            let p0 = (p.floor() as usize).min(PHASES - 1);
            let w = (p - p0 as f64) as f32;
            let row0 = &self.table[p0 * taps..(p0 + 1) * taps];
            let row1 = &self.table[(p0 + 1) * taps..(p0 + 2) * taps];
            let window = &self.hist[centre + 1 - self.half..=centre + self.half];
            let mut acc = 0f32;
            for ((x, a), b) in window.iter().zip(row0).zip(row1) {
                acc += x * (a + (b - a) * w);
            }
            out.push(acc);
            self.pos += self.step;
        }
        // Drop history the next output no longer needs.
        let keep_from = (self.pos.floor() as usize + 1).saturating_sub(self.half);
        if keep_from > 0 {
            self.hist.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
    }

    /// Push out the samples still held back for look-ahead (end of a stream),
    /// then reset.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if !self.is_identity() {
            // Only emit outputs that fall inside the real input.
            let real_end = self.hist.len() as f64;
            let start = self.pos;
            let pad = vec![0f32; self.half + 1];
            let mut tail = Vec::new();
            self.process(&pad, &mut tail);
            let keep = (0..tail.len()).take_while(|&i| start + i as f64 * self.step < real_end).count();
            out.extend_from_slice(&tail[..keep]);
        }
        self.reset();
    }

    /// One-shot conversion of a whole clip.
    pub fn convert(from: u32, to: u32, input: &[f32]) -> Vec<f32> {
        let mut r = Self::new(from, to);
        let mut out = Vec::with_capacity((input.len() as f64 / r.step) as usize + 8);
        r.process(input, &mut out);
        r.finish(&mut out);
        out
    }
}

fn kernel(d: f64, cutoff: f64, half: f64) -> f64 {
    let x = d / half;
    if x.abs() >= 1.0 {
        return 0.0;
    }
    let arg = 2.0 * cutoff * d;
    let sinc = if arg.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * arg).sin() / (std::f64::consts::PI * arg) };
    let window = bessel_i0(KAISER_BETA * (1.0 - x * x).sqrt()) / bessel_i0(KAISER_BETA);
    2.0 * cutoff * sinc * window
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freq: f32, rate: u32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (i as f32 * freq * std::f32::consts::TAU / rate as f32).sin())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn keeps_a_tone_in_band_both_ways() {
        for (from, to) in [(48_000, 16_000), (24_000, 48_000), (44_100, 16_000), (16_000, 24_000)] {
            let out = Resampler::convert(from, to, &tone(1000.0, from, 1.0));
            let n = out.len();
            assert!((n as i64 - to as i64).abs() <= 2, "{from}->{to}: {n} samples");
            let level = rms(&out[n / 10..n * 9 / 10]);
            assert!((level - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01, "{from}->{to}: rms {level}");
        }
    }

    #[test]
    fn removes_what_the_new_rate_cannot_hold() {
        let out = Resampler::convert(48_000, 16_000, &tone(10_000.0, 48_000, 1.0));
        let n = out.len();
        assert!(rms(&out[n / 10..n * 9 / 10]) < 0.01);
    }

    #[test]
    fn chunking_does_not_change_the_output() {
        let input = tone(440.0, 48_000, 0.5);
        let whole = Resampler::convert(48_000, 16_000, &input);
        let mut r = Resampler::new(48_000, 16_000);
        let mut pieces = Vec::new();
        let mut i = 0;
        for size in [1usize, 7, 480, 3, 1000, 64].iter().cycle() {
            if i >= input.len() {
                break;
            }
            let end = (i + size).min(input.len());
            r.process(&input[i..end], &mut pieces);
            i = end;
        }
        r.finish(&mut pieces);
        assert_eq!(whole.len(), pieces.len());
        for (a, b) in whole.iter().zip(&pieces) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn same_rate_is_a_copy() {
        let input = tone(440.0, 16_000, 0.1);
        assert_eq!(Resampler::convert(16_000, 16_000, &input), input);
    }
}
