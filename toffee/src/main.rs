use std::sync::{Arc, Mutex};
use std::io::Write;
use std::thread;
use std::time::Duration;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rustfft::{FftPlanner, num_complex::Complex};

const FFT_SIZE: usize = 2048;
const BANDS: usize = 64;
const ATTACK: f32 = 0.6;       // how fast bars rise toward a louder value
const DECAY: f32 = 0.12;       // how slowly they fall back down
const PEAK_DECAY: f32 = 0.995; // auto-gain: how fast the normalizer adapts

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let samples = Arc::new(Mutex::new(vec![0.0f32; FFT_SIZE]));

    let host = cpal::default_host();
    let device = host.default_input_device().expect("no input device found");
    println!("Using the default input device");

    let config = device.default_input_config()?;
    println!("Input config: {:?}", config);
    let channels = config.channels() as usize;

    let samples_cb = Arc::clone(&samples);

    let stream = device.build_input_stream(
        config.config(),
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            let mut buf = samples_cb.lock().unwrap();
            for frame in data.chunks(channels) {
                let mono = frame.iter().sum::<f32>() / channels as f32;
                buf.push(mono);
            }
            let len = buf.len();
            if len > FFT_SIZE {
                buf.drain(0..len - FFT_SIZE);
            }
        },
        |e| eprintln!("stream error: {e}"),
        None,
    )?;

    stream.play()?;

    let window: Vec<f32> = (0..FFT_SIZE)
        .map(|i| (std::f32::consts::PI * i as f32 / (FFT_SIZE as f32 - 1.0)).sin().powi(2))
        .collect();

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(FFT_SIZE);
    let bars = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];
    let stdout = std::io::stdout();

    // State that persists across frames:
    let mut smoothed = vec![0.0f32; BANDS]; // per-band displayed level
    let mut peak = 1e-6f32;                 // rolling loudness reference for auto-gain

    loop {
        thread::sleep(Duration::from_millis(16)); // ~60 fps

        let mut buffer: Vec<Complex<f32>> = {
            let buf = samples.lock().unwrap();
            buf.iter()
                .zip(&window)
                .map(|(s, w)| Complex { re: s * w, im: 0.0 })
                .collect()
        };

        fft.process(&mut buffer);

        let half = FFT_SIZE / 2;
        let mags: Vec<f32> = buffer[..half].iter().map(|c| c.norm()).collect();

        // First pass: raw energy per band + the loudest band this frame.
        let mut energies = [0.0f32; BANDS];
        let mut frame_max = 0.0f32;
        for b in 0..BANDS {
            let lo = band_edge(b, BANDS, half);
            let hi = band_edge(b + 1, BANDS, half).max(lo + 1);
            let e = mags[lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
            energies[b] = e;
            frame_max = frame_max.max(e);
        }

        // Auto-gain: track the recent peak so loud and quiet passages both fill the meter.
        peak = peak.max(frame_max).max(1e-6);

        // Second pass: normalize, shape perceptually, then smooth with attack/decay.
        let mut line = String::with_capacity(BANDS * 24);
        for b in 0..BANDS {
            let norm = (energies[b] / peak).clamp(0.0, 1.0).powf(0.6);
            let coeff = if norm > smoothed[b] { ATTACK } else { DECAY };
            smoothed[b] += (norm - smoothed[b]) * coeff;

            let level = smoothed[b];
            let idx = (level * (bars.len() as f32 - 1.0)).round() as usize;
            let (r, g, bl) = color_for(level);
            line.push_str(&format!("\x1b[38;2;{r};{g};{bl}m{}", bars[idx]));
        }
        line.push_str("\x1b[0m");

        peak *= PEAK_DECAY; // let the reference drift down so quiet sections recover

        print!("\r{line}");
        stdout.lock().flush().ok();
    }
}

fn band_edge(b: usize, bands: usize, half: usize) -> usize {
    let t = b as f32 / bands as f32;
    let f = (half as f32).powf(t);
    (f as usize).min(half - 1)
}

fn color_for(level: f32) -> (u8, u8, u8) {
    // Indigo when quiet, hot magenta when loud.
    let (r0, g0, b0) = (60.0, 40.0, 180.0);
    let (r1, g1, b1) = (255.0, 60.0, 160.0);
    let t = level;
    (
        (r0 + (r1 - r0) * t) as u8,
        (g0 + (g1 - g0) * t) as u8,
        (b0 + (b1 - b0) * t) as u8,
    )
}
