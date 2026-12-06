//! aadi-core: Aadi's real-time audio engine.
//!
//! `serve` runs the real-time loop: mic -> Silero VAD -> utterances to the brain,
//! TTS from the brain -> speaker, barge-in (flush + spoken cursor), the talk and
//! mute hotkeys and the tray icon. The other subcommands are hardware and model
//! checks.

mod activation;
mod audio;
mod config;
mod engine;
mod levels;
mod notch;
mod server;
mod ui;
mod vad;

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::Result;
use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(name = "aadi-core", version, about = "Aadi's real-time audio core")]
struct Cli {
    /// Path to config.toml (default: search from the current folder upward)
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run the audio engine and wait for aadi-brain on the [ipc] address
    Serve {
        /// Fake microphone for tests: "SECONDS:FILE.wav,..." (times count from
        /// when the brain connects)
        #[arg(long)]
        mic_script: Option<String>,
        /// Fake microphone the brain plays WAVs into (`test_say`); with
        /// --mic-script, mixed over that timeline
        #[arg(long)]
        mic_feed: bool,
        /// Don't open the speakers; consume audio on a real-time clock instead
        #[arg(long)]
        null_output: bool,
        /// With --null-output: record what would have been played to this WAV
        #[arg(long, requires = "null_output")]
        record_output: Option<PathBuf>,
        /// Exit when the brain disconnects
        #[arg(long)]
        once: bool,
        /// No tray icon and no global hotkeys (tests, or a second instance)
        #[arg(long)]
        headless: bool,
        /// Override [activation].mode: push_to_talk | always_on | wake_word
        #[arg(long)]
        mode: Option<config::Mode>,
        /// Scripted talk key for tests: "SECONDS:down|up|tap|mute,..." (times
        /// count from when the brain connects)
        #[arg(long)]
        key_script: Option<String>,
        /// Override [audio].input_device (part of a microphone's name)
        #[arg(long)]
        input: Option<String>,
        /// Override [audio].output_device (part of a speaker's name)
        #[arg(long)]
        output: Option<String>,
        /// Record everything the microphone hears (16 kHz, before the mic gate) to this WAV
        #[arg(long)]
        record_mic: Option<PathBuf>,
        /// Half duplex: speech over a reply never interrupts it (overrides [vad].barge_in)
        #[arg(long)]
        no_barge_in: bool,
        /// Turn off acoustic echo cancellation (overrides [audio].aec)
        #[arg(long)]
        no_aec: bool,
    },
    /// Run Silero VAD over a WAV file and print the utterances it finds
    Vad {
        wav: PathBuf,
        /// Treat the whole file as heard while Aadi talks: speech has to last
        /// [vad].barge_in_min_speech_ms to count (what a barge-in needs)
        #[arg(long)]
        over_reply: bool,
        /// Print JSON (events and per-frame speech probabilities) instead of text
        #[arg(long)]
        json: bool,
    },
    /// List microphones and speakers
    Devices,
    /// Show a live microphone level meter
    Meter {
        /// How long to run, in seconds
        #[arg(long, default_value_t = 5.0)]
        seconds: f32,
    },
    /// Play a test tone through the playback ring buffer; with --flush-after-ms,
    /// cut it off mid-way the way a barge-in would and report the latency
    Beep {
        #[arg(long, default_value_t = 440.0)]
        freq: f32,
        /// Tone length in milliseconds
        #[arg(long, default_value_t = 1500)]
        ms: u64,
        /// Flush the buffer this many ms after starting (simulated barge-in)
        #[arg(long)]
        flush_after_ms: Option<u64>,
        /// 0.0 to 1.0
        #[arg(long, default_value_t = 0.15)]
        volume: f32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (config, config_path) = config::load(cli.config.as_deref())?;

    // onnxruntime logs every session option at info level; keep it to warnings.
    let filter = EnvFilter::try_from_env("AADI_LOG")
        .unwrap_or_else(|_| EnvFilter::new(format!("{},ort=warn", config.logging.level)));
    tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).init();
    tracing::debug!("config: {}", config_path.display());

    match cli.command {
        Command::Serve {
            mic_script,
            mic_feed,
            null_output,
            record_output,
            once,
            headless,
            mode,
            key_script,
            input,
            output,
            record_mic,
            no_barge_in,
            no_aec,
        } => {
            let opts = ServeOptions {
                mic_script: if mic_feed { Some(mic_script.unwrap_or_default()) } else { mic_script },
                null_output,
                record_output,
                once,
                headless,
                mode,
                key_script,
                input,
                output,
                record_mic,
                no_barge_in,
                no_aec,
            };
            serve(&config, &config_path, opts)
        }
        Command::Vad { wav, over_reply, json } => vad_file(&config, &wav, over_reply, json),
        Command::Devices => audio::devices::print_devices(),
        Command::Meter { seconds } => meter(&config, seconds),
        Command::Beep { freq, ms, flush_after_ms, volume } => beep(&config, freq, ms, flush_after_ms, volume),
    }
}

struct ServeOptions {
    mic_script: Option<String>,
    null_output: bool,
    record_output: Option<PathBuf>,
    once: bool,
    headless: bool,
    mode: Option<config::Mode>,
    key_script: Option<String>,
    input: Option<String>,
    output: Option<String>,
    record_mic: Option<PathBuf>,
    no_barge_in: bool,
    no_aec: bool,
}

fn serve(config: &config::Config, config_path: &std::path::Path, opts: ServeOptions) -> Result<()> {
    let act = &config.activation;
    let mode = opts.mode.unwrap_or(act.mode);
    let key_script = match &opts.key_script {
        Some(spec) => activation::parse_key_script(spec).map_err(|e| anyhow::anyhow!("--key-script: {e}"))?,
        None => Vec::new(),
    };
    let want_notch = config.ui.notch && !opts.headless;
    let want_ui_host = (config.ui.notch || config.ui.tray) && !opts.headless;
    let levels = want_ui_host.then(|| std::sync::Arc::new(levels::Levels::default()));
    let mut segmenter = vad::SegmenterConfig::from_config(&config.vad);
    if opts.no_barge_in {
        segmenter.barge_in_frames = None;
    }
    let engine_opts = engine::EngineOptions {
        input: match opts.mic_script {
            Some(spec) => engine::InputSpec::Script(spec),
            None => engine::InputSpec::Device(opts.input.unwrap_or_else(|| config.audio.input_device.clone())),
        },
        output: if opts.null_output {
            engine::OutputSpec::Virtual { rate: 48_000, record: opts.record_output }
        } else {
            engine::OutputSpec::Device(opts.output.unwrap_or_else(|| config.audio.output_device.clone()))
        },
        aec: config.audio.aec && !opts.no_aec,
        record_mic: opts.record_mic,
        model: vad::model_path(&config.vad),
        segmenter,
        tts_rate: config.audio.tts_sample_rate,
        activation: engine::ActivationOptions {
            mode,
            listen_timeout: Duration::from_secs_f32(act.listen_timeout_s.clamp(1.0, 120.0)),
            sounds: act.sounds,
            key_script,
            hotkey: if opts.headless { String::new() } else { act.hotkey.clone() },
            mute_hotkey: if opts.headless { String::new() } else { act.mute_hotkey.clone() },
            tray: config.ui.tray && !opts.headless,
        },
        levels: levels.clone(),
    };
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel();
    let (ev_tx, ev_rx) = tokio::sync::mpsc::unbounded_channel();
    let (info, engine_thread) = engine::spawn(engine_opts, cmd_rx, ev_tx)?;
    println!("  mic:     {} ({} Hz)", info.input, info.input_rate);
    println!("  speaker: {} ({} Hz)", info.output, info.output_rate);
    println!("  aec:     {}", if info.aec { "on (WebRTC AEC3)" } else { "off" });
    println!("  barge-in: {}", if info.barge_in { "on" } else { "off (half duplex)" });
    println!("  mode:    {}", mode.label());

    let notch = if want_ui_host {
        let notch_opts = notch::NotchOptions {
            name: "Aadi".into(),
            show_notch: want_notch,
            glass: config.ui.glass,
            config_path: config_path.to_path_buf(),
            levels,
            hotkey: act.hotkey.clone(),
            mute_hotkey: act.mute_hotkey.clone(),
            mode,
            barge_in_min_speech_ms: config.vad.barge_in_min_speech_ms,
        };
        match notch::Notch::spawn(notch_opts, cmd_tx.clone()) {
            Ok(n) => {
                if want_notch {
                    println!("  notch:   on ({} glass)", config.ui.glass.label());
                } else {
                    println!("  notch:   off (settings available from tray)");
                }
                Some(n)
            }
            Err(e) => {
                tracing::warn!("no notch/settings host: {e:#}");
                None
            }
        }
    } else {
        None
    };

    let ui = if opts.headless {
        None
    } else {
        let ui_opts = ui::UiOptions {
            name: "Aadi".into(),
            tray: config.ui.tray,
            hotkey: act.hotkey.clone(),
            mute_hotkey: act.mute_hotkey.clone(),
            mode,
            notch: notch.as_ref().map(notch::Notch::handle),
        };
        match ui::Ui::spawn(ui_opts, cmd_tx.clone()) {
            Ok(ui) => {
                if let Some(n) = &notch {
                    n.handle().set_ui(ui.handle());
                }
                Some(ui)
            }
            Err(e) => {
                tracing::warn!("no tray or hotkeys: {e:#}");
                None
            }
        }
    };

    let addr: std::net::SocketAddr = format!("{}:{}", config.ipc.host, config.ipc.port)
        .parse()
        .map_err(|e| anyhow::anyhow!("bad [ipc] host/port: {e}"))?;
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let handle = ui.as_ref().map(ui::Ui::handle);
    let result = runtime.block_on(server::serve(addr, info, cmd_tx.clone(), ev_rx, opts.once, handle));
    let _ = cmd_tx.send(engine::Command::Shutdown);
    let _ = engine_thread.join();
    if let Some(ui) = ui {
        ui.shutdown();
    }
    if let Some(notch) = notch {
        notch.shutdown();
    }
    result
}

fn vad_file(config: &config::Config, wav: &std::path::Path, over_reply: bool, json: bool) -> Result<()> {
    let (pcm, rate) = audio::capture::read_wav_mono(wav)?;
    let pcm = audio::resample::Resampler::convert(rate, vad::RATE, &pcm);
    let mut silero = vad::Silero::load(&vad::model_path(&config.vad))?;
    let mut cfg = vad::SegmenterConfig::from_config(&config.vad);
    if over_reply && cfg.barge_in_frames.is_none() {
        // [vad].barge_in = false: still show what a barge-in would have needed.
        cfg.barge_in_frames = vad::SegmenterConfig::from_config(&config::VadConfig { barge_in: true, ..config.vad.clone() }).barge_in_frames;
    }
    let mut segmenter = vad::Segmenter::new(cfg);
    let mut events = Vec::new();
    let mut probs = String::new();
    let mut prob_list: Vec<f32> = Vec::new();
    let mut json_events = Vec::new();
    let started = Instant::now();
    let frames = pcm.len() / vad::FRAME;
    let mut utterance_start = 0.0;
    for (i, frame) in pcm.as_chunks::<{ vad::FRAME }>().0.iter().enumerate() {
        let p = silero.prob(frame)?;
        prob_list.push((p * 1000.0).round() / 1000.0);
        probs.push(if p >= config.vad.threshold { '#' } else if p >= config.vad.threshold - 0.15 { '+' } else { '.' });
        segmenter.push(frame, p, over_reply, &mut events);
        let t = (i + 1) as f32 * vad::FRAME_MS as f32 / 1000.0;
        for e in events.drain(..) {
            match e {
                vad::VadEvent::Start { preroll, barge_in } => {
                    utterance_start = t - preroll.len() as f32 / vad::RATE as f32;
                    if json {
                        json_events.push(serde_json::json!({"t": t, "type": "start", "barge_in": barge_in, "audio_from": utterance_start}));
                    } else {
                        let what = if barge_in { "barge-in" } else { "speech start" };
                        println!("  {t:6.2}s  {what} (audio from {utterance_start:.2}s)");
                    }
                }
                vad::VadEvent::Pause if json => json_events.push(serde_json::json!({"t": t, "type": "pause"})),
                vad::VadEvent::Pause => println!("  {t:6.2}s  pause (early transcription would start here)"),
                vad::VadEvent::Resume if json => json_events.push(serde_json::json!({"t": t, "type": "resume"})),
                vad::VadEvent::Resume => println!("  {t:6.2}s  resume"),
                vad::VadEvent::End { speech_ms, forced, .. } if json => json_events.push(
                    serde_json::json!({"t": t, "type": "end", "speech_ms": speech_ms, "audio_s": t - utterance_start, "forced": forced}),
                ),
                vad::VadEvent::End { speech_ms, forced, .. } => println!(
                    "  {t:6.2}s  speech end: {:.2}s of audio, {speech_ms} ms speech{}",
                    t - utterance_start,
                    if forced { " (cut at max length)" } else { "" }
                ),
                vad::VadEvent::Audio(_) => {}
            }
        }
    }
    let took = started.elapsed().as_secs_f64() * 1000.0;
    if json {
        let out = serde_json::json!({
            "frame_ms": vad::FRAME_MS,
            "threshold": config.vad.threshold,
            "over_reply": over_reply,
            "events": json_events,
            "probs": prob_list,
        });
        println!("{out}");
        return Ok(());
    }
    println!("  frames: {probs}");
    println!(
        "  {frames} frames of {} ms in {took:.0} ms ({:.2} ms per frame)",
        vad::FRAME_MS,
        took / frames.max(1) as f64
    );
    Ok(())
}

fn meter(config: &config::Config, seconds: f32) -> Result<()> {
    let host = cpal::default_host();
    let device = audio::pick_input(&host, &config.audio.input_device)?;
    let mic = audio::capture::MicLevel::open(&device)?;
    println!(
        "Microphone: {} ({} Hz, {} ch). Speak to see the level; Ctrl+C to stop.",
        audio::device_name(&device),
        mic.sample_rate,
        mic.channels
    );

    let start = Instant::now();
    let mut peak_db = -90.0f32;
    while start.elapsed().as_secs_f32() < seconds {
        let db = audio::capture::to_dbfs(mic.rms());
        peak_db = peak_db.max(db);
        // Map -60..0 dBFS onto a 40-character bar.
        let filled = (((db + 60.0) / 60.0).clamp(0.0, 1.0) * 40.0) as usize;
        print!("\r  [{}{}] {:>6.1} dBFS", "#".repeat(filled), ".".repeat(40 - filled), db);
        std::io::stdout().flush().ok();
        std::thread::sleep(Duration::from_millis(80));
    }
    println!("\n  loudest: {peak_db:.1} dBFS");
    if peak_db <= -85.0 {
        println!("  The mic delivered pure silence. Check Windows privacy settings > Microphone.");
    }
    Ok(())
}

fn beep(config: &config::Config, freq: f32, ms: u64, flush_after_ms: Option<u64>, volume: f32) -> Result<()> {
    let host = cpal::default_host();
    let device = audio::pick_output(&host, &config.audio.output_device)?;
    let mut player = audio::playback::Player::open(&device, 2.0)?;
    let rate = player.sample_rate as f32;
    println!(
        "Speaker: {} ({} Hz, {} ch). Playing {freq} Hz for {ms} ms.",
        audio::device_name(&device),
        player.sample_rate,
        player.channels
    );

    let total = (rate * ms as f32 / 1000.0) as usize;
    let fade = (rate * 0.005) as usize; // 5 ms fade in/out avoids clicks
    let volume = volume.clamp(0.0, 1.0);
    let sample_at = |i: usize| {
        let env = if i < fade {
            i as f32 / fade as f32
        } else if i + fade > total {
            (total - i) as f32 / fade as f32
        } else {
            1.0
        };
        (i as f32 * freq * std::f32::consts::TAU / rate).sin() * volume * env
    };

    let start = Instant::now();
    let chunk = (rate * 0.01) as usize; // feed 10 ms at a time, like streamed TTS would
    let mut next = 0usize;
    let mut buf = Vec::with_capacity(chunk);
    let mut flushed = None;

    while next < total || player.queued_frames() > 0 {
        if let Some(after) = flush_after_ms
            && flushed.is_none()
            && start.elapsed() >= Duration::from_millis(after)
        {
            flushed = Some(player.flush_and_wait(Duration::from_millis(500)));
            break;
        }
        while next < total && player.free_frames() >= chunk {
            buf.clear();
            buf.extend((next..(next + chunk).min(total)).map(sample_at));
            next += player.push(&buf);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    // Let the device drain its own buffer before the stream is dropped.
    std::thread::sleep(Duration::from_millis(60));

    let played_ms = player.played_frames() as f32 * 1000.0 / rate;
    match flushed {
        Some(Some(latency)) => println!(
            "  Flushed after {} ms: ring cleared in {:.1} ms. Heard {:.0} of {} ms (spoken cursor).",
            flush_after_ms.unwrap_or(0),
            latency.as_secs_f64() * 1000.0,
            played_ms,
            ms
        ),
        Some(None) => println!("  Flush was not acknowledged within 500 ms. Is the audio device stalled?"),
        None => println!("  Played {played_ms:.0} ms."),
    }
    Ok(())
}
