//! `aadi-core devices`: list microphones and speakers.

use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait};

use super::device_name;

pub fn print_devices() -> Result<()> {
    let host = cpal::default_host();
    println!("Audio host: {}", host.id().name());

    let default_in = host.default_input_device().map(|d| device_name(&d));
    let default_out = host.default_output_device().map(|d| device_name(&d));

    println!("\nMicrophones:");
    for device in host.input_devices()? {
        let name = device_name(&device);
        let mark = if Some(&name) == default_in.as_ref() { "*" } else { " " };
        let cfg = device
            .default_input_config()
            .map(|c| format!("{} Hz, {} ch, {}", c.sample_rate(), c.channels(), c.sample_format()))
            .unwrap_or_else(|e| format!("no default config: {e}"));
        println!("  {mark} {name}  [{cfg}]");
    }

    println!("\nSpeakers:");
    for device in host.output_devices()? {
        let name = device_name(&device);
        let mark = if Some(&name) == default_out.as_ref() { "*" } else { " " };
        let cfg = device
            .default_output_config()
            .map(|c| format!("{} Hz, {} ch, {}", c.sample_rate(), c.channels(), c.sample_format()))
            .unwrap_or_else(|e| format!("no default config: {e}"));
        println!("  {mark} {name}  [{cfg}]");
    }

    println!("\n* = Windows default. Set [audio].input_device / output_device in config.toml to a");
    println!("  part of a name above to pick a different one.");
    Ok(())
}

/// Names of the microphones and speakers, for the settings window.
pub fn device_names() -> (Vec<String>, Vec<String>) {
    let host = cpal::default_host();
    let inputs = host.input_devices().map(|d| d.map(|d| device_name(&d)).collect()).unwrap_or_default();
    let outputs = host.output_devices().map(|d| d.map(|d| device_name(&d)).collect()).unwrap_or_default();
    (inputs, outputs)
}
