//! Audio device access. Everything that runs inside a cpal callback must be
//! lock-free and allocation-free: ring buffers and atomics only.

pub mod aec;
pub mod capture;
pub mod devices;
pub mod playback;
pub mod resample;

use anyhow::{anyhow, Result};
use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{Device, Host};

/// Human-readable device name, falling back to the device id.
pub fn device_name(device: &Device) -> String {
    match device.description() {
        Ok(desc) => desc.name().to_string(),
        Err(_) => device.id().map(|id| id.to_string()).unwrap_or_else(|_| "unknown device".into()),
    }
}

fn find_by_name<I: Iterator<Item = Device>>(devices: I, wanted: &str) -> Option<Device> {
    let wanted = wanted.to_lowercase();
    devices.into_iter().find(|d| device_name(d).to_lowercase().contains(&wanted))
}

/// `wanted` empty = system default, otherwise a case-insensitive name substring.
pub fn pick_input(host: &Host, wanted: &str) -> Result<Device> {
    if wanted.trim().is_empty() {
        return host.default_input_device().ok_or_else(|| anyhow!("no default microphone found"));
    }
    find_by_name(host.input_devices()?, wanted.trim())
        .ok_or_else(|| anyhow!("no microphone matches \"{wanted}\" (run `aadi-core devices`)"))
}

pub fn pick_output(host: &Host, wanted: &str) -> Result<Device> {
    if wanted.trim().is_empty() {
        return host.default_output_device().ok_or_else(|| anyhow!("no default speaker found"));
    }
    find_by_name(host.output_devices()?, wanted.trim())
        .ok_or_else(|| anyhow!("no speaker matches \"{wanted}\" (run `aadi-core devices`)"))
}
