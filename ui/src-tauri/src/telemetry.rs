use serde::Serialize;
use starship_battery::units::power::watt;
use starship_battery::units::ratio::percent;
use starship_battery::{Manager, State};
use std::net::{SocketAddr, TcpStream};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager as TauriManager};

const PROBE_ENDPOINTS: [&str; 3] = [
    "1.1.1.1:443", // Cloudflare anycast
    "8.8.8.8:443", // Google anycast
    "9.9.9.9:443", // Quad9 anycast
];

const BATTERY_POLL_INTERVAL: Duration = Duration::from_secs(1);
const NETWORK_POLL_INTERVAL: Duration = Duration::from_secs(10);
const FAST_CHARGE_WATTS_THRESHOLD: f32 = 30.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WakeReason {
    BatteryOnly,
    NetworkAndBattery,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemTelemetry {
    pub online: bool,
    pub has_battery: bool,
    pub battery_percent: u8,
    pub is_charging: bool,
    pub is_fast_charging: bool,
    pub on_ac_power: bool,
    pub is_full: bool,
}

impl Default for SystemTelemetry {
    fn default() -> Self {
        Self {
            online: true,
            has_battery: false,
            battery_percent: 100,
            is_charging: false,
            is_fast_charging: false,
            on_ac_power: false,
            is_full: false,
        }
    }
}

pub struct TelemetryState {
    latest: Arc<Mutex<SystemTelemetry>>,
    wake_tx: Sender<WakeReason>,
}

fn probe_internet_connectivity() -> bool {
    let timeout = Duration::from_millis(1500);
    for endpoint in PROBE_ENDPOINTS {
        if let Ok(addr) = endpoint.parse::<SocketAddr>() {
            if TcpStream::connect_timeout(&addr, timeout).is_ok() {
                return true;
            }
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
struct BatterySnapshot {
    has_battery: bool,
    battery_percent: u8,
    is_charging: bool,
    is_fast_charging: bool,
    on_ac_power: bool,
    is_full: bool,
}

#[cfg(target_os = "linux")]
fn read_linux_sysfs_snapshot(watts_hint: f32) -> Option<BatterySnapshot> {
    let entries = std::fs::read_dir("/sys/class/power_supply").ok()?;

    let mut bat_count: usize = 0;
    let mut weighted_cap_sum: f64 = 0.0;
    let mut weight_sum: f64 = 0.0;
    let mut plain_cap_sum: f64 = 0.0;

    let mut any_charging = false;
    let mut any_discharging = false;
    let mut any_full = false;
    let mut any_not_charging = false;
    let mut sysfs_fast_charge = false;
    let mut external_power_online = false;

    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(supply_type) = std::fs::read_to_string(path.join("type")) else {
            continue;
        };
        let supply_type = supply_type.trim();

        if matches!(
            supply_type,
            "Mains"
                | "USB"
                | "USB_PD"
                | "USB_DCP"
                | "USB_CDP"
                | "USB_HVDCP"
                | "USB_HVDCP_3"
                | "Wireless"
        ) {
            if let Ok(online_str) = std::fs::read_to_string(path.join("online")) {
                if online_str.trim() == "1" {
                    external_power_online = true;
                }
            }
            continue;
        }

        if supply_type != "Battery" {
            continue;
        }

        if let Ok(present_str) = std::fs::read_to_string(path.join("present")) {
            if present_str.trim() == "0" {
                continue;
            }
        }

        let Ok(cap_str) = std::fs::read_to_string(path.join("capacity")) else {
            continue;
        };
        let Ok(cap_val) = cap_str.trim().parse::<f64>() else {
            continue;
        };
        let cap_val = cap_val.clamp(0.0, 100.0);

        bat_count += 1;
        plain_cap_sum += cap_val;

        let weight = std::fs::read_to_string(path.join("energy_full"))
            .or_else(|_| std::fs::read_to_string(path.join("charge_full")))
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .filter(|&w| w > 0.0);

        if let Some(w) = weight {
            weighted_cap_sum += cap_val * w;
            weight_sum += w;
        }

        if let Ok(status_str) = std::fs::read_to_string(path.join("status")) {
            match status_str.trim() {
                "Charging" => any_charging = true,
                "Discharging" => any_discharging = true,
                "Full" => any_full = true,
                "Not charging" => any_not_charging = true,
                _ => {}
            }
        }

        if let Ok(charge_type_str) = std::fs::read_to_string(path.join("charge_type")) {
            if charge_type_str.trim().eq_ignore_ascii_case("Fast") {
                sysfs_fast_charge = true;
            }
        }
    }

    if bat_count == 0 {
        return None;
    }

    let raw_pct = if weight_sum > 0.0 {
        weighted_cap_sum / weight_sum
    } else {
        plain_cap_sum / (bat_count as f64)
    };

    let battery_percent = raw_pct.round().clamp(0.0, 100.0) as u8;
    let is_charging = any_charging;
    let on_ac_power = external_power_online || any_charging || any_full || any_not_charging;
    let is_fast_charging =
        is_charging && (sysfs_fast_charge || watts_hint >= FAST_CHARGE_WATTS_THRESHOLD);
    let is_full = !any_charging
        && !any_discharging
        && (any_full || (on_ac_power && battery_percent >= 99));

    Some(BatterySnapshot {
        has_battery: true,
        battery_percent,
        is_charging,
        is_fast_charging,
        on_ac_power,
        is_full,
    })
}

fn read_battery_snapshot() -> BatterySnapshot {
    let mut count: usize = 0;
    let mut total_energy_wh: f32 = 0.0;
    let mut total_full_wh: f32 = 0.0;
    let mut pct_sum: f32 = 0.0;
    let mut total_charge_watts: f32 = 0.0;

    let mut any_charging = false;
    let mut any_discharging = false;
    let mut any_full = false;
    let mut any_paused = false;

    if let Ok(manager) = Manager::new() {
        if let Ok(batteries) = manager.batteries() {
            for battery in batteries.flatten() {
                count += 1;
                let soc = battery.state_of_charge().get::<percent>().clamp(0.0, 100.0);
                pct_sum += soc;

                let energy = battery.energy().value;
                let full = battery.energy_full().value;
                if full > 0.0 && energy >= 0.0 {
                    total_energy_wh += energy;
                    total_full_wh += full;
                }

                let rate_w = battery.energy_rate().get::<watt>();
                if rate_w.is_finite() && rate_w > 0.0 {
                    total_charge_watts += rate_w;
                }

                match battery.state() {
                    State::Charging => any_charging = true,
                    State::Full => any_full = true,
                    State::Paused => any_paused = true,
                    State::Discharging | State::Empty => any_discharging = true,
                    State::Unknown => {}
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    if let Some(linux_snap) = read_linux_sysfs_snapshot(total_charge_watts) {
        return linux_snap;
    }

    if count == 0 {
        return BatterySnapshot {
            has_battery: false,
            battery_percent: 100,
            is_charging: false,
            is_fast_charging: false,
            on_ac_power: true,
            is_full: false,
        };
    }

    let raw_pct = if total_full_wh > 0.0 {
        (total_energy_wh / total_full_wh) * 100.0
    } else {
        pct_sum / (count as f32)
    };

    let battery_percent = raw_pct.round().clamp(0.0, 100.0) as u8;
    let is_charging = any_charging;
    let on_ac_power = any_charging || any_full || any_paused;
    let is_fast_charging = is_charging && total_charge_watts >= FAST_CHARGE_WATTS_THRESHOLD;
    let is_full =
        !any_charging && !any_discharging && (any_full || any_paused || battery_percent >= 99);

    BatterySnapshot {
        has_battery: true,
        battery_percent,
        is_charging,
        is_fast_charging,
        on_ac_power,
        is_full,
    }
}

/// Blocks on Linux kernel NETLINK_KOBJECT_UEVENT socket at 0% idle CPU and wakes
/// the battery reader in < 0.1 ms the instant ACAD, BAT1, or USB-C PD changes state.
#[cfg(target_os = "linux")]
fn spawn_linux_power_uevent_listener(wake_tx: Sender<WakeReason>) {
    use std::os::fd::{FromRawFd, OwnedFd};

    const AF_NETLINK: i32 = 16;
    const SOCK_DGRAM: i32 = 2;
    const SOCK_CLOEXEC: i32 = 0o2000000;
    const NETLINK_KOBJECT_UEVENT: i32 = 15;

    #[repr(C)]
    struct SockAddrNl {
        nl_family: u16,
        nl_pad: u16,
        nl_pid: u32,
        nl_groups: u32,
    }

    unsafe extern "C" {
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn bind(sockfd: i32, addr: *const SockAddrNl, addrlen: u32) -> i32;
        fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }

    let _ = thread::Builder::new()
        .name("onix-power-uevent".into())
        .spawn(move || {
            let raw_fd = unsafe {
                socket(
                    AF_NETLINK,
                    SOCK_DGRAM | SOCK_CLOEXEC,
                    NETLINK_KOBJECT_UEVENT,
                )
            };
            if raw_fd < 0 {
                return;
            }
            let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

            let addr = SockAddrNl {
                nl_family: AF_NETLINK as u16,
                nl_pad: 0,
                nl_pid: 0,
                nl_groups: 3, // Bit 1 = kernel uevents, Bit 2 = udev events
            };

            let bind_rc = unsafe {
                bind(
                    raw_fd,
                    &addr as *const SockAddrNl,
                    std::mem::size_of::<SockAddrNl>() as u32,
                )
            };
            if bind_rc < 0 {
                return;
            }

            let mut buf = [0u8; 4096];
            loop {
                let n = unsafe { recv(raw_fd, buf.as_mut_ptr(), buf.len(), 0) };
                if n <= 0 {
                    thread::sleep(Duration::from_millis(250));
                    continue;
                }
                let payload = &buf[..n as usize];
                if payload
                    .windows(b"SUBSYSTEM=power_supply".len())
                    .any(|w| w == b"SUBSYSTEM=power_supply")
                {
                    if wake_tx.send(WakeReason::BatteryOnly).is_err() {
                        break;
                    }
                }
            }
            drop(fd);
        });
}

pub fn init_telemetry_worker(app: &AppHandle) {
    let bat = read_battery_snapshot();
    let initial = SystemTelemetry {
        online: probe_internet_connectivity(),
        has_battery: bat.has_battery,
        battery_percent: bat.battery_percent,
        is_charging: bat.is_charging,
        is_fast_charging: bat.is_fast_charging,
        on_ac_power: bat.on_ac_power,
        is_full: bat.is_full,
    };

    let latest = Arc::new(Mutex::new(initial.clone()));
    let (wake_tx, wake_rx) = mpsc::channel::<WakeReason>();

    #[cfg(target_os = "linux")]
    spawn_linux_power_uevent_listener(wake_tx.clone());

    app.manage(TelemetryState {
        latest: Arc::clone(&latest),
        wake_tx,
    });

    let app_handle = app.clone();
    thread::Builder::new()
        .name("onix-telemetry".into())
        .spawn(move || {
            let mut last_net_check = Instant::now();
            let mut current_online = initial.online;

            loop {
                let wake_reason = wake_rx.recv_timeout(BATTERY_POLL_INTERVAL).ok();
                let force_net_probe = matches!(wake_reason, Some(WakeReason::NetworkAndBattery));

                if force_net_probe || last_net_check.elapsed() >= NETWORK_POLL_INTERVAL {
                    current_online = probe_internet_connectivity();
                    last_net_check = Instant::now();
                }

                let bat = read_battery_snapshot();
                let next_snapshot = SystemTelemetry {
                    online: current_online,
                    has_battery: bat.has_battery,
                    battery_percent: bat.battery_percent,
                    is_charging: bat.is_charging,
                    is_fast_charging: bat.is_fast_charging,
                    on_ac_power: bat.on_ac_power,
                    is_full: bat.is_full,
                };

                let changed = {
                    let mut guard = latest.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard != next_snapshot {
                        *guard = next_snapshot.clone();
                        true
                    } else {
                        false
                    }
                };

                if changed {
                    let _ = app_handle.emit("system-telemetry", &next_snapshot);
                }
            }
        })
        .expect("failed to spawn onix-telemetry background thread");
}

#[tauri::command]
pub fn get_system_telemetry(state: tauri::State<'_, TelemetryState>) -> SystemTelemetry {
    state
        .latest
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

#[tauri::command]
pub fn refresh_system_telemetry(state: tauri::State<'_, TelemetryState>) {
    let _ = state.wake_tx.send(WakeReason::NetworkAndBattery);
}