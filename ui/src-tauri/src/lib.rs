mod telemetry;

use std::sync::atomic::{AtomicBool, Ordering};
use tauri::{Manager, PhysicalPosition, State, WebviewWindow, WindowEvent};
use telemetry::{get_system_telemetry, init_telemetry_worker, refresh_system_telemetry};

struct IslandInteractionState {
    interactive: AtomicBool,
}

fn position_top_center(window: &WebviewWindow) {
    let monitor = window
        .primary_monitor()
        .ok()
        .flatten()
        .or_else(|| window.current_monitor().ok().flatten());

    if let (Some(monitor), Ok(win_size)) = (monitor, window.outer_size()) {
        let work_area = monitor.work_area();

        let target_x =
            work_area.position.x + ((work_area.size.width as i32 - win_size.width as i32) / 2);
        let target_y = work_area.position.y;

        if let Ok(current_pos) = window.outer_position() {
            if (current_pos.x - target_x).abs() <= 1 && (current_pos.y - target_y).abs() <= 1 {
                return;
            }
        }

        let _ = window.set_position(PhysicalPosition::new(target_x, target_y));

        #[cfg(target_os = "linux")]
        {
            use gtk::prelude::{GtkWindowExt, WidgetExt};
            if let Ok(gtk_win) = window.gtk_window() {
                let scale = gtk_win.scale_factor().max(1);
                gtk_win.move_(target_x / scale, target_y / scale);
            }
        }
    }
}

#[tauri::command]
fn set_island_interactive(
    window: WebviewWindow,
    state: State<'_, IslandInteractionState>,
    interactive: bool,
) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        use gtk::prelude::WidgetExt;
        let is_realized = window
            .gtk_window()
            .map(|w| w.is_realized())
            .unwrap_or(false);
        if !is_realized {
            return Ok(());
        }
    }

    let prev = state.interactive.swap(interactive, Ordering::AcqRel);
    if prev == interactive {
        return Ok(());
    }
    window
        .set_ignore_cursor_events(!interactive)
        .map_err(|err| err.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(IslandInteractionState {
            interactive: AtomicBool::new(false),
        })
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .invoke_handler(tauri::generate_handler![
            set_island_interactive,
            get_system_telemetry,
            refresh_system_telemetry
        ])
        .setup(|app| {
            #[cfg(target_os = "macos")]
            app.set_activation_policy(tauri::ActivationPolicy::Accessory);

            init_telemetry_worker(app.handle());

            if let Some(window) = app.get_webview_window("main") {
                #[cfg(target_os = "linux")]
                {
                    use gtk::gdk;
                    use gtk::prelude::*;

                    if let Ok(gtk_win) = window.gtk_window() {
                        if !gtk_win.is_realized() {
                            gtk_win.set_type_hint(gdk::WindowTypeHint::Dock);
                        }
                        gtk_win.set_keep_above(true);
                        gtk_win.set_skip_taskbar_hint(true);
                        gtk_win.set_skip_pager_hint(true);
                        gtk_win.set_accept_focus(false);

                        let win_on_map = window.clone();
                        gtk_win.connect_map(move |win| {
                            win.set_keep_above(true);
                            let _ = win_on_map.set_ignore_cursor_events(true);
                            position_top_center(&win_on_map);
                        });
                    }

                    if let Some(display) = gdk::Display::default() {
                        let attach_monitor_listener = {
                            let win_for_mon = window.clone();
                            move |mon: &gdk::Monitor| {
                                let win_cb = win_for_mon.clone();
                                mon.connect_notify_local(Some("workarea"), move |_, _| {
                                    position_top_center(&win_cb);
                                });
                            }
                        };

                        for i in 0..display.n_monitors() {
                            if let Some(mon) = display.monitor(i) {
                                attach_monitor_listener(&mon);
                            }
                        }

                        display.connect_monitor_added(move |_, mon| {
                            attach_monitor_listener(mon);
                        });
                    }
                }

                position_top_center(&window);
                let _ = window.show();

                #[cfg(not(target_os = "linux"))]
                {
                    let _ = window.set_ignore_cursor_events(true);
                }

                let win_clone = window.clone();
                window.on_window_event(move |event| {
                    if matches!(
                        event,
                        WindowEvent::Moved(_)
                            | WindowEvent::Resized(_)
                            | WindowEvent::ScaleFactorChanged { .. }
                    ) {
                        position_top_center(&win_clone);
                    }
                });
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}