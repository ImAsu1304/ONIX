import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export interface SystemTelemetry {
  online: boolean;
  hasBattery: boolean;
  batteryPercent: number;
  isCharging: boolean;
  isFastCharging: boolean;
  onAcPower: boolean;
  isFull: boolean;
}

const DEFAULT_TELEMETRY: SystemTelemetry = {
  online: true,
  hasBattery: true,
  batteryPercent: 100,
  isCharging: false,
  isFastCharging: false,
  onAcPower: false,
  isFull: false,
};

export function useSystemTelemetry(): SystemTelemetry {
  const [telemetry, setTelemetry] = useState<SystemTelemetry>(DEFAULT_TELEMETRY);

  useEffect(() => {
    let active = true;

    invoke<SystemTelemetry>("get_system_telemetry")
      .then((initial) => {
        if (active) setTelemetry(initial);
      })
      .catch((err) => {
        console.warn("Failed to fetch initial system telemetry:", err);
      });

    const unlistenPromise = listen<SystemTelemetry>("system-telemetry", (event) => {
      if (active) setTelemetry(event.payload);
    });

    const handleNetworkEdge = () => {
      void invoke("refresh_system_telemetry").catch(() => { });
    };
    window.addEventListener("online", handleNetworkEdge);
    window.addEventListener("offline", handleNetworkEdge);

    return () => {
      active = false;
      window.removeEventListener("online", handleNetworkEdge);
      window.removeEventListener("offline", handleNetworkEdge);
      void unlistenPromise.then((unlisten) => unlisten());
    };
  }, []);

  return telemetry;
}