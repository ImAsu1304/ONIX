import { useEffect } from "react";
import "./App.css";
import { setIslandInteractive } from "./lib/islandWindow";
import { useSystemTelemetry } from "./lib/systemTelemetry";

const RING_SIZE = 26;
const STROKE_WIDTH = 3.1;
const RADIUS = (RING_SIZE - STROKE_WIDTH) / 2;
const CIRCUMFERENCE = 2 * Math.PI * RADIUS;

export function App() {
  // Pure visual telemetry mode; preserve full OS click pass-through.
  const isInteractive = false;
  const {
    online,
    hasBattery,
    batteryPercent,
    isCharging,
    isFastCharging,
    onAcPower,
  } = useSystemTelemetry();

  useEffect(() => {
    void setIslandInteractive(isInteractive);
  }, [isInteractive]);

  const clampedPct = Math.max(0, Math.min(100, batteryPercent));
  const strokeDashoffset = CIRCUMFERENCE * (1 - clampedPct / 100);
  const isLowBattery = !isCharging && !onAcPower && clampedPct < 20;

  const batteryToneClass = isFastCharging
    ? "fast-charging"
    : isCharging
      ? "charging"
      : isLowBattery
        ? "low"
        : "normal";

  const chargeLabel = isFastCharging
    ? " fast charging"
    : isCharging
      ? " charging"
      : onAcPower
        ? " plugged in"
        : "";

  return (
    <main className="island-viewport">
      <div
        className={`dynamic-island ${hasBattery ? "" : "no-battery"}`}
        role="status"
        aria-label={`ONIX — ${online ? "Online" : "Offline"}${
          hasBattery ? `, Battery ${clampedPct}%${chargeLabel}` : ""
        }`}
      >
        <span
          className={`net-sphere ${online ? "online" : "offline"}`}
          aria-hidden="true"
        />

        <span className="island-brand">ONIX</span>

        {hasBattery && (
          <div className={`battery-ring-wrap ${batteryToneClass}`} aria-hidden="true">
            <svg
              className="battery-ring-svg"
              viewBox={`0 0 ${RING_SIZE} ${RING_SIZE}`}
            >
              <circle
                className="battery-ring-track"
                cx={RING_SIZE / 2}
                cy={RING_SIZE / 2}
                r={RADIUS}
              />
              <circle
                className="battery-ring-progress"
                cx={RING_SIZE / 2}
                cy={RING_SIZE / 2}
                r={RADIUS}
                strokeDasharray={CIRCUMFERENCE}
                strokeDashoffset={strokeDashoffset}
              />
            </svg>

            <span className="battery-percent-text">{clampedPct}</span>

            {isCharging && (
              <span className="battery-bolt-badge">
                <svg width="7" height="7" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M13 2L4 14h7l-1 8 9-12h-7l1-8z" />
                </svg>
              </span>
            )}
          </div>
        )}
      </div>
    </main>
  );
}

export default App;