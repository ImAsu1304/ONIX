import { invoke } from "@tauri-apps/api/core";

/**
 * Toggles native OS cursor pass-through for the Dynamic Island overlay.
 * - `false` (default): All mouse events pass straight through to apps underneath.
 * - `true`: Captures pointer events when interactive cards, buttons, or inputs are active.
 */
export async function setIslandInteractive(interactive: boolean): Promise<void> {
  try {
    await invoke("set_island_interactive", { interactive });
  } catch (error) {
    console.warn("Failed to update island cursor pass-through state:", error);
  }
}