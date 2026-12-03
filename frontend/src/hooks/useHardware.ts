import { useCallback, useEffect, useState } from "react";
import { api } from "../api/client";
import type { HardwareSnapshot } from "../api/types";

/**
 * Hardware state of the backend execution machine.
 *
 * The browser's own GPU is never queried or reported. Devices come from
 * `/api/v1/system/hardware`, which probes the process that actually runs FABLE.
 */
export function useHardware(pollMs = 10000) {
  const [snapshot, setSnapshot] = useState<HardwareSnapshot | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async (refresh = false) => {
    try {
      const data = await api.get<HardwareSnapshot>(
        `/v1/system/hardware${refresh ? "?refresh=true" : ""}`,
      );
      setSnapshot(data);
      setError(null);
      return data;
    } catch (err) {
      setError(err);
      throw err;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let alive = true;
    const tick = async () => {
      try {
        const data = await api.get<HardwareSnapshot>("/v1/system/hardware");
        if (alive) {
          setSnapshot(data);
          setError(null);
          setLoading(false);
        }
      } catch (err) {
        if (alive) {
          setError(err);
          setLoading(false);
        }
      }
    };
    tick();
    if (pollMs <= 0) return () => {
      alive = false;
    };
    const timer = window.setInterval(tick, pollMs);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, [pollMs]);

  const selectDevice = useCallback(async (device: string) => {
    const result = await api.post<{ selection: HardwareSnapshot["selection"]; capabilities: HardwareSnapshot["capabilities"] }>(
      "/v1/system/device/select",
      { device },
    );
    await load(true);
    return result;
  }, [load]);

  return { snapshot, error, loading, refresh: () => load(true), selectDevice };
}
