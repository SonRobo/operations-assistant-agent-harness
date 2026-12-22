import { useCallback, useEffect, useRef, useState } from "react";
import { copyToClipboard } from "../utils";

export function useCopyFeedback<K extends string>(durationMs = 1500) {
  const [copiedKey, setCopiedKey] = useState<K | null>(null);
  const timerRef = useRef<number | null>(null);

  const reset = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setCopiedKey(null);
  }, []);

  useEffect(() => reset, [reset]);

  const copy = useCallback(
    async (key: K, text: string) => {
      const ok = await copyToClipboard(text);
      if (!ok) return;
      setCopiedKey(key);
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
      timerRef.current = window.setTimeout(() => {
        setCopiedKey(null);
        timerRef.current = null;
      }, durationMs);
    },
    [durationMs],
  );

  return { copiedKey, copy, reset };
}
