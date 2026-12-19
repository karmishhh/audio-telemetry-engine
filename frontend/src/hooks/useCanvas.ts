import { useEffect, useRef, useState } from "react";

/** Canvas sized to its CSS box at device-pixel resolution; re-measures on resize. */
export function useCanvas(height: number) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: height, dpr: 1 });

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => {
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.floor(el.clientWidth));
      el.width = Math.floor(w * dpr);
      el.height = Math.floor(height * dpr);
      setSize({ w, h: height, dpr });
    };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [height]);

  return { ref, size };
}

export function ctx2d(canvas: HTMLCanvasElement | null, dpr: number) {
  const c = canvas?.getContext("2d");
  if (!c) return null;
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return c;
}
