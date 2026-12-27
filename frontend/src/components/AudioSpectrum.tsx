import { useEffect, useRef } from "react";

interface AudioSpectrumProps {
  analyser: AnalyserNode | null;
  isPlaying: boolean;
  bars?: number;
  width?: number;
  height?: number;
  className?: string;
}

/** Lightweight DPR-aware canvas spectrum visualizer synced to Day/Dark theme tokens. */
export function AudioSpectrum({
  analyser,
  isPlaying,
  bars = 14,
  width = 84,
  height = 24,
  className = "",
}: AudioSpectrumProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return undefined;
    const ctx = canvas.getContext("2d");
    if (!ctx) return undefined;

    const dpr = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const mq =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(prefers-reduced-motion: reduce)")
        : null;
    let reducedMotion = Boolean(mq?.matches);

    let accent = "#e68e5c";
    let accentEnd = "#f4b17b";
    let idleColor = "#484d5b";

    const readPalette = () => {
      const style = getComputedStyle(document.documentElement);
      accent = style.getPropertyValue("--accent").trim() || accent;
      accentEnd = style.getPropertyValue("--progress-fill-end").trim() || accent;
      idleColor = style.getPropertyValue("--waveform-base").trim() || idleColor;
    };
    readPalette();

    const gap = 2;
    const barW = Math.max(2, (width - gap * (bars - 1)) / bars);
    const freqData = analyser ? new Uint8Array(analyser.frequencyBinCount) : null;

    const drawBars = (levels: number[], active: boolean) => {
      ctx.clearRect(0, 0, width, height);
      const grad = active ? ctx.createLinearGradient(0, height, 0, 0) : null;
      if (grad) {
        grad.addColorStop(0, accent);
        grad.addColorStop(1, accentEnd);
      }
      ctx.fillStyle = grad ?? idleColor;
      for (let i = 0; i < bars; i++) {
        const level = Math.max(0.14, Math.min(1, levels[i] ?? 0.16));
        const h = Math.max(3, Math.round(level * height));
        const x = Math.round(i * (barW + gap));
        const y = Math.round((height - h) / 2);
        const r = Math.min(barW / 2, h / 2, 2);
        ctx.beginPath();
        ctx.roundRect(x, y, barW, h, r);
        ctx.fill();
      }
    };

    const idleLevels = Array.from({ length: bars }, (_, i) => {
      const mid = (bars - 1) / 2;
      const dist = Math.abs(i - mid) / Math.max(1, mid);
      return 0.22 - dist * 0.08 + (i % 2 === 0 ? 0.05 : 0);
    });

    let isVisible = canvas.offsetWidth > 0 && canvas.offsetHeight > 0;
    let rafId: number | null = null;
    const stopLoop = () => {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const renderFrame = () => {
      if (!isVisible || !isPlaying || document.hidden || !analyser || !freqData || reducedMotion) {
        if (isVisible) {
          drawBars(idleLevels, isPlaying && reducedMotion);
        }
        stopLoop();
        return;
      }
      analyser.getByteFrequencyData(freqData);
      const usableBins = Math.max(bars, Math.floor(freqData.length * 0.85));
      const levels: number[] = [];
      for (let i = 0; i < bars; i++) {
        const start = Math.floor((i / bars) * usableBins);
        const end = Math.max(start + 1, Math.floor(((i + 1) / bars) * usableBins));
        let sum = 0;
        for (let b = start; b < end && b < freqData.length; b++) {
          sum += freqData[b];
        }
        levels.push(sum / Math.max(1, end - start) / 255);
      }
      drawBars(levels, true);
      rafId = window.requestAnimationFrame(renderFrame);
    };

    const syncLoop = () => {
      if (isVisible && isPlaying && analyser && !reducedMotion && !document.hidden) {
        if (rafId === null) rafId = window.requestAnimationFrame(renderFrame);
      } else {
        stopLoop();
        if (isVisible) drawBars(idleLevels, isPlaying && reducedMotion);
      }
    };

    const onVisibilityChange = () => {
      if (document.hidden) {
        stopLoop();
      } else {
        syncLoop();
      }
    };

    const onReducedMotionChange = (ev: MediaQueryListEvent) => {
      reducedMotion = ev.matches;
      syncLoop();
    };

    const resizeObserver =
      typeof ResizeObserver === "function"
        ? new ResizeObserver(() => {
            const nextVisible = canvas.offsetWidth > 0 && canvas.offsetHeight > 0;
            if (nextVisible !== isVisible) {
              isVisible = nextVisible;
              syncLoop();
            }
          })
        : null;
    resizeObserver?.observe(canvas);

    const observer = new MutationObserver(() => {
      readPalette();
      if (isVisible && (!isPlaying || !analyser || reducedMotion)) {
        drawBars(idleLevels, isPlaying && reducedMotion);
      }
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
    document.addEventListener("visibilitychange", onVisibilityChange);
    mq?.addEventListener("change", onReducedMotionChange);

    syncLoop();

    return () => {
      stopLoop();
      resizeObserver?.disconnect();
      observer.disconnect();
      document.removeEventListener("visibilitychange", onVisibilityChange);
      mq?.removeEventListener("change", onReducedMotionChange);
    };
  }, [analyser, bars, height, isPlaying, width]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={className}
      style={{ width: `${width}px`, height: `${height}px` }}
    />
  );
}
