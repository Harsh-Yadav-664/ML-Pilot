import { useEffect, useRef } from 'react';

// Decorative landscape, independent of model or report data.
export function Surface() {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = canvas.current?.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    ctx.clearRect(0, 0, 680, 400);
    const point = (x: number, z: number) => {
      const hill = (cx: number, cz: number, w: number, d: number) =>
        Math.exp(-(((x - cx) / w) ** 2 + ((z - cz) / d) ** 2));
      const height = 188 * hill(365, 36, 106, 23) + 99 * hill(157, 55, 103, 21)
        + 92 * hill(588, 62, 110, 23) + 13 * Math.sin(x / 51 + z / 11);
      return [x + (45 - z) * 1.5, 154 + z * 2.52 - height];
    };
    const gradient = ctx.createLinearGradient(32, 0, 650, 0);
    ['#5444ef', '#a090ff', '#dbbfff', '#8c72ff', '#58bbff', '#6af5de'].forEach((c,i) =>
      gradient.addColorStop(i / 5, c));
    ctx.strokeStyle = ctx.fillStyle = gradient;
    for (let z = 0; z <= 96; z++) {
      ctx.beginPath();
      for (let x = -70; x < 760; x += 4) {
        const [u,v] = point(x,z);
        ctx.lineTo(u,v);
      }
      ctx.globalAlpha = 0.32;
      ctx.lineWidth = 0.6;
      ctx.stroke();
      ctx.globalAlpha = 0.94;
      for (let x = -70; x < 760; x += 7) {
        const [u,v] = point(x,z);
        ctx.beginPath();
        ctx.arc(u,v,z/145 + 0.56,0,2*Math.PI);
        ctx.fill();
      }
    }
    for (const [x,z,color] of [[157,55,'#b7a2ff'],[365,36,'#bcacff'],[565,62,'#83fcff']] as const) {
      const [u,v] = point(x,z);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.setLineDash([3,5]);
      ctx.moveTo(u,v);
      ctx.lineTo(u,355);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(u,v,11,0,2*Math.PI);
      ctx.stroke();
      ctx.shadowColor = color;
      ctx.shadowBlur = 28;
      ctx.fillStyle = 'white';
      ctx.beginPath();
      ctx.arc(u,v,5,0,2*Math.PI);
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }, []);
  return <canvas aria-hidden="true" width="1360" height="800" ref={canvas}/>;
}
