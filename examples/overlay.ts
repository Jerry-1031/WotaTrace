/** Browser-side adapter for an aligned Canvas 2D layer. No vendor dependency. */
export interface TraceV1 {
  schema: 'wotatrace/1'
  source: {width: number, height: number, pts: number[], time_base: [number, number]}
  tracks: {id: number, rgb: [number,number,number], samples: number[][]}[]
}

export function makeOverlay(doc: TraceV1) {
  if (doc.schema !== 'wotatrace/1') throw new Error("Expected wotatrace/1")
  const {pts, time_base: [num, den]} = doc.source
  const seconds = pts.map(t => (t - pts[0])*num/den)
  // Binary search each path rather than scanning every frame of a long clip.
  const paths = doc.tracks.map(track => ({
    ...track, samples: track.samples.map(([i,x,y]) => ({t: seconds[i],x,y}))
  }))
  return function draw(ctx: CanvasRenderingContext2D, sourceTime: number, duration = .45) {
    ctx.save()
    ctx.lineJoin='round'
    ctx.lineCap='round'
    ctx.lineWidth=doc.source.width/390
    for (const {samples, rgb} of paths) {
      if (!samples.length || samples[0].t > sourceTime || samples[samples.length-1].t < sourceTime-duration) continue
      let low=0, high=samples.length
      while(low<high) {
        const mid=(low+high)>>>1
        if (samples[mid].t < sourceTime-duration) low=mid+1
        else high=mid
      }
      ctx.beginPath()
      ctx.strokeStyle='rgb('+rgb.join(',')+')'
      for(let i=low;i<samples.length && samples[i].t<=sourceTime;i++) {
        const p=samples[i]
        if (i===low) ctx.moveTo(p.x,p.y)
        else ctx.lineTo(p.x,p.y)
      }
      ctx.stroke()
    }
    ctx.restore()
  }
}
