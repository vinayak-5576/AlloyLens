import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

interface PlotlyChartProps {
  data: Record<string, unknown>[]
  layout: Record<string, unknown>
  height?: number
  onPointClick?: (pointIndex: number, curveNumber: number, customdata: unknown) => void
  className?: string
}

export function PlotlyChart({ data, layout, height = 320, onPointClick, className }: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null)
  const clickRef = useRef(onPointClick)
  clickRef.current = onPointClick

  useEffect(() => {
    const el = containerRef.current
    if (!el) return

    const mergedLayout: Record<string, unknown> = {
      font: { family: "'IBM Plex Sans', system-ui, sans-serif", color: '#14283C', size: 12 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: '#FCFDFE',
      margin: { t: 32, r: 22, b: 58, l: 64 },
      autosize: true,
      ...layout,
    }

    const config: Record<string, unknown> = {
      responsive: true,
      displayModeBar: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    }

    void Plotly.react(el, data, mergedLayout, config)

    const plotlyNode = el as HTMLElement & {
      on?: (ev: string, cb: (evData: { points?: Array<{ pointIndex: number; curveNumber: number; customdata?: unknown }> }) => void) => void
      removeAllListeners?: (ev: string) => void
    }

    if (plotlyNode.on && clickRef.current) {
      plotlyNode.removeAllListeners?.('plotly_click')
      plotlyNode.on('plotly_click', (evData) => {
        const pt = evData?.points?.[0]
        if (pt && clickRef.current) {
          clickRef.current(pt.pointIndex, pt.curveNumber, pt.customdata)
        }
      })
    }

    const observer = new ResizeObserver(() => {
      try {
        if (!el.isConnected || el.offsetParent === null || el.clientWidth === 0) return
        const res = Plotly.Plots.resize(el) as unknown as Promise<void> | undefined
        res?.catch?.(() => {})
      } catch {
        // Ignore resize before mount settles or while hidden
      }
    })
    observer.observe(el)

    return () => {
      observer.disconnect()
    }
  }, [data, layout])

  useEffect(() => {
    const el = containerRef.current
    return () => {
      if (el) {
        try {
          Plotly.purge(el)
        } catch {
          // Safe cleanup
        }
      }
    }
  }, [])

  return <div ref={containerRef} className={className} style={{ width: '100%', height: `${height}px` }} />
}
