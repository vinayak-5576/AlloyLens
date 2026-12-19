import {
  Activity,
  BarChart3,
  BookOpen,
  Compass,
  Flame,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  Menu,
  ShieldAlert,
  SlidersHorizontal,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { apiClient } from './api/client'
import { EvidenceDrawer } from './components/EvidenceDrawer'
import { AlloyComparisonPage } from './pages/AlloyComparisonPage'
import { CreepLifeLabPage } from './pages/CreepLifeLabPage'
import { DesignStudioPage } from './pages/DesignStudioPage'
import { EvidencePage } from './pages/EvidencePage'
import { FatigueLabPage } from './pages/FatigueLabPage'
import { OverviewPage, type ActivePage } from './pages/OverviewPage'
import { ProcessExplorerPage } from './pages/ProcessExplorerPage'
import { PropertyLabPage } from './pages/PropertyLabPage'
import type { ComparisonDomain, ComparisonTrayItem, EvidenceDrawerPayload, HealthResponse, SteelPredictPayload } from './types/api'

const PAGE_TITLES: Record<ActivePage, string> = {
  overview: 'Overview',
  property: 'Mechanical Property Lab',
  design: 'Inverse Alloy Design Studio',
  process: 'Process Route Explorer',
  creep: 'Creep Life Lab',
  fatigue: 'Fatigue Lab',
  comparison: 'Alloy Comparison',
  evidence: 'Data & Model Evidence',
}

const TRAY_STORAGE_KEY = 'alloylens_comparison_tray_v1'

export function App() {
  const [page, setPage] = useState<ActivePage>('overview')
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [evidence, setEvidence] = useState<EvidenceDrawerPayload | null>(null)
  const [toastMsg, setToastMsg] = useState<string | null>(null)

  const [comparisonTray, setComparisonTray] = useState<ComparisonTrayItem[]>(() => {
    try {
      const raw = localStorage.getItem(TRAY_STORAGE_KEY)
      return raw ? (JSON.parse(raw) as ComparisonTrayItem[]) : []
    } catch {
      return []
    }
  })

  // Cross-page exact-payload handoff states
  const [handoffPropPayload, setHandoffPropPayload] = useState<{ payload: SteelPredictPayload; label: string } | null>(null)
  const [handoffProcessComp, setHandoffProcessComp] = useState<{ comp: Record<string, number>; label: string } | null>(null)

  useEffect(() => {
    try {
      localStorage.setItem(TRAY_STORAGE_KEY, JSON.stringify(comparisonTray))
    } catch {
      // Ignore storage quota issues
    }
  }, [comparisonTray])

  useEffect(() => {
    const ctrl = new AbortController()
    apiClient
      .getHealth(ctrl.signal)
      .then(setHealth)
      .catch(() => setHealth(null))
    return () => ctrl.abort()
  }, [])

  const openEvidence = (ev: EvidenceDrawerPayload) => {
    setEvidence(ev)
    setDrawerOpen(true)
  }

  const navigate = (next: ActivePage) => {
    setPage(next)
    setMobileMenuOpen(false)
  }

  const handleSendToPropertyLab = (payload: SteelPredictPayload, label: string) => {
    setHandoffPropPayload({ payload, label })
    navigate('property')
  }

  const handleSendToProcess = (comp: Record<string, number>, label: string) => {
    setHandoffProcessComp({ comp, label })
    navigate('process')
  }

  const handleAddToComparison = (item: ComparisonTrayItem) => {
    setComparisonTray((prev) => {
      const sameDomain = prev.filter((x) => x.domain === item.domain)
      if (sameDomain.length >= 4) {
        setToastMsg(`Maximum 4 entries per domain reached (${item.domain}). Remove one in Alloy Comparison first.`)
        return prev
      }
      setToastMsg(`Added "${item.label}" to Alloy Comparison tray.`)
      return [...prev, item]
    })
    window.setTimeout(() => setToastMsg(null), 3500)
  }

  const handleRemoveComparison = (id: string) => {
    setComparisonTray((prev) => prev.filter((x) => x.id !== id))
  }

  const handleMoveComparison = (id: string, dir: -1 | 1) => {
    setComparisonTray((prev) => {
      const target = prev.find((x) => x.id === id)
      if (!target) return prev
      const domItems = prev.filter((x) => x.domain === target.domain)
      const others = prev.filter((x) => x.domain !== target.domain)
      const idx = domItems.findIndex((x) => x.id === id)
      const nextIdx = idx + dir
      if (nextIdx < 0 || nextIdx >= domItems.length) return prev
      const swapped = [...domItems]
      ;[swapped[idx], swapped[nextIdx]] = [swapped[nextIdx], swapped[idx]]
      return [...others, ...swapped]
    })
  }

  const handleClearDomain = (domain: ComparisonDomain) => {
    setComparisonTray((prev) => prev.filter((x) => x.domain !== domain))
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenuOpen ? 'mobile-open' : ''}`} aria-label="Workbench navigation">
        <div className="brand-block">
          <div className="brand-title">
            <FlaskConical size={18} color="#087F85" aria-hidden="true" />
            <span>AlloyLens</span>
          </div>
          <div className="brand-subtitle">Materials Research Workbench</div>
        </div>

        <div className="nav-section-label">Primary Steel Domain</div>
        <button type="button" className={`nav-btn ${page === 'overview' ? 'active' : ''}`} onClick={() => navigate('overview')}>
          <span className="nav-btn-left"><LayoutDashboard size={15} /> Overview</span>
        </button>
        <button type="button" className={`nav-btn ${page === 'property' ? 'active' : ''}`} onClick={() => navigate('property')}>
          <span className="nav-btn-left"><FlaskConical size={15} /> Property Lab</span>
        </button>
        <button type="button" className={`nav-btn ${page === 'design' ? 'active' : ''}`} onClick={() => navigate('design')}>
          <span className="nav-btn-left"><Compass size={15} /> Design Studio</span>
        </button>
        <button type="button" className={`nav-btn ${page === 'process' ? 'active' : ''}`} onClick={() => navigate('process')}>
          <span className="nav-btn-left"><SlidersHorizontal size={15} /> Process Explorer</span>
        </button>

        <div className="nav-section-label">Durability Domains</div>
        <button type="button" className={`nav-btn ${page === 'creep' ? 'active' : ''}`} onClick={() => navigate('creep')}>
          <span className="nav-btn-left"><Flame size={15} /> Creep Life Lab</span>
        </button>
        <button
          type="button"
          className={`nav-btn ${page === 'fatigue' ? 'active' : ''}`}
          disabled={health !== null && !health.engines.fatigue.available}
          onClick={() => navigate('fatigue')}
        >
          <span className="nav-btn-left"><Activity size={15} /> Fatigue Lab</span>
          {health && !health.engines.fatigue.available && <span className="nav-phase-pill">Off</span>}
        </button>

        <div className="nav-section-label">Analysis &amp; Evidence</div>
        <button type="button" className={`nav-btn ${page === 'comparison' ? 'active' : ''}`} onClick={() => navigate('comparison')}>
          <span className="nav-btn-left"><GitCompare size={15} /> Alloy Comparison</span>
          {comparisonTray.length > 0 && <span className="nav-phase-pill num">{comparisonTray.length}</span>}
        </button>
        <button type="button" className={`nav-btn ${page === 'evidence' ? 'active' : ''}`} onClick={() => navigate('evidence')}>
          <span className="nav-btn-left"><BarChart3 size={15} /> Data &amp; Evidence</span>
        </button>

        <div className="sidebar-footer">
          <div>Registry Status: <strong className="num">{health?.status === 'ok' ? 'Verified' : health?.status ?? 'Checking'}</strong></div>
          <div>Steel / Creep / Fatigue Ready</div>
        </div>
      </aside>

      <div className="workspace-col">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="btn btn-sm mobile-menu-btn"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label="Toggle navigation menu"
            >
              <Menu size={16} />
            </button>
            <div>
              <h1 className="topbar-title">{PAGE_TITLES[page]}</h1>
              <div className="topbar-meta num">
                {page === 'creep'
                  ? 'Cambridge MAP Ferritic Creep Engine | log10(hours)'
                  : page === 'fatigue'
                    ? 'NIMS MatNavi Fatigue Engine | 10^7-Cycle Endurance (MPa)'
                    : 'Primary Steel Engine | YS, UTS (MPa) & Ductility (%)'}
              </div>
            </div>
          </div>

          <div className="topbar-right">
            <span className="research-badge">
              <ShieldAlert size={13} aria-hidden="true" />
              <span>Research screening tool — not certified material qualification</span>
            </span>
            <button type="button" className="btn btn-sm" onClick={() => setDrawerOpen(true)}>
              <BookOpen size={14} /> Evidence Drawer
            </button>
          </div>
        </header>

        <main className="main-area">
          {toastMsg && (
            <div className="alert alert-info" style={{ marginBottom: 14 }} role="status">
              <span>{toastMsg}</span>
            </div>
          )}

          {page === 'overview' && <OverviewPage health={health} onNavigate={navigate} comparisonCount={comparisonTray.length} />}
          {page === 'property' && (
            <PropertyLabPage
              externalPayload={handoffPropPayload?.payload ?? null}
              externalLabel={handoffPropPayload?.label ?? null}
              onOpenEvidence={openEvidence}
              onSendToProcess={handleSendToProcess}
              onAddToComparison={handleAddToComparison}
            />
          )}
          {page === 'design' && (
            <DesignStudioPage
              onOpenEvidence={openEvidence}
              onSendToPropertyLab={handleSendToPropertyLab}
              onSendToProcess={handleSendToProcess}
              onAddToComparison={handleAddToComparison}
            />
          )}
          {page === 'process' && (
            <ProcessExplorerPage
              externalComposition={handoffProcessComp?.comp ?? null}
              externalLabel={handoffProcessComp?.label ?? null}
              onOpenEvidence={openEvidence}
              onSendToPropertyLab={handleSendToPropertyLab}
            />
          )}
          {page === 'creep' && (
            <CreepLifeLabPage onOpenEvidence={openEvidence} onAddToComparison={handleAddToComparison} />
          )}
          {page === 'fatigue' && (
            <FatigueLabPage onOpenEvidence={openEvidence} onAddToComparison={handleAddToComparison} />
          )}
          {page === 'comparison' && (
            <AlloyComparisonPage
              items={comparisonTray}
              onRemove={handleRemoveComparison}
              onMove={handleMoveComparison}
              onClearDomain={handleClearDomain}
            />
          )}
          {page === 'evidence' && <EvidencePage />}
        </main>
      </div>

      <EvidenceDrawer open={drawerOpen} onClose={() => setDrawerOpen(false)} evidence={evidence} />
    </div>
  )
}

export default App
