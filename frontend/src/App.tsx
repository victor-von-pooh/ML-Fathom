import clsx from 'clsx'
import { Database, FolderInput, Moon, SearchX, Sun, Telescope } from 'lucide-react'
import { Link, NavLink, Route, Routes } from 'react-router'

import { EmptyState, PageHeader } from './components/common'

import { DatasetsPage } from './features/datasets/DatasetsPage'
import { PairExportPage } from './features/datasets/PairExportPage'
import { SourcePage } from './features/source/SourcePage'
import { SourcesPage } from './features/sources/SourcesPage'
import { STAGE_NAMES, useStage } from './lib/stage'
import { useTheme } from './lib/themeContext'

/** 左の欄の移動先 */
function NavItem({ to, icon: Icon, label }: { to: string; icon: typeof Database; label: string }) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      className={({ isActive }) =>
        clsx(
          'flex items-center gap-2 rounded-lg px-3 py-2 text-sm',
          isActive
            ? 'bg-accent-soft font-medium text-accent-text'
            : 'text-ink-2 hover:bg-surface-2',
        )
      }
    >
      <Icon size={16} aria-hidden />
      {label}
    </NavLink>
  )
}

/** 段階の中の知らないパス (段階の頭の画面へのリンクを出す) */
function NotFound() {
  return (
    <>
      <PageHeader title={STAGE_NAMES.data} />
      <EmptyState icon={SearchX} title="ページが見つかりません">
        <Link to="/" className="text-accent-text hover:underline">
          データの一覧へ戻る
        </Link>
      </EmptyState>
    </>
  )
}

export function App() {
  const { theme, toggle } = useTheme()
  const { embedded } = useStage()
  return (
    // キーの操作と portal の出し先を, この範囲の中に限る (ML-Studio の R9)
    <div data-stage-root className="flex h-full flex-col md:flex-row">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2"
      >
        本文へ移る
      </a>
      <nav
        aria-label="移動"
        // 狭い画面では本文の幅を空けるため上に横並び
        className="flex shrink-0 flex-row flex-wrap items-center gap-1 border-b border-line bg-surface p-2 md:w-56 md:flex-col md:flex-nowrap md:items-stretch md:border-r md:border-b-0 md:p-3"
      >
        {/* ML-Studio に載せたときは名前とライトモードとダークモードの切り替えを ML-Studio の上部のバーが持つ */}
        {!embedded && (
          <div className="flex items-center justify-between gap-2 px-2 md:mb-3">
            <span className="flex items-center gap-2 text-base font-semibold">
              <Telescope size={20} className="text-accent" aria-hidden />
              ML-Fathom
            </span>
            <button
              type="button"
              onClick={toggle}
              aria-label={theme === 'dark' ? 'ライトモードにする' : 'ダークモードにする'}
              className="rounded p-1 text-ink-3 hover:bg-surface-2"
            >
              {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
            </button>
          </div>
        )}
        <NavItem to="/" icon={FolderInput} label="データ" />
        <NavItem to="/datasets" icon={Database} label="データセット" />
      </nav>
      {/* relative: 見えない欄の名前 (sr-only, absolute) を本文の中に置き, ページ全体を伸ばさない */}
      <main id="main" className="relative min-w-0 flex-1 overflow-auto px-4 py-4 md:px-8 md:py-6">
        <Routes>
          <Route path="/" element={<SourcesPage />} />
          <Route path="/sources/:id" element={<SourcePage />} />
          <Route path="/datasets" element={<DatasetsPage />} />
          <Route path="/datasets/export" element={<PairExportPage />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </main>
    </div>
  )
}
