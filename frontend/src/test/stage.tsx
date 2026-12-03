import type { ReactNode } from 'react'

import { StageContext, type StageValue } from '../lib/stage'

/** ML-Studio に載せたときのルートの部品が渡す値で子を包む (渡さない値は単独の起動と同じ) */
export function Shell({ children, ...value }: { children: ReactNode } & Partial<StageValue>) {
  return (
    <StageContext.Provider
      value={{
        project: null,
        onProjectChange: () => {},
        embedded: true,
        onProgressChange: () => {},
        ...value,
      }}
    >
      {children}
    </StageContext.Provider>
  )
}
