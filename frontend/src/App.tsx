import { useState } from 'react'
import { EstimationDashboard } from './domains/estimation-cards/components/EstimationDashboard'
import { ProjectWorkspaceShell } from './domains/estimation-cards/components/ProjectWorkspaceShell'
import type { EstimationCard } from './shared/types/estimation'

export default function App() {
  const [activeEstimation, setActiveEstimation] = useState<EstimationCard | null>(null)

  if (activeEstimation) {
    return (
      <ProjectWorkspaceShell
        estimation={activeEstimation}
        onBack={() => setActiveEstimation(null)}
        onEstimationUpdated={(updated) => setActiveEstimation(updated)}
      />
    )
  }

  return <EstimationDashboard onOpenEstimation={(card) => setActiveEstimation(card)} />
}
