import React, { useEffect, useState } from 'react';
import { fetchHealth, fetchTrainingStatus } from './api';
import { ChatChamber } from './components/ChatChamber';
import { ActiveTab, HeroHeader } from './components/HeroHeader';
import { ModelCardView } from './components/ModelCardView';
import { TrainingLabView } from './components/TrainingLabView';
import { HealthInfo, TrainingStatusType } from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatusType>('idle');

  useEffect(() => {
    let cancelled = false;

    const pollHealthAndTraining = async () => {
      try {
        const info = await fetchHealth();
        if (!cancelled) {
          setHealth(info);
          setApiOnline(true);
        }
      } catch {
        if (!cancelled) {
          setApiOnline(false);
        }
      }

      try {
        const tStatus = await fetchTrainingStatus();
        if (!cancelled && tStatus?.status) {
          setTrainingStatus(tStatus.status);
        }
      } catch {
        // ignore if training endpoint not yet reachable
      }
    };

    pollHealthAndTraining();
    const timer = window.setInterval(pollHealthAndTraining, 12000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);

  return (
    <div className="app-shell">
      <HeroHeader
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        apiOnline={apiOnline}
        trainingStatus={trainingStatus}
      />

      <main className="app-main">
        {activeTab === 'chat' ? (
          <ChatChamber apiOnline={apiOnline} />
        ) : activeTab === 'model-card' ? (
          <ModelCardView />
        ) : (
          <TrainingLabView onStatusChange={setTrainingStatus} />
        )}
      </main>
    </div>
  );
};

export default App;
