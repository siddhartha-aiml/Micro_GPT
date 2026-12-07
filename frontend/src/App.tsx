import React, { useEffect, useState } from 'react';
import { fetchHealth } from './api';
import { ChatChamber } from './components/ChatChamber';
import { ActiveTab, HeroHeader } from './components/HeroHeader';
import { ModelCardView } from './components/ModelCardView';
import { HealthInfo } from './types';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat');
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [apiOnline, setApiOnline] = useState<boolean>(false);

  useEffect(() => {
    let cancelled = false;

    const pollHealth = async () => {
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
    };

    pollHealth();
    const timer = window.setInterval(pollHealth, 15000);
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
      />

      <main className="app-main">
        {activeTab === 'chat' ? (
          <ChatChamber apiOnline={apiOnline} />
        ) : (
          <ModelCardView />
        )}
      </main>
    </div>
  );
};

export default App;
