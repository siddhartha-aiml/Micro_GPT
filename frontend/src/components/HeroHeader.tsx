import React from 'react';
import { Crown, Cpu, MessageSquare, Layers, Wifi, WifiOff } from 'lucide-react';
import { HealthInfo } from '../types';

export type ActiveTab = 'chat' | 'model-card';

interface HeroHeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthInfo | null;
  apiOnline: boolean;
}

export const HeroHeader: React.FC<HeroHeaderProps> = ({
  activeTab,
  onTabChange,
  health,
  apiOnline,
}) => {
  const deviceLabel = health?.device ? String(health.device).toUpperCase() : null;
  const stageLabel = health?.stage ? String(health.stage).toUpperCase() : null;

  return (
    <header className="hero-banner">
      <div className="hero-art-frame">
        <img
          src="/hero-battle.png"
          alt="Genghis Khan and Mongol cavalry clashing with Roman legions on a windswept frontier plain"
          className="hero-art-img"
        />
        <div className="hero-art-vignette" />
        <div className="hero-art-bottom-fade" />
      </div>

      <div className="hero-content">
        <div className="hero-top-row">
          <div className="brand-cluster">
            <div className="royal-emblem" aria-hidden="true">
              <Crown size={20} />
            </div>
            <div>
              <div className="brand-eyebrow">ASGUARD IMPERIAL CHRONICLE · MICRO-GPT</div>
              <h1 className="brand-title">King Lecter of Asguard</h1>
            </div>
          </div>

          <div className="hero-status-group">
            <div className={`api-badge ${apiOnline ? 'online' : 'offline'}`}>
              {apiOnline ? <Wifi size={14} /> : <WifiOff size={14} />}
              <span className="status-dot" />
              <span>{apiOnline ? 'API Connected' : 'API Offline'}</span>
              {apiOnline && deviceLabel && (
                <span className="api-meta">
                  <Cpu size={12} /> {deviceLabel}
                  {stageLabel ? ` · ${stageLabel}` : ''}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="hero-bottom-row">
          <p className="hero-tagline">
            Custom 3.44M-parameter autoregressive transformer trained from scratch in PyTorch with
            RoPE, SwiGLU, RMSNorm, and live KV-cached SSE streaming.
          </p>

          <nav className="hero-tabs" aria-label="Primary Views">
            <button
              type="button"
              className={`hero-tab ${activeTab === 'chat' ? 'active' : ''}`}
              onClick={() => onTabChange('chat')}
            >
              <MessageSquare size={16} />
              <span>Chat Chamber</span>
            </button>
            <button
              type="button"
              className={`hero-tab ${activeTab === 'model-card' ? 'active' : ''}`}
              onClick={() => onTabChange('model-card')}
            >
              <Layers size={16} />
              <span>Model Card &amp; Weights</span>
            </button>
          </nav>
        </div>
      </div>
    </header>
  );
};
