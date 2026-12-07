import React from 'react';
import { Activity, Crown, Cpu, MessageSquare, Layers, Wifi, WifiOff } from 'lucide-react';
import { HealthInfo, TrainingStatusType } from '../types';

export type ActiveTab = 'chat' | 'model-card' | 'training';

interface HeroHeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthInfo | null;
  apiOnline: boolean;
  trainingStatus: TrainingStatusType;
}

function getTrainingBadge(status: TrainingStatusType): {
  label: string;
  cls: 'live' | 'done' | 'failed' | 'idle';
} {
  if (
    status === 'pretrain' ||
    status === 'sft' ||
    status === 'preparing' ||
    status === 'evaluating'
  ) {
    return { label: 'LIVE', cls: 'live' };
  }
  if (status === 'completed') {
    return { label: 'DONE', cls: 'done' };
  }
  if (status === 'failed') {
    return { label: 'FAIL', cls: 'failed' };
  }
  return { label: 'IDLE', cls: 'idle' };
}

export const HeroHeader: React.FC<HeroHeaderProps> = ({
  activeTab,
  onTabChange,
  health,
  apiOnline,
  trainingStatus,
}) => {
  const deviceLabel = health?.device ? String(health.device).toUpperCase() : null;
  const stageLabel = health?.stage ? String(health.stage).toUpperCase() : null;
  const trainBadge = getTrainingBadge(trainingStatus);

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
            Custom autoregressive transformer trained from scratch in PyTorch with RoPE, SwiGLU,
            RMSNorm, live KV-cached SSE streaming, and real-time frontier training telemetry.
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
            <button
              type="button"
              className={`hero-tab ${activeTab === 'training' ? 'active' : ''}`}
              onClick={() => onTabChange('training')}
            >
              <Activity size={16} />
              <span>Live Training Lab</span>
              <span className={`tab-status-pill ${trainBadge.cls}`}>
                <span className="tab-status-dot" />
                {trainBadge.label}
              </span>
            </button>
          </nav>
        </div>
      </div>
    </header>
  );
};
