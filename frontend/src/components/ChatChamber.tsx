import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Clock,
  Flame,
  History,
  Plus,
  RotateCcw,
  Send,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Undo2,
  Zap,
} from 'lucide-react';
import {
  createSession,
  deleteSession,
  getSession,
  listSessions,
  streamChat,
  undoSession,
  updateSession,
} from '../api';
import {
  DEFAULT_SAMPLING,
  MOODS,
  PERSONAS,
  PERSONA_MAP,
  SCENES,
  formatSceneLabel,
} from '../constants';
import {
  GenerationStats,
  MoodId,
  PersonaId,
  SamplingParams,
  SessionState,
  SessionSummary,
  Turn,
} from '../types';

interface ChatChamberProps {
  apiOnline: boolean;
}

export const ChatChamber: React.FC<ChatChamberProps> = ({ apiOnline }) => {
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [activeSession, setActiveSession] = useState<SessionState | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);

  const [personaId, setPersonaId] = useState<PersonaId>('wife');
  const [scene, setScene] = useState<string>('royal_chambers');
  const [mood, setMood] = useState<MoodId>('tense');
  const [sampling, setSampling] = useState<SamplingParams>({ ...DEFAULT_SAMPLING });

  const [showSampling, setShowSampling] = useState<boolean>(false);
  const [showHistory, setShowHistory] = useState<boolean>(true);
  const [inputText, setInputText] = useState<string>('');
  const [isStreaming, setIsStreaming] = useState<boolean>(false);
  const [streamingText, setStreamingText] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [loadingSession, setLoadingSession] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activePersona = PERSONA_MAP[personaId] ?? PERSONAS[0];

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [turns, streamingText]);

  const refreshSessionsList = async () => {
    try {
      const list = await listSessions(50);
      setSessions(list);
      return list;
    } catch {
      return [];
    }
  };

  const applySessionState = (st: SessionState) => {
    setActiveSession(st);
    setPersonaId(st.persona_id);
    setScene(st.scene);
    setMood(st.mood);
    setTurns(st.turns ?? []);
    if (st.sampling) {
      setSampling({
        temperature: st.sampling.temperature ?? DEFAULT_SAMPLING.temperature,
        top_k: st.sampling.top_k ?? DEFAULT_SAMPLING.top_k,
        min_p: st.sampling.min_p ?? DEFAULT_SAMPLING.min_p,
        top_p: st.sampling.top_p ?? DEFAULT_SAMPLING.top_p,
        repetition_penalty:
          st.sampling.repetition_penalty ?? DEFAULT_SAMPLING.repetition_penalty,
        max_new_tokens: st.sampling.max_new_tokens ?? DEFAULT_SAMPLING.max_new_tokens,
      });
    }
  };

  useEffect(() => {
    let cancelled = false;
    const init = async () => {
      setLoadingSession(true);
      setErrorMsg(null);
      try {
        const list = await listSessions(50);
        if (cancelled) return;
        setSessions(list);
        if (list.length > 0) {
          const loaded = await getSession(list[0].session_id);
          if (!cancelled) applySessionState(loaded);
        } else {
          const created = await createSession({
            persona_id: 'wife',
            scene: 'royal_chambers',
            mood: 'tense',
            sampling: DEFAULT_SAMPLING,
          });
          if (!cancelled) {
            applySessionState(created);
            await refreshSessionsList();
          }
        }
      } catch (err) {
        if (!cancelled) {
          setErrorMsg(
            err instanceof Error ? err.message : 'Unable to connect to Lecter API',
          );
        }
      } finally {
        if (!cancelled) setLoadingSession(false);
      }
    };
    init();
    return () => {
      cancelled = true;
    };
  }, []);

  const ensureSession = async (): Promise<SessionState> => {
    if (activeSession) return activeSession;
    const created = await createSession({
      persona_id: personaId,
      scene,
      mood,
      sampling,
    });
    applySessionState(created);
    await refreshSessionsList();
    return created;
  };

  const handleSelectPersona = async (nextPersona: PersonaId) => {
    if (isStreaming) return;
    const meta = PERSONA_MAP[nextPersona];
    const nextScene = meta.defaultScene;
    const nextMood = meta.defaultMood;
    setPersonaId(nextPersona);
    setScene(nextScene);
    setMood(nextMood);
    setErrorMsg(null);

    if (activeSession) {
      try {
        const updated = await updateSession(activeSession.session_id, {
          persona_id: nextPersona,
          scene: nextScene,
          mood: nextMood,
        });
        setActiveSession(updated);
        await refreshSessionsList();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to update persona');
      }
    }
  };

  const handleSceneChange = async (nextScene: string) => {
    if (isStreaming) return;
    setScene(nextScene);
    if (activeSession) {
      try {
        const updated = await updateSession(activeSession.session_id, { scene: nextScene });
        setActiveSession(updated);
        await refreshSessionsList();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to update scene');
      }
    }
  };

  const handleMoodChange = async (nextMood: MoodId) => {
    if (isStreaming) return;
    setMood(nextMood);
    if (activeSession) {
      try {
        const updated = await updateSession(activeSession.session_id, { mood: nextMood });
        setActiveSession(updated);
        await refreshSessionsList();
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Failed to update mood');
      }
    }
  };

  const handleNewSession = async () => {
    if (isStreaming) return;
    setErrorMsg(null);
    try {
      const created = await createSession({
        persona_id: personaId,
        scene,
        mood,
        sampling,
      });
      applySessionState(created);
      await refreshSessionsList();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to create session');
    }
  };

  const handleSwitchSession = async (sessionId: string) => {
    if (isStreaming || sessionId === activeSession?.session_id) return;
    setLoadingSession(true);
    setErrorMsg(null);
    try {
      const loaded = await getSession(sessionId);
      applySessionState(loaded);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load session');
    } finally {
      setLoadingSession(false);
    }
  };

  const handleDeleteSession = async (
    e: React.MouseEvent,
    sessionId: string,
  ) => {
    e.stopPropagation();
    if (isStreaming) return;
    setErrorMsg(null);
    try {
      await deleteSession(sessionId);
      const updatedList = await refreshSessionsList();
      if (activeSession?.session_id === sessionId) {
        if (updatedList.length > 0) {
          const next = await getSession(updatedList[0].session_id);
          applySessionState(next);
        } else {
          const fresh = await createSession({
            persona_id: personaId,
            scene,
            mood,
            sampling,
          });
          applySessionState(fresh);
          await refreshSessionsList();
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to delete session');
    }
  };

  const handleUndo = async () => {
    if (isStreaming || !activeSession || turns.length === 0) return;
    setErrorMsg(null);
    try {
      const res = await undoSession(activeSession.session_id);
      applySessionState(res.session);
      await refreshSessionsList();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to undo turn');
    }
  };

  const handleResetConversation = async () => {
    if (isStreaming) return;
    await handleNewSession();
  };

  const handleStopStream = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    if (streamingText.trim().length > 0) {
      setTurns((prev) => [
        ...prev,
        {
          speaker: 'lecter',
          text: streamingText,
          ts: new Date().toISOString(),
          stats: null,
        },
      ]);
    }
    setStreamingText('');
    setIsStreaming(false);
  };

  const handleSendMessage = async (overrideMessage?: string) => {
    const message = (overrideMessage ?? inputText).trim();
    if (!message || isStreaming) return;

    setErrorMsg(null);
    if (!overrideMessage) setInputText('');

    let session: SessionState;
    try {
      session = await ensureSession();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Could not start session');
      return;
    }

    const userTurn: Turn = {
      speaker: 'user',
      text: message,
      ts: new Date().toISOString(),
    };
    setTurns((prev) => [...prev, userTurn]);
    setIsStreaming(true);
    setStreamingText('');

    const controller = new AbortController();
    abortRef.current = controller;
    let accumulated = '';

    await streamChat(
      session.session_id,
      message,
      sampling,
      {
        onToken: (delta) => {
          accumulated += delta;
          setStreamingText(accumulated);
        },
        onDone: ({ text, stats }) => {
          const finalText = text || accumulated;
          setTurns((prev) => [
            ...prev,
            {
              speaker: 'lecter',
              text: finalText,
              ts: new Date().toISOString(),
              stats: stats ?? null,
            },
          ]);
          setStreamingText('');
          setIsStreaming(false);
          abortRef.current = null;
          refreshSessionsList();
        },
        onError: (err) => {
          setErrorMsg(err.message);
          setIsStreaming(false);
          setStreamingText('');
          abortRef.current = null;
        },
      },
      controller.signal,
    );
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage();
    }
  };

  const renderStatsBar = (stats?: GenerationStats | null) => {
    if (!stats) return null;
    return (
      <div className="turn-telemetry">
        <span className="telemetry-pill highlight">
          <Clock size={11} /> TTFT {stats.ttft_ms.toFixed(1)} ms
        </span>
        <span className="telemetry-pill highlight">
          <Zap size={11} /> {stats.tokens_per_sec.toFixed(1)} tok/s
        </span>
        <span className="telemetry-pill">
          {stats.generated_tokens} tok · {stats.total_ms.toFixed(0)} ms
        </span>
        {stats.kv_cache_reused && (
          <span className="telemetry-pill kv">KV Cached</span>
        )}
        <span className="telemetry-pill muted">{stats.stop_reason}</span>
      </div>
    );
  };

  return (
    <div className="chamber-layout">
      {/* Left Sidebar */}
      <aside className="chamber-sidebar">
        {/* Persona Selector */}
        <section className="panel-card">
          <div className="panel-header">
            <h2 className="panel-title">
              <Flame size={15} /> Royal Audience
            </h2>
            <span className="panel-subtitle">6 Personas</span>
          </div>
          <div className="persona-grid">
            {PERSONAS.map((p) => {
              const selected = p.id === personaId;
              return (
                <button
                  key={p.id}
                  type="button"
                  disabled={isStreaming}
                  className={`persona-card ${selected ? 'selected' : ''}`}
                  style={{ '--persona-accent': p.accent } as React.CSSProperties}
                  onClick={() => handleSelectPersona(p.id)}
                >
                  <div className="persona-card-top">
                    <span className="persona-dot" />
                    <span className="persona-name">{p.name}</span>
                  </div>
                  <span className="persona-role">{p.role}</span>
                </button>
              );
            })}
          </div>
        </section>

        {/* Scene & Mood */}
        <section className="panel-card">
          <div className="panel-header">
            <h2 className="panel-title">Chamber Setting</h2>
          </div>
          <div className="setting-fields">
            <label className="field-label">
              <span>Scene</span>
              <select
                value={scene}
                disabled={isStreaming}
                onChange={(e) => handleSceneChange(e.target.value)}
                className="royal-select"
              >
                {SCENES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
                {!SCENES.some((s) => s.id === scene) && (
                  <option value={scene}>{formatSceneLabel(scene)}</option>
                )}
              </select>
            </label>

            <div className="field-label">
              <span>Mood</span>
              <div className="mood-pills">
                {MOODS.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    disabled={isStreaming}
                    className={`mood-pill ${mood === m.id ? 'active' : ''}`}
                    onClick={() => handleMoodChange(m.id)}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Collapsible Sampling Controls */}
        <section className="panel-card">
          <button
            type="button"
            className="collapsible-trigger"
            onClick={() => setShowSampling((v) => !v)}
          >
            <span className="panel-title">
              <Sliders size={15} /> Sampling Controls
            </span>
            {showSampling ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </button>

          {showSampling && (
            <div className="sampling-body">
              <div className="slider-row">
                <div className="slider-meta">
                  <span>Temperature</span>
                  <code>{sampling.temperature.toFixed(2)}</code>
                </div>
                <input
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={sampling.temperature}
                  onChange={(e) =>
                    setSampling((s) => ({ ...s, temperature: parseFloat(e.target.value) }))
                  }
                />
              </div>

              <div className="slider-row">
                <div className="slider-meta">
                  <span>Top-K</span>
                  <code>{sampling.top_k}</code>
                </div>
                <input
                  type="range"
                  min={0}
                  max={200}
                  step={5}
                  value={sampling.top_k}
                  onChange={(e) =>
                    setSampling((s) => ({ ...s, top_k: parseInt(e.target.value, 10) }))
                  }
                />
              </div>

              <div className="slider-row">
                <div className="slider-meta">
                  <span>Min-P</span>
                  <code>{sampling.min_p.toFixed(2)}</code>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.5}
                  step={0.01}
                  value={sampling.min_p}
                  onChange={(e) =>
                    setSampling((s) => ({ ...s, min_p: parseFloat(e.target.value) }))
                  }
                />
              </div>

              <div className="slider-row">
                <div className="slider-meta">
                  <span>Top-P</span>
                  <code>{sampling.top_p.toFixed(2)}</code>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={1}
                  step={0.02}
                  value={sampling.top_p}
                  onChange={(e) =>
                    setSampling((s) => ({ ...s, top_p: parseFloat(e.target.value) }))
                  }
                />
              </div>

              <div className="slider-row">
                <div className="slider-meta">
                  <span>Repetition Penalty</span>
                  <code>{sampling.repetition_penalty.toFixed(2)}</code>
                </div>
                <input
                  type="range"
                  min={1.0}
                  max={2.0}
                  step={0.02}
                  value={sampling.repetition_penalty}
                  onChange={(e) =>
                    setSampling((s) => ({
                      ...s,
                      repetition_penalty: parseFloat(e.target.value),
                    }))
                  }
                />
              </div>

              <div className="slider-row">
                <div className="slider-meta">
                  <span>Max New Tokens</span>
                  <code>{sampling.max_new_tokens}</code>
                </div>
                <input
                  type="range"
                  min={32}
                  max={512}
                  step={16}
                  value={sampling.max_new_tokens}
                  onChange={(e) =>
                    setSampling((s) => ({
                      ...s,
                      max_new_tokens: parseInt(e.target.value, 10),
                    }))
                  }
                />
              </div>

              <button
                type="button"
                className="btn-ghost-sm"
                onClick={() => setSampling({ ...DEFAULT_SAMPLING })}
              >
                Reset Sampling Defaults
              </button>
            </div>
          )}
        </section>

        {/* Session History */}
        <section className="panel-card">
          <div className="panel-header">
            <button
              type="button"
              className="collapsible-trigger inline"
              onClick={() => setShowHistory((v) => !v)}
            >
              <span className="panel-title">
                <History size={15} /> Sessions ({sessions.length})
              </span>
              {showHistory ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </button>
            <button
              type="button"
              className="icon-btn"
              title="New Session"
              disabled={isStreaming}
              onClick={handleNewSession}
            >
              <Plus size={15} />
            </button>
          </div>

          {showHistory && (
            <div className="session-list">
              {sessions.length === 0 ? (
                <div className="empty-sessions">No saved sessions yet</div>
              ) : (
                sessions.map((s) => {
                  const pMeta = PERSONA_MAP[s.persona_id];
                  const isCurrent = s.session_id === activeSession?.session_id;
                  return (
                    <div
                      key={s.session_id}
                      role="button"
                      tabIndex={0}
                      className={`session-item ${isCurrent ? 'active' : ''}`}
                      onClick={() => handleSwitchSession(s.session_id)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter') handleSwitchSession(s.session_id);
                      }}
                    >
                      <div className="session-item-main">
                        <span className="session-persona">
                          {pMeta?.name ?? s.persona_id}
                        </span>
                        <span className="session-meta">
                          {formatSceneLabel(s.scene)} · {s.mood} · {s.turn_count} turns
                        </span>
                      </div>
                      <button
                        type="button"
                        className="session-del"
                        title="Delete Session"
                        onClick={(e) => handleDeleteSession(e, s.session_id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  );
                })
              )}
            </div>
          )}
        </section>
      </aside>

      {/* Main Chat Panel */}
      <section className="chat-main panel-card">
        <div className="chat-toolbar">
          <div className="chat-context-badges">
            <span
              className="ctx-badge persona"
              style={{ '--persona-accent': activePersona.accent } as React.CSSProperties}
            >
              {activePersona.name}
            </span>
            <span className="ctx-badge">{formatSceneLabel(scene)}</span>
            <span className="ctx-badge mood">{mood}</span>
            {activeSession && (
              <span className="ctx-badge id">#{activeSession.session_id.slice(0, 8)}</span>
            )}
          </div>

          <div className="chat-actions">
            <button
              type="button"
              className="btn-secondary"
              disabled={isStreaming || turns.length === 0}
              onClick={handleUndo}
              title="Undo last exchange"
            >
              <Undo2 size={14} />
              <span>Undo</span>
            </button>
            <button
              type="button"
              className="btn-secondary"
              disabled={isStreaming}
              onClick={handleResetConversation}
              title="Start fresh conversation"
            >
              <RotateCcw size={14} />
              <span>Reset</span>
            </button>
          </div>
        </div>

        {errorMsg && (
          <div className="error-banner" role="alert">
            <span>{errorMsg}</span>
            <button type="button" onClick={() => setErrorMsg(null)}>
              Dismiss
            </button>
          </div>
        )}

        <div className="chat-transcript">
          {loadingSession ? (
            <div className="chat-empty">
              <div className="spinner" />
              <p>Summoning the royal chamber…</p>
            </div>
          ) : turns.length === 0 && !isStreaming ? (
            <div className="chat-empty">
              <div className="empty-crest">
                <Sparkles size={24} />
              </div>
              <h3>Address King Lecter as {activePersona.name}</h3>
              <p>
                Speaking in <strong>{formatSceneLabel(scene)}</strong> with a{' '}
                <strong>{mood}</strong> mood. Choose a royal prompt or speak your own words.
              </p>
              <div className="starter-prompts">
                {activePersona.prompts.map((prompt, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className="starter-prompt-btn"
                    disabled={!apiOnline}
                    onClick={() => handleSendMessage(prompt)}
                  >
                    “{prompt}”
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {turns.map((turn, idx) => {
                const isLecter = turn.speaker === 'lecter';
                return (
                  <div
                    key={`${turn.ts}-${idx}`}
                    className={`message-row ${isLecter ? 'lecter' : 'user'}`}
                  >
                    <div className="message-bubble">
                      <div className="message-author">
                        <span>{isLecter ? 'King Lecter' : activePersona.name}</span>
                        <span className="message-role-tag">
                          {isLecter ? 'Sovereign of Asguard' : activePersona.role}
                        </span>
                      </div>
                      <div className="message-text">{turn.text}</div>
                      {isLecter && renderStatsBar(turn.stats)}
                    </div>
                  </div>
                );
              })}

              {isStreaming && (
                <div className="message-row lecter">
                  <div className="message-bubble streaming">
                    <div className="message-author">
                      <span>King Lecter</span>
                      <span className="streaming-pill">Streaming SSE…</span>
                    </div>
                    <div className="message-text">
                      {streamingText}
                      <span className="stream-cursor" aria-hidden="true">
                        ▋
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="chat-composer">
          <textarea
            ref={textareaRef}
            className="composer-input"
            rows={2}
            placeholder={
              apiOnline
                ? `Speak to King Lecter as ${activePersona.name}… (Enter to send, Shift+Enter for newline)`
                : 'Waiting for Lecter API connection…'
            }
            value={inputText}
            disabled={isStreaming}
            onChange={(e) => setInputText(e.target.value)}
            onKeyDown={handleKeyDown}
          />
          {isStreaming ? (
            <button
              type="button"
              className="btn-stop"
              onClick={handleStopStream}
              title="Stop streaming"
            >
              <Square size={15} />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="button"
              className="btn-send"
              disabled={!inputText.trim() || !apiOnline}
              onClick={() => handleSendMessage()}
            >
              <Send size={15} />
              <span>Send</span>
            </button>
          )}
        </div>
      </section>
    </div>
  );
};
