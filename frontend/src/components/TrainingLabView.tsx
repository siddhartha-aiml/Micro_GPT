import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Clock,
  Cpu,
  Database,
  Flame,
  Gauge,
  Layers,
  MessageSquareQuote,
  Radio,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  TrendingDown,
  Zap,
} from 'lucide-react';
import {
  TRAINING_STREAM_URL,
  fetchTrainingMetrics,
  fetchTrainingSamples,
  fetchTrainingStatus,
} from '../api';
import { PERSONA_MAP } from '../constants';
import {
  PersonaId,
  TrainingMetricPoint,
  TrainingRunStatus,
  TrainingSampleEntry,
  TrainingStatusType,
} from '../types';
import { ChartSeries, TelemetryChart } from './TelemetryChart';

interface TrainingLabViewProps {
  onStatusChange?: (status: TrainingStatusType) => void;
}

function fmtInt(n?: number | null): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  return Math.round(n).toLocaleString('en-US');
}

function fmtCompact(n?: number | null): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  const abs = Math.abs(n);
  if (abs >= 1e15) return `${(n / 1e15).toFixed(2)} P`;
  if (abs >= 1e12) return `${(n / 1e12).toFixed(2)} T`;
  if (abs >= 1e9) return `${(n / 1e9).toFixed(2)} B`;
  if (abs >= 1e6) return `${(n / 1e6).toFixed(2)} M`;
  if (abs >= 1e3) return `${(n / 1e3).toFixed(1)} k`;
  return n.toFixed(0);
}

function fmtEta(sec?: number | null): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return '—';
  if (sec < 60) return `${Math.round(sec)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  if (m < 60) return `${m}m ${s}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

function fmtSci(n?: number | null, digits = 2): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return '—';
  if (n === 0) return '0';
  if (Math.abs(n) < 1e-2 || Math.abs(n) >= 1e4) return n.toExponential(digits);
  return n.toFixed(digits + 2);
}

function naturalLayerSort(a: string, b: string): number {
  const rank = (name: string): [number, number, string] => {
    if (name.includes('tok_emb') || name.includes('embed')) return [0, 0, name];
    const match = name.match(/(\d+)/);
    if (match && (name.includes('block') || name.includes('layer'))) {
      return [1, parseInt(match[1], 10), name];
    }
    if (name.includes('norm_f') || name.includes('final')) return [2, 0, name];
    if (name.includes('lm_head')) return [3, 0, name];
    return [4, 0, name];
  };
  const ra = rank(a);
  const rb = rank(b);
  if (ra[0] !== rb[0]) return ra[0] - rb[0];
  if (ra[1] !== rb[1]) return ra[1] - rb[1];
  return ra[2].localeCompare(rb[2]);
}

function getUpdateHealth(ratio?: number): {
  label: string;
  cls: 'healthy' | 'warn' | 'danger' | 'low';
} {
  if (ratio === undefined || !Number.isFinite(ratio)) {
    return { label: 'N/A', cls: 'low' };
  }
  if (ratio >= 1e-4 && ratio <= 1e-2) return { label: 'Healthy', cls: 'healthy' };
  if (ratio > 1e-2 && ratio <= 5e-2) return { label: 'High', cls: 'warn' };
  if (ratio > 5e-2) return { label: 'Spiking', cls: 'danger' };
  return { label: 'Low', cls: 'low' };
}

function mergeMetric(
  prev: TrainingMetricPoint[],
  incoming: TrainingMetricPoint,
): TrainingMetricPoint[] {
  const key = `${incoming.stage ?? ''}:${incoming.step}`;
  const idx = prev.findIndex((m) => `${m.stage ?? ''}:${m.step}` === key);
  if (idx >= 0) {
    const next = [...prev];
    next[idx] = incoming;
    return next;
  }
  const next = [...prev, incoming];
  if (next.length > 5000) next.shift();
  return next;
}

function mergeSample(
  prev: TrainingSampleEntry[],
  incoming: TrainingSampleEntry,
): TrainingSampleEntry[] {
  const key = `${incoming.stage ?? ''}:${incoming.step}`;
  const idx = prev.findIndex((s) => `${s.stage ?? ''}:${s.step}` === key);
  if (idx >= 0) {
    const next = [...prev];
    next[idx] = incoming;
    return next;
  }
  return [...prev, incoming];
}

export const TrainingLabView: React.FC<TrainingLabViewProps> = ({ onStatusChange }) => {
  const [runStatus, setRunStatus] = useState<TrainingRunStatus>({ status: 'idle' });
  const [metrics, setMetrics] = useState<TrainingMetricPoint[]>([]);
  const [samples, setSamples] = useState<TrainingSampleEntry[]>([]);
  const [sseState, setSseState] = useState<'connecting' | 'live' | 'polling'>('connecting');
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [newestSamplesFirst, setNewestSamplesFirst] = useState<boolean>(true);

  const lastRunIdRef = useRef<string | null | undefined>(undefined);
  const eventSourceRef = useRef<EventSource | null>(null);

  const applyStatus = useCallback(
    (next: TrainingRunStatus) => {
      if (
        lastRunIdRef.current !== undefined &&
        next.run_id &&
        lastRunIdRef.current &&
        next.run_id !== lastRunIdRef.current
      ) {
        // New training run started: reset local buffers
        setMetrics([]);
        setSamples([]);
      }
      if (next.run_id) {
        lastRunIdRef.current = next.run_id;
      }
      setRunStatus(next);
      onStatusChange?.(next.status ?? 'idle');
    },
    [onStatusChange],
  );

  const loadSnapshot = useCallback(async () => {
    setError(null);
    try {
      const [st, mRes, sRes] = await Promise.all([
        fetchTrainingStatus(),
        fetchTrainingMetrics(0, 5000),
        fetchTrainingSamples(),
      ]);
      applyStatus(st);
      setMetrics(mRes.metrics ?? []);
      setSamples(sRes.samples ?? []);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to fetch training telemetry');
    } finally {
      setLoading(false);
    }
  }, [applyStatus]);

  useEffect(() => {
    let disposed = false;
    let pollTimer: number | null = null;

    loadSnapshot();

    const connectSse = () => {
      if (disposed) return;
      setSseState('connecting');
      const es = new EventSource(TRAINING_STREAM_URL);
      eventSourceRef.current = es;

      es.onopen = () => {
        if (!disposed) {
          setSseState('live');
          setError(null);
        }
      };

      es.addEventListener('status', (ev) => {
        if (disposed) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as TrainingRunStatus;
          applyStatus(parsed);
        } catch {
          // ignore malformed payload
        }
      });

      es.addEventListener('metric', (ev) => {
        if (disposed) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as TrainingMetricPoint;
          setMetrics((prev) => mergeMetric(prev, parsed));
        } catch {
          // ignore
        }
      });

      es.addEventListener('sample', (ev) => {
        if (disposed) return;
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as TrainingSampleEntry;
          setSamples((prev) => mergeSample(prev, parsed));
        } catch {
          // ignore
        }
      });

      es.onerror = () => {
        if (disposed) return;
        setSseState('polling');
      };
    };

    connectSse();

    // Fallback poll when SSE is disconnected/reconnecting
    pollTimer = window.setInterval(() => {
      if (eventSourceRef.current?.readyState !== EventSource.OPEN) {
        loadSnapshot();
      }
    }, 4500);

    return () => {
      disposed = true;
      eventSourceRef.current?.close();
      eventSourceRef.current = null;
      if (pollTimer !== null) window.clearInterval(pollTimer);
    };
  }, [applyStatus, loadSnapshot]);

  const latestMetric: TrainingMetricPoint | null = useMemo(() => {
    if (metrics.length > 0) return metrics[metrics.length - 1];
    return runStatus.latest_metrics ?? null;
  }, [metrics, runStatus.latest_metrics]);

  const progressPct = useMemo(() => {
    if (runStatus.progress_pct !== undefined && runStatus.progress_pct !== null) {
      return Math.max(0, Math.min(100, runStatus.progress_pct));
    }
    const cur = runStatus.current_step ?? latestMetric?.step ?? 0;
    const max = runStatus.max_steps ?? latestMetric?.max_steps ?? 0;
    if (max <= 0) return 0;
    return Math.max(0, Math.min(100, (cur / max) * 100));
  }, [runStatus, latestMetric]);

  const isRunning =
    runStatus.status === 'pretrain' ||
    runStatus.status === 'sft' ||
    runStatus.status === 'preparing' ||
    runStatus.status === 'evaluating';

  // Chart Series Builders
  const lossSeries: ChartSeries[] = useMemo(() => {
    const trainPts = metrics
      .filter((m) => typeof m.train_loss === 'number' && Number.isFinite(m.train_loss))
      .map((m) => ({ step: m.step, value: m.train_loss! }));
    const emaPts = metrics
      .filter((m) => typeof m.ema_loss === 'number' && Number.isFinite(m.ema_loss))
      .map((m) => ({ step: m.step, value: m.ema_loss! }));
    const valPts = metrics
      .filter((m) => typeof m.val_loss === 'number' && Number.isFinite(m.val_loss))
      .map((m) => ({ step: m.step, value: m.val_loss! }));

    return [
      { id: 'train_loss', label: 'Train Loss', color: '#7a9ec2', points: trainPts, dashed: true },
      { id: 'ema_loss', label: 'EMA Loss', color: '#f2cf7e', points: emaPts },
      { id: 'val_loss', label: 'Val Loss', color: '#e05255', points: valPts, markersOnly: true },
    ];
  }, [metrics]);

  const pplSeries: ChartSeries[] = useMemo(() => {
    const trainPpl = metrics
      .filter((m) => typeof m.train_ppl === 'number' && Number.isFinite(m.train_ppl))
      .map((m) => ({ step: m.step, value: m.train_ppl! }));
    const valPpl = metrics
      .filter((m) => typeof m.val_ppl === 'number' && Number.isFinite(m.val_ppl))
      .map((m) => ({ step: m.step, value: m.val_ppl! }));

    return [
      { id: 'train_ppl', label: 'Train PPL', color: '#d4a853', points: trainPpl },
      { id: 'val_ppl', label: 'Val PPL', color: '#e05255', points: valPpl, markersOnly: true },
    ];
  }, [metrics]);

  const lrSeries: ChartSeries[] = useMemo(() => {
    const lrPts = metrics
      .filter((m) => typeof m.lr === 'number' && Number.isFinite(m.lr))
      .map((m) => ({ step: m.step, value: m.lr! }));
    return [
      {
        id: 'lr',
        label: 'Learning Rate',
        color: '#63c796',
        points: lrPts,
        formatValue: (v) => v.toExponential(2),
      },
    ];
  }, [metrics]);

  const gradSeries: ChartSeries[] = useMemo(() => {
    const prePts = metrics
      .filter(
        (m) => typeof m.grad_norm_pre_clip === 'number' && Number.isFinite(m.grad_norm_pre_clip),
      )
      .map((m) => ({ step: m.step, value: m.grad_norm_pre_clip! }));
    const postPts = metrics
      .filter(
        (m) => typeof m.grad_norm_post_clip === 'number' && Number.isFinite(m.grad_norm_post_clip),
      )
      .map((m) => ({ step: m.step, value: m.grad_norm_post_clip! }));

    return [
      { id: 'pre_clip', label: 'Pre-Clip L2', color: '#e05255', points: prePts, dashed: true },
      { id: 'post_clip', label: 'Post-Clip L2', color: '#d4a853', points: postPts },
    ];
  }, [metrics]);

  const throughputSeries: ChartSeries[] = useMemo(() => {
    const tpsPts = metrics
      .filter((m) => typeof m.tokens_per_sec === 'number' && Number.isFinite(m.tokens_per_sec))
      .map((m) => ({ step: m.step, value: m.tokens_per_sec! }));
    const msPts = metrics
      .filter((m) => typeof m.step_time_ms === 'number' && Number.isFinite(m.step_time_ms))
      .map((m) => ({ step: m.step, value: m.step_time_ms! }));

    return [
      {
        id: 'tps',
        label: 'Tokens/sec',
        color: '#63c796',
        points: tpsPts,
        yAxis: 'left',
        formatValue: (v) => `${Math.round(v).toLocaleString()} tok/s`,
      },
      {
        id: 'step_ms',
        label: 'Step Time (ms)',
        color: '#b084e8',
        points: msPts,
        yAxis: 'right',
        dashed: true,
        formatValue: (v) => `${v.toFixed(1)} ms`,
      },
    ];
  }, [metrics]);

  const logitSeries: ChartSeries[] = useMemo(() => {
    const maxPts = metrics
      .filter((m) => typeof m.max_logit === 'number' && Number.isFinite(m.max_logit))
      .map((m) => ({ step: m.step, value: m.max_logit! }));
    const stdPts = metrics
      .filter((m) => typeof m.logit_std === 'number' && Number.isFinite(m.logit_std))
      .map((m) => ({ step: m.step, value: m.logit_std! }));

    return [
      { id: 'max_logit', label: 'Max |Logit|', color: '#e08b4a', points: maxPts },
      { id: 'logit_std', label: 'Logit Std', color: '#7a9ec2', points: stdPts, dashed: true },
    ];
  }, [metrics]);

  // Layer-wise Diagnostics rows
  const layerRows = useMemo(() => {
    if (!latestMetric) return [];
    const grads = latestMetric.layer_grad_norms ?? {};
    const weights = latestMetric.layer_weight_norms ?? {};
    const updates = latestMetric.layer_update_ratios ?? {};

    const names = Array.from(
      new Set([...Object.keys(grads), ...Object.keys(weights), ...Object.keys(updates)]),
    ).sort(naturalLayerSort);

    const maxGrad = Math.max(...names.map((n) => grads[n] ?? 0), 1e-9);
    const maxWeight = Math.max(...names.map((n) => weights[n] ?? 0), 1e-9);
    const maxUpdate = Math.max(...names.map((n) => updates[n] ?? 0), 1e-9);

    return names.map((name) => ({
      name,
      gradNorm: grads[name],
      weightNorm: weights[name],
      updateRatio: updates[name],
      gradPct: ((grads[name] ?? 0) / maxGrad) * 100,
      weightPct: ((weights[name] ?? 0) / maxWeight) * 100,
      updatePct: ((updates[name] ?? 0) / maxUpdate) * 100,
      health: getUpdateHealth(updates[name]),
    }));
  }, [latestMetric]);

  const orderedSamples = useMemo(() => {
    const sorted = [...samples].sort((a, b) => a.step - b.step);
    return newestSamplesFirst ? sorted.reverse() : sorted;
  }, [samples, newestSamplesFirst]);

  if (loading) {
    return (
      <div className="mc-loading panel-card">
        <div className="spinner" />
        <p>Connecting to Frontier-Lab telemetry stream…</p>
      </div>
    );
  }

  return (
    <div className="lab-container">
      {/* Top Frontier Telemetry Ribbon */}
      <section className="panel-card lab-ribbon">
        <div className="lab-ribbon-top">
          <div className="lab-run-identity">
            <span className={`stage-badge ${isRunning ? 'live' : runStatus.status}`}>
              <Flame size={13} />
              {(runStatus.stage || runStatus.status || 'idle').toUpperCase()}
            </span>
            <h2 className="lab-run-title">
              {runStatus.run_id ? `Run: ${runStatus.run_id}` : 'Frontier Training Telemetry'}
            </h2>
            {runStatus.message && <span className="lab-run-msg">{runStatus.message}</span>}
          </div>

          <div className="lab-ribbon-controls">
            <span className={`sse-pill ${sseState}`}>
              <Radio size={12} />
              {sseState === 'live'
                ? 'SSE Live'
                : sseState === 'connecting'
                  ? 'Connecting…'
                  : 'Polling Fallback'}
            </span>
            <button type="button" className="btn-secondary" onClick={loadSnapshot}>
              <RefreshCw size={13} /> Refresh
            </button>
          </div>
        </div>

        {/* Progress Bar */}
        <div className="lab-progress-wrap">
          <div className="lab-progress-meta">
            <span>
              Step <code>{fmtInt(runStatus.current_step ?? latestMetric?.step)}</code> /{' '}
              <code>{fmtInt(runStatus.max_steps ?? latestMetric?.max_steps)}</code>
            </span>
            <span>
              <code>{progressPct.toFixed(1)}%</code> · ETA{' '}
              <code>{fmtEta(runStatus.eta_seconds)}</code>
            </span>
          </div>
          <div className="lab-progress-track">
            <div
              className={`lab-progress-fill ${isRunning ? 'animated' : ''}`}
              style={{ width: `${progressPct}%` }}
            />
          </div>
        </div>

        {/* Frontier KPI Strip */}
        <div className="lab-kpi-strip">
          <div className="lab-kpi">
            <span className="lab-kpi-label">
              <Database size={12} /> Tokens Seen
            </span>
            <strong className="lab-kpi-val">
              {fmtCompact(runStatus.tokens_seen ?? latestMetric?.tokens_seen)}
            </strong>
            <span className="lab-kpi-sub">
              FLOPs: {fmtCompact(latestMetric?.est_flops_total)}
            </span>
          </div>

          <div className="lab-kpi">
            <span className="lab-kpi-label">
              <Zap size={12} /> Throughput
            </span>
            <strong className="lab-kpi-val">
              {latestMetric?.tokens_per_sec
                ? `${Math.round(latestMetric.tokens_per_sec).toLocaleString()} tok/s`
                : '—'}
            </strong>
            <span className="lab-kpi-sub">
              {latestMetric?.est_tflops_per_sec
                ? `${latestMetric.est_tflops_per_sec.toFixed(3)} TFLOP/s`
                : '—'}{' '}
              · {latestMetric?.step_time_ms ? `${latestMetric.step_time_ms.toFixed(0)} ms` : '—'}
            </span>
          </div>

          <div className="lab-kpi">
            <span className="lab-kpi-label">
              <TrendingDown size={12} /> Loss / PPL
            </span>
            <strong className="lab-kpi-val">
              {latestMetric?.train_loss !== undefined && latestMetric?.train_loss !== null
                ? latestMetric.train_loss.toFixed(4)
                : '—'}{' '}
              <small>
                (PPL {latestMetric?.train_ppl ? latestMetric.train_ppl.toFixed(2) : '—'})
              </small>
            </strong>
            <span className="lab-kpi-sub">
              Best Val:{' '}
              {runStatus.best_val_loss !== undefined && runStatus.best_val_loss !== null
                ? runStatus.best_val_loss.toFixed(4)
                : '—'}
            </span>
          </div>

          <div className="lab-kpi">
            <span className="lab-kpi-label">
              <Gauge size={12} /> Current LR
            </span>
            <strong className="lab-kpi-val">{fmtSci(latestMetric?.lr, 2)}</strong>
            <span className="lab-kpi-sub">
              Clip Rate:{' '}
              {latestMetric?.clip_rate_pct !== undefined && latestMetric?.clip_rate_pct !== null
                ? `${latestMetric.clip_rate_pct.toFixed(1)}%`
                : '—'}
            </span>
          </div>

          <div className="lab-kpi">
            <span className="lab-kpi-label">
              <Cpu size={12} /> Device &amp; Memory
            </span>
            <strong className="lab-kpi-val">
              {(runStatus.device ?? '—').toUpperCase()}
            </strong>
            <span className="lab-kpi-sub">
              {latestMetric?.mem_allocated_mb
                ? `${latestMetric.mem_allocated_mb.toFixed(0)} MB`
                : '—'}{' '}
              · {fmtCompact(runStatus.total_params)} params
            </span>
          </div>
        </div>
      </section>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {/* 6 Live Metric Charts (2-col grid) */}
      <section className="lab-charts-grid">
        <TelemetryChart
          title="Training & Validation Loss"
          subtitle="Raw cross-entropy, EMA smoothed, and periodic eval loss"
          series={lossSeries}
          allowLogToggle
          leftAxisLabel="Loss"
        />

        <TelemetryChart
          title="Perplexity (Train & Val)"
          subtitle="Exponentiated loss trajectory across training steps"
          series={pplSeries}
          allowLogToggle
          defaultLog
          leftAxisLabel="PPL"
        />

        <TelemetryChart
          title="Learning Rate Schedule"
          subtitle="Cosine warmup and decay profile"
          series={lrSeries}
          leftAxisLabel="LR"
        />

        <TelemetryChart
          title="Gradient Norm & Clipping"
          subtitle="Pre-clip vs post-clip global L2 gradient norm"
          badge={
            latestMetric?.clip_rate_pct !== undefined && latestMetric?.clip_rate_pct !== null
              ? `Clip ${latestMetric.clip_rate_pct.toFixed(1)}%`
              : undefined
          }
          series={gradSeries}
          leftAxisLabel="L2 Norm"
        />

        <TelemetryChart
          title="Throughput & Step Latency"
          subtitle="Tokens/sec (left) vs wall-clock step ms (right)"
          series={throughputSeries}
          leftAxisLabel="tok/s"
          rightAxisLabel="ms/step"
        />

        <TelemetryChart
          title="Logit Stability"
          subtitle="Max |logit| and logit std-dev (watch for z-loss / overflow drift)"
          series={logitSeries}
          leftAxisLabel="Logit"
        />
      </section>

      {/* Layer-Wise Diagnostics Panel */}
      <section className="panel-card mc-section">
        <div className="panel-header wrap">
          <div>
            <h3 className="panel-title">
              <Layers size={16} /> Layer-Wise Diagnostics (Frontier View)
            </h3>
            <span className="panel-subtitle">
              Live Grad L2 Norm, Weight L2 Norm, and Update Ratio (||ΔW|| / ||W||) at step{' '}
              <code>{fmtInt(latestMetric?.step)}</code>
            </span>
          </div>
          <span className="panel-subtitle">Target update ratio: 1e-4 .. 1e-2</span>
        </div>

        {layerRows.length === 0 ? (
          <div className="chart-empty">No layer-wise diagnostics recorded yet.</div>
        ) : (
          <div className="table-scroll">
            <table className="weights-table layer-diag-table">
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Grad L2 Norm</th>
                  <th>Weight L2 Norm</th>
                  <th>Update Ratio (||ΔW|| / ||W||)</th>
                  <th>Health</th>
                </tr>
              </thead>
              <tbody>
                {layerRows.map((row) => (
                  <tr key={row.name}>
                    <td className="tensor-name">
                      <code>{row.name}</code>
                    </td>
                    <td>
                      <div className="diag-bar-cell">
                        <code>{fmtSci(row.gradNorm, 2)}</code>
                        <div className="diag-track">
                          <div
                            className="diag-fill grad"
                            style={{ width: `${Math.max(row.gradPct, 2)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td>
                      <div className="diag-bar-cell">
                        <code>{row.weightNorm !== undefined ? row.weightNorm.toFixed(3) : '—'}</code>
                        <div className="diag-track">
                          <div
                            className="diag-fill weight"
                            style={{ width: `${Math.max(row.weightPct, 2)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td>
                      <div className="diag-bar-cell">
                        <code>{fmtSci(row.updateRatio, 2)}</code>
                        <div className="diag-track">
                          <div
                            className={`diag-fill update ${row.health.cls}`}
                            style={{ width: `${Math.max(row.updatePct, 2)}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td>
                      <span className={`health-pill ${row.health.cls}`}>{row.health.label}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Bottom 2-col: Live Sample Evolution + Run Hyperparameters & Dataset Mix */}
      <div className="lab-bottom-grid">
        {/* Live Sample Evolution Feed */}
        <section className="panel-card mc-section">
          <div className="panel-header wrap">
            <div>
              <h3 className="panel-title">
                <MessageSquareQuote size={16} /> Live Sample Evolution ({samples.length} checkpoints)
              </h3>
              <span className="panel-subtitle">
                Watch general English &amp; Lecter persona coherence evolve across steps
              </span>
            </div>
            <button
              type="button"
              className="btn-ghost-sm"
              onClick={() => setNewestSamplesFirst((v) => !v)}
            >
              <Clock size={12} /> {newestSamplesFirst ? 'Newest First' : 'Oldest First'}
            </button>
          </div>

          {orderedSamples.length === 0 ? (
            <div className="chart-empty">
              No evaluation sample probes recorded yet. Samples appear at each eval interval.
            </div>
          ) : (
            <div className="sample-feed">
              {orderedSamples.map((entry, idx) => (
                <div key={`${entry.stage}-${entry.step}-${idx}`} className="sample-step-card">
                  <div className="sample-step-header">
                    <span className="sample-step-badge">
                      <Sparkles size={12} /> Step {entry.step.toLocaleString()}
                    </span>
                    {entry.stage && <span className="sample-stage-tag">{entry.stage}</span>}
                    {entry.timestamp && (
                      <span className="sample-ts">
                        {new Date(entry.timestamp).toLocaleTimeString()}
                      </span>
                    )}
                  </div>
                  <div className="sample-probes-list">
                    {entry.probes.map((probe, pIdx) => {
                      const pMeta = PERSONA_MAP[probe.persona_id as PersonaId];
                      return (
                        <div key={pIdx} className="sample-probe">
                          <div className="sample-probe-meta">
                            <span className="probe-persona">
                              {pMeta?.name ?? probe.persona_id}
                            </span>
                            {probe.scene && <span className="probe-ctx">{probe.scene}</span>}
                            {probe.mood && <span className="probe-ctx">{probe.mood}</span>}
                          </div>
                          <div className="probe-prompt">
                            <strong>Prompt:</strong> {probe.prompt}
                          </div>
                          <div className="probe-response">
                            <strong>Lecter:</strong> {probe.response}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Run Hyperparameters & Dataset Mix */}
        <section className="panel-card mc-section">
          <div className="panel-header">
            <h3 className="panel-title">
              <SlidersHorizontal size={16} /> Run Config &amp; Dataset Mix
            </h3>
            <Activity size={15} className="muted-icon" />
          </div>

          <div className="config-blocks">
            {runStatus.dataset_mix && Object.keys(runStatus.dataset_mix).length > 0 && (
              <div className="config-block">
                <h4 className="sub-heading">Dataset Mix</h4>
                <div className="kv-grid">
                  {Object.entries(runStatus.dataset_mix).map(([k, v]) => (
                    <div key={k} className="kv-item">
                      <span>{k}</span>
                      <code>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</code>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {runStatus.model_config && Object.keys(runStatus.model_config).length > 0 && (
              <div className="config-block">
                <h4 className="sub-heading">Model Config</h4>
                <div className="kv-grid">
                  {Object.entries(runStatus.model_config).map(([k, v]) => (
                    <div key={k} className="kv-item">
                      <span>{k}</span>
                      <code>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</code>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {runStatus.train_config && Object.keys(runStatus.train_config).length > 0 && (
              <div className="config-block">
                <h4 className="sub-heading">Training Hyperparameters</h4>
                <div className="kv-grid">
                  {Object.entries(runStatus.train_config).map(([k, v]) => (
                    <div key={k} className="kv-item">
                      <span>{k}</span>
                      <code>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</code>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {!runStatus.model_config && !runStatus.train_config && !runStatus.dataset_mix && (
              <div className="chart-empty">
                Hyperparameters &amp; dataset mix will appear once a training run initializes.
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
};
