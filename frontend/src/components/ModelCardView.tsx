import React, { useEffect, useMemo, useState } from 'react';
import {
  ArrowUpDown,
  BarChart3,
  Check,
  Copy,
  Cpu,
  Database,
  FileCode2,
  HardDrive,
  Layers,
  RefreshCw,
  Search,
  Sparkles,
} from 'lucide-react';
import { fetchModelCard } from '../api';
import { PERSONA_MAP } from '../constants';
import { ModelCardResponse, PersonaId, TensorInfo } from '../types';

type SortField = 'name' | 'num_params' | 'pct_total' | 'size_kb' | 'mean' | 'std' | 'l2_norm';

const COMPONENT_COLORS: Record<string, string> = {
  Embeddings: '#d4a853',
  Attention: '#c94a4a',
  'SwiGLU FFN': '#7a9ec2',
  RMSNorm: '#7ea882',
};

function fmtInt(n?: number | null): string {
  if (n === null || n === undefined) return '—';
  return n.toLocaleString('en-US');
}

function fmtNum(n?: number | null, digits = 4): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  return n.toFixed(digits);
}

export const ModelCardView: React.FC = () => {
  const [data, setData] = useState<ModelCardResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedSha, setCopiedSha] = useState<boolean>(false);

  const [searchQuery, setSearchQuery] = useState<string>('');
  const [selectedGroup, setSelectedGroup] = useState<string>('All');
  const [sortField, setSortField] = useState<SortField>('num_params');
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const card = await fetchModelCard();
      setData(card);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load model card');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, []);

  const tensorGroups = useMemo(() => {
    if (!data?.tensors) return ['All'];
    const set = new Set<string>();
    data.tensors.forEach((t) => set.add(t.group));
    return ['All', ...Array.from(set)];
  }, [data]);

  const filteredTensors = useMemo(() => {
    if (!data?.tensors) return [];
    const q = searchQuery.trim().toLowerCase();
    const list = data.tensors.filter((t) => {
      const groupOk = selectedGroup === 'All' || t.group === selectedGroup;
      const queryOk =
        !q ||
        t.name.toLowerCase().includes(q) ||
        t.group.toLowerCase().includes(q) ||
        t.dtype.toLowerCase().includes(q);
      return groupOk && queryOk;
    });

    const sorted = [...list].sort((a: TensorInfo, b: TensorInfo) => {
      let cmp = 0;
      if (sortField === 'name') {
        cmp = a.name.localeCompare(b.name);
      } else {
        cmp = (a[sortField] ?? 0) - (b[sortField] ?? 0);
      }
      return sortAsc ? cmp : -cmp;
    });
    return sorted;
  }, [data, searchQuery, selectedGroup, sortField, sortAsc]);

  const handleSort = (field: SortField) => {
    if (sortField === field) {
      setSortAsc((v) => !v);
    } else {
      setSortField(field);
      setSortAsc(field === 'name');
    }
  };

  const handleCopySha = async (sha: string) => {
    try {
      await navigator.clipboard.writeText(sha);
      setCopiedSha(true);
      setTimeout(() => setCopiedSha(false), 1800);
    } catch {
      // ignore clipboard failure
    }
  };

  if (loading) {
    return (
      <div className="mc-loading panel-card">
        <div className="spinner" />
        <p>Inspecting live checkpoint weights &amp; tensors…</p>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="mc-loading panel-card">
        <p className="mc-error">{error ?? 'Model card unavailable'}</p>
        <button type="button" className="btn-secondary" onClick={load}>
          <RefreshCw size={14} /> Retry
        </button>
      </div>
    );
  }

  const { architecture: arch, checkpoint: ckpt, parameter_summary: params, evaluation, dataset } =
    data;

  const evalMetrics = evaluation?.metrics ?? evaluation;
  const perPersonaPpl = evalMetrics?.per_persona_ppl ?? null;
  const maxPersonaPpl = perPersonaPpl
    ? Math.max(...Object.values(perPersonaPpl), 1)
    : 1;

  return (
    <div className="mc-container">
      {/* Header strip */}
      <div className="mc-top-bar">
        <div>
          <h2 className="mc-title">{data.model_name}</h2>
          <p className="mc-subtitle">
            Live parameter introspection directly from loaded PyTorch state dict (
            <code>{ckpt.path ?? 'checkpoint'}</code>)
          </p>
        </div>
        <button type="button" className="btn-secondary" onClick={load}>
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      {/* KPI Overview Cards */}
      <section className="kpi-grid">
        <div className="kpi-card gold">
          <div className="kpi-label">
            <Layers size={14} /> Total Parameters
          </div>
          <div className="kpi-value">{fmtInt(params.total_params)}</div>
          <div className="kpi-sub">
            Unique: {fmtInt(params.unique_params)} · Tied: {fmtInt(params.tied_params)}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Cpu size={14} /> Architecture
          </div>
          <div className="kpi-value">
            {arch.n_layers}L · {arch.n_heads}H · d={arch.d_model}
          </div>
          <div className="kpi-sub">
            FFN {arch.d_ff} · Vocab {fmtInt(arch.vocab_size)} · Seq {arch.max_seq_len}
          </div>
        </div>

        <div className="kpi-card">
          <div className="kpi-label">
            <Sparkles size={14} /> Primitives
          </div>
          <div className="kpi-value">
            {arch.pos_encoding ?? 'RoPE'} · {arch.ffn_type ?? 'SwiGLU'}
          </div>
          <div className="kpi-sub">
            {arch.norm_type ?? 'RMSNorm'} ·{' '}
            {arch.weight_tying ? 'Weight Tying ON' : 'Untied Head'}
          </div>
        </div>

        <div className="kpi-card crimson">
          <div className="kpi-label">
            <HardDrive size={14} /> Checkpoint &amp; Training
          </div>
          <div className="kpi-value">
            {(ckpt.stage ?? 'SFT').toUpperCase()} · Step {fmtInt(ckpt.step)}
          </div>
          <div className="kpi-sub">
            Val Loss {fmtNum(ckpt.best_val_loss, 4)} ·{' '}
            {ckpt.file_size_mb ? `${ckpt.file_size_mb.toFixed(2)} MB` : `${params.total_memory_mb.toFixed(2)} MB`} ·{' '}
            {(ckpt.device ?? 'cpu').toUpperCase()}
          </div>
        </div>
      </section>

      {/* Tokenizer SHA-256 & Architecture Details */}
      <section className="panel-card sha-bar">
        <div className="sha-left">
          <FileCode2 size={15} />
          <span className="sha-label">Tokenizer SHA-256</span>
          <code className="sha-value">{ckpt.tokenizer_sha256 ?? 'unavailable'}</code>
        </div>
        {ckpt.tokenizer_sha256 && (
          <button
            type="button"
            className="btn-ghost-sm"
            onClick={() => handleCopySha(ckpt.tokenizer_sha256!)}
          >
            {copiedSha ? <Check size={13} /> : <Copy size={13} />}
            <span>{copiedSha ? 'Copied' : 'Copy SHA'}</span>
          </button>
        )}
      </section>

      {/* Component Parameter Breakdown */}
      <section className="panel-card mc-section">
        <div className="panel-header">
          <h3 className="panel-title">
            <BarChart3 size={16} /> Component Parameter Breakdown
          </h3>
          <span className="panel-subtitle">
            {params.total_memory_mb.toFixed(2)} MB total weight memory
          </span>
        </div>

        {/* Stacked Bar */}
        <div className="stacked-bar" aria-label="Parameter distribution by component">
          {params.by_component.map((comp) => (
            <div
              key={comp.component}
              className="stacked-segment"
              style={{
                width: `${Math.max(comp.pct_total, 1.5)}%`,
                backgroundColor: COMPONENT_COLORS[comp.component] ?? '#a6894b',
              }}
              title={`${comp.component}: ${fmtInt(comp.params)} (${comp.pct_total.toFixed(2)}%)`}
            />
          ))}
        </div>

        {/* Component Rows */}
        <div className="component-bars">
          {params.by_component.map((comp) => {
            const color = COMPONENT_COLORS[comp.component] ?? '#a6894b';
            return (
              <div key={comp.component} className="comp-row">
                <div className="comp-label">
                  <span className="comp-swatch" style={{ backgroundColor: color }} />
                  <span className="comp-name">{comp.component}</span>
                </div>
                <div className="comp-track">
                  <div
                    className="comp-fill"
                    style={{
                      width: `${Math.min(comp.pct_total, 100)}%`,
                      backgroundColor: color,
                    }}
                  />
                </div>
                <div className="comp-stats">
                  <code>{fmtInt(comp.params)}</code>
                  <span className="comp-pct">{comp.pct_total.toFixed(2)}%</span>
                  <span className="comp-mem">{comp.memory_mb.toFixed(2)} MB</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Evaluation Metrics & Dataset Summary */}
      {(evalMetrics || dataset) && (
        <div className="mc-two-col">
          {evalMetrics && (
            <section className="panel-card mc-section">
              <div className="panel-header">
                <h3 className="panel-title">
                  <Sparkles size={16} /> Evaluation Metrics
                </h3>
                {evaluation?.run_id && (
                  <span className="panel-subtitle">{evaluation.run_id}</span>
                )}
              </div>

              <div className="mini-metrics-grid">
                <div className="mini-metric">
                  <span>Test PPL</span>
                  <strong>{fmtNum(evalMetrics.test_ppl, 3)}</strong>
                </div>
                <div className="mini-metric">
                  <span>Test Loss</span>
                  <strong>{fmtNum(evalMetrics.test_loss, 4)}</strong>
                </div>
                <div className="mini-metric">
                  <span>Format Adherence</span>
                  <strong>
                    {evalMetrics.format_adherence_rate !== undefined
                      ? `${(evalMetrics.format_adherence_rate * 100).toFixed(1)}%`
                      : '—'}
                  </strong>
                </div>
                <div className="mini-metric">
                  <span>Distinct-2 / 3</span>
                  <strong>
                    {fmtNum(evalMetrics.distinct_2, 3)} / {fmtNum(evalMetrics.distinct_3, 3)}
                  </strong>
                </div>
                <div className="mini-metric">
                  <span>4-gram Rep</span>
                  <strong>
                    {evalMetrics.self_repetition_4gram !== undefined
                      ? `${(evalMetrics.self_repetition_4gram * 100).toFixed(2)}%`
                      : '—'}
                  </strong>
                </div>
                <div className="mini-metric">
                  <span>Eval Tokens</span>
                  <strong>{fmtInt(evalMetrics.test_lecter_tokens)}</strong>
                </div>
              </div>

              {perPersonaPpl && (
                <div className="persona-ppl-block">
                  <h4 className="sub-heading">Per-Persona Perplexity (Lower is Better)</h4>
                  <div className="ppl-bars">
                    {Object.entries(perPersonaPpl).map(([pid, ppl]) => {
                      const pMeta = PERSONA_MAP[pid as PersonaId];
                      const pct = Math.min((ppl / maxPersonaPpl) * 100, 100);
                      return (
                        <div key={pid} className="ppl-row">
                          <span className="ppl-name">{pMeta?.name ?? pid}</span>
                          <div className="ppl-track">
                            <div
                              className="ppl-fill"
                              style={{
                                width: `${pct}%`,
                                backgroundColor: pMeta?.accent ?? '#d4a853',
                              }}
                            />
                          </div>
                          <code className="ppl-val">{ppl.toFixed(3)}</code>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </section>
          )}

          {dataset && (
            <section className="panel-card mc-section">
              <div className="panel-header">
                <h3 className="panel-title">
                  <Database size={16} /> Training Dataset Summary
                </h3>
                <span className="panel-subtitle">
                  Vocab {fmtInt(dataset.tokenizer_vocab_size)}
                </span>
              </div>

              <div className="dataset-cards">
                {dataset.pretrain_train && (
                  <div className="ds-row">
                    <div>
                      <strong>Pretrain (Train)</strong>
                      <span className="ds-sub">
                        {fmtInt(dataset.pretrain_train.num_sequences)} sequences
                      </span>
                    </div>
                    <code>{fmtInt(dataset.pretrain_train.total_tokens)} tokens</code>
                  </div>
                )}
                {dataset.pretrain_val && (
                  <div className="ds-row">
                    <div>
                      <strong>Pretrain (Val)</strong>
                      <span className="ds-sub">
                        {fmtInt(dataset.pretrain_val.num_sequences)} sequences
                      </span>
                    </div>
                    <code>{fmtInt(dataset.pretrain_val.total_tokens)} tokens</code>
                  </div>
                )}
                {dataset.sft_train && (
                  <div className="ds-row">
                    <div>
                      <strong>SFT Dialogues (Train)</strong>
                      <span className="ds-sub">
                        {fmtInt(dataset.sft_train.num_conversations)} convs ·{' '}
                        {fmtInt(dataset.sft_train.supervised_tokens)} supervised tok
                      </span>
                    </div>
                    <code>{fmtInt(dataset.sft_train.total_tokens)} tokens</code>
                  </div>
                )}
                {dataset.sft_val && (
                  <div className="ds-row">
                    <div>
                      <strong>SFT Dialogues (Val)</strong>
                      <span className="ds-sub">
                        {fmtInt(dataset.sft_val.num_conversations)} convs ·{' '}
                        {fmtInt(dataset.sft_val.supervised_tokens)} supervised tok
                      </span>
                    </div>
                    <code>{fmtInt(dataset.sft_val.total_tokens)} tokens</code>
                  </div>
                )}
                {dataset.sft_test && (
                  <div className="ds-row">
                    <div>
                      <strong>SFT Dialogues (Test)</strong>
                      <span className="ds-sub">
                        {fmtInt(dataset.sft_test.num_conversations)} convs ·{' '}
                        {fmtInt(dataset.sft_test.supervised_tokens)} supervised tok
                      </span>
                    </div>
                    <code>{fmtInt(dataset.sft_test.total_tokens)} tokens</code>
                  </div>
                )}
              </div>

              {dataset.sft_train?.persona_counts && (
                <div className="persona-counts-wrap">
                  <h4 className="sub-heading">SFT Train Conversations by Persona</h4>
                  <div className="persona-count-chips">
                    {Object.entries(dataset.sft_train.persona_counts).map(([pid, cnt]) => (
                      <span key={pid} className="count-chip">
                        <span>{PERSONA_MAP[pid as PersonaId]?.name ?? pid}</span>
                        <code>{fmtInt(cnt)}</code>
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>
          )}
        </div>
      )}

      {/* Interactive Weights & Parameters Table */}
      <section className="panel-card mc-section">
        <div className="panel-header wrap">
          <div>
            <h3 className="panel-title">
              <Layers size={16} /> Trained Weight Tensors ({filteredTensors.length} /{' '}
              {data.tensors.length})
            </h3>
            <span className="panel-subtitle">
              Full state-dict tensor statistics (mean, std, min, max, L2 norm)
            </span>
          </div>

          <div className="table-controls">
            <div className="search-box">
              <Search size={14} />
              <input
                type="text"
                placeholder="Search tensor name or dtype…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>

            <div className="group-pills">
              {tensorGroups.map((g) => (
                <button
                  key={g}
                  type="button"
                  className={`group-pill ${selectedGroup === g ? 'active' : ''}`}
                  onClick={() => setSelectedGroup(g)}
                >
                  {g}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="table-scroll">
          <table className="weights-table">
            <thead>
              <tr>
                <th>
                  <button type="button" onClick={() => handleSort('name')}>
                    Tensor Name <ArrowUpDown size={12} />
                  </button>
                </th>
                <th>Group</th>
                <th>Shape</th>
                <th>Dtype</th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('num_params')}>
                    Params <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('pct_total')}>
                    % Total <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('size_kb')}>
                    Size (KB) <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('mean')}>
                    Mean <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('std')}>
                    Std <ArrowUpDown size={12} />
                  </button>
                </th>
                <th className="num">Min</th>
                <th className="num">Max</th>
                <th className="num">
                  <button type="button" onClick={() => handleSort('l2_norm')}>
                    L2 Norm <ArrowUpDown size={12} />
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {filteredTensors.map((t) => (
                <tr key={t.name}>
                  <td className="tensor-name">
                    <code>{t.name}</code>
                  </td>
                  <td>
                    <span
                      className="group-tag"
                      style={{
                        '--tag-color': COMPONENT_COLORS[t.group] ?? '#a6894b',
                      } as React.CSSProperties}
                    >
                      {t.group}
                    </span>
                  </td>
                  <td>
                    <code>[{t.shape.join(' × ')}]</code>
                  </td>
                  <td>
                    <code className="dtype-code">{t.dtype}</code>
                  </td>
                  <td className="num">
                    <code>{fmtInt(t.num_params)}</code>
                  </td>
                  <td className="num">
                    <code>{t.pct_total.toFixed(2)}%</code>
                  </td>
                  <td className="num">
                    <code>{t.size_kb.toFixed(1)}</code>
                  </td>
                  <td className="num">
                    <code>{t.mean.toFixed(5)}</code>
                  </td>
                  <td className="num">
                    <code>{t.std.toFixed(5)}</code>
                  </td>
                  <td className="num">
                    <code>{t.min.toFixed(4)}</code>
                  </td>
                  <td className="num">
                    <code>{t.max.toFixed(4)}</code>
                  </td>
                  <td className="num">
                    <code>{t.l2_norm.toFixed(3)}</code>
                  </td>
                </tr>
              ))}
              {filteredTensors.length === 0 && (
                <tr>
                  <td colSpan={12} className="empty-table-cell">
                    No weight tensors match your filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
