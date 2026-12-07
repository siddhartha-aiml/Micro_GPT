export type PersonaId =
  | 'wife'
  | 'mistress'
  | 'courtesan'
  | 'army_chief'
  | 'advisor'
  | 'citizen';

export type MoodId =
  | 'warm'
  | 'playful'
  | 'tense'
  | 'somber'
  | 'strategic'
  | 'guarded'
  | 'celebratory'
  | 'weary';

export interface SamplingParams {
  temperature: number;
  top_k: number;
  min_p: number;
  top_p: number;
  repetition_penalty: number;
  max_new_tokens: number;
  frequency_penalty?: number;
  presence_penalty?: number;
  seed?: number | null;
}

export interface GenerationStats {
  prompt_tokens: number;
  prefill_tokens: number;
  generated_tokens: number;
  ttft_ms: number;
  total_ms: number;
  tokens_per_sec: number;
  stop_reason: string;
  kv_cache_reused: boolean;
  evicted_turns: number;
}

export interface Turn {
  speaker: 'user' | 'lecter';
  text: string;
  ts: string;
  stats?: GenerationStats | null;
}

export interface SessionState {
  session_id: string;
  persona_id: PersonaId;
  scene: string;
  mood: MoodId;
  turns: Turn[];
  sampling: SamplingParams;
  created_at: string;
  updated_at: string;
}

export interface SessionSummary {
  session_id: string;
  persona_id: PersonaId;
  scene: string;
  mood: MoodId;
  created_at: string;
  updated_at: string;
  turn_count: number;
}

export interface HealthInfo {
  status?: string;
  device?: string;
  checkpoint_path?: string;
  stage?: string;
  step?: number;
  vocab_size?: number;
  total_params?: number;
  max_seq_len?: number;
  [key: string]: unknown;
}

export interface ModelArchitecture {
  n_layers: number;
  n_heads: number;
  n_kv_heads?: number;
  d_model: number;
  d_ff: number;
  vocab_size: number;
  max_seq_len: number;
  norm_type?: string;
  pos_encoding?: string;
  ffn_type?: string;
  weight_tying?: boolean;
  rope_theta?: number;
  dropout?: number;
}

export interface CheckpointInfo {
  path: string | null;
  stage: string | null;
  step: number | null;
  tokens_seen: number | null;
  best_val_loss: number | null;
  tokenizer_sha256: string | null;
  file_size_mb: number | null;
  device: string | null;
}

export interface ComponentParamSummary {
  component: string;
  params: number;
  pct_total: number;
  memory_mb: number;
}

export interface ParameterSummary {
  total_params: number;
  unique_params: number;
  tied_params: number;
  total_memory_mb: number;
  by_component: ComponentParamSummary[];
}

export interface TensorInfo {
  name: string;
  group: string;
  shape: number[];
  dtype: string;
  num_params: number;
  pct_total: number;
  size_kb: number;
  mean: number;
  std: number;
  min: number;
  max: number;
  l2_norm: number;
}

export interface EvalMetricsBlock {
  test_loss?: number;
  test_ppl?: number;
  test_lecter_tokens?: number;
  per_persona_ppl?: Record<string, number>;
  persona_ppl_max_min_ratio?: number;
  format_adherence_rate?: number;
  distinct_2?: number;
  distinct_3?: number;
  self_repetition_4gram?: number;
  self_repetition_5gram?: number;
}

export interface EvaluationSummary {
  run_id?: string;
  checkpoint?: string;
  stage?: string;
  step?: number;
  metrics?: EvalMetricsBlock;
  // Also allow flat fields if backend flattens metrics
  test_loss?: number;
  test_ppl?: number;
  test_lecter_tokens?: number;
  per_persona_ppl?: Record<string, number>;
  format_adherence_rate?: number;
  distinct_2?: number;
  distinct_3?: number;
  self_repetition_4gram?: number;
  self_repetition_5gram?: number;
}

export interface DatasetSplitStats {
  total_tokens?: number;
  corpus_a_tokens?: number;
  corpus_b_tokens?: number;
  num_sequences?: number;
  num_conversations?: number;
  supervised_tokens?: number;
  persona_counts?: Record<string, number>;
}

export interface DatasetStats {
  tokenizer_path?: string;
  tokenizer_vocab_size?: number;
  tokenizer_sha256?: string;
  pretrain_train?: DatasetSplitStats;
  pretrain_val?: DatasetSplitStats;
  sft_train?: DatasetSplitStats;
  sft_val?: DatasetSplitStats;
  sft_test?: DatasetSplitStats;
}

export interface ModelCardResponse {
  model_name: string;
  architecture: ModelArchitecture;
  checkpoint: CheckpointInfo;
  parameter_summary: ParameterSummary;
  tensors: TensorInfo[];
  evaluation: EvaluationSummary | null;
  dataset: DatasetStats | null;
}

export type TrainingStatusType =
  | 'idle'
  | 'preparing'
  | 'pretrain'
  | 'sft'
  | 'evaluating'
  | 'completed'
  | 'failed';

export interface TrainingMetricPoint {
  step: number;
  max_steps?: number;
  stage?: string;
  timestamp?: string;
  elapsed_sec?: number;
  train_loss?: number | null;
  ema_loss?: number | null;
  val_loss?: number | null;
  train_ppl?: number | null;
  val_ppl?: number | null;
  lr?: number | null;
  weight_decay?: number | null;
  grad_norm_pre_clip?: number | null;
  grad_norm_post_clip?: number | null;
  clip_triggered?: boolean;
  clip_rate_pct?: number | null;
  tokens_seen?: number | null;
  tokens_per_sec?: number | null;
  step_time_ms?: number | null;
  fwd_bwd_time_ms?: number | null;
  est_flops_total?: number | null;
  est_tflops_per_sec?: number | null;
  mem_allocated_mb?: number | null;
  max_logit?: number | null;
  logit_std?: number | null;
  layer_grad_norms?: Record<string, number>;
  layer_weight_norms?: Record<string, number>;
  layer_update_ratios?: Record<string, number>;
}

export interface TrainingRunStatus {
  run_id?: string | null;
  status: TrainingStatusType;
  stage?: string | null;
  message?: string | null;
  started_at?: string | null;
  updated_at?: string | null;
  model_config?: Record<string, unknown> | null;
  train_config?: Record<string, unknown> | null;
  dataset_mix?: Record<string, unknown> | null;
  total_params?: number | null;
  device?: string | null;
  current_step?: number | null;
  max_steps?: number | null;
  progress_pct?: number | null;
  eta_seconds?: number | null;
  tokens_seen?: number | null;
  best_val_loss?: number | null;
  latest_metrics?: TrainingMetricPoint | null;
}

export interface TrainingSampleProbe {
  persona_id: string;
  scene?: string;
  mood?: string;
  prompt: string;
  response: string;
}

export interface TrainingSampleEntry {
  step: number;
  stage?: string;
  timestamp?: string;
  probes: TrainingSampleProbe[];
}

