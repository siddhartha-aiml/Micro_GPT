import {
  GenerationStats,
  HealthInfo,
  ModelCardResponse,
  MoodId,
  PersonaId,
  SamplingParams,
  SessionState,
  SessionSummary,
  TrainingMetricPoint,
  TrainingRunStatus,
  TrainingSampleEntry,
} from './types';

export const API_BASE = '/api';
export const TRAINING_STREAM_URL = `${API_BASE}/training/stream`;

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // ignore non-json error body
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthInfo> {
  return requestJson<HealthInfo>('/health');
}

export async function fetchModelCard(): Promise<ModelCardResponse> {
  return requestJson<ModelCardResponse>('/model-card');
}

export async function fetchTrainingStatus(): Promise<TrainingRunStatus> {
  return requestJson<TrainingRunStatus>('/training/status');
}

export async function fetchTrainingMetrics(
  sinceStep = 0,
  limit = 5000,
): Promise<{ metrics: TrainingMetricPoint[]; count: number }> {
  return requestJson<{ metrics: TrainingMetricPoint[]; count: number }>(
    `/training/metrics?since_step=${sinceStep}&limit=${limit}`,
  );
}

export async function fetchTrainingSamples(): Promise<{ samples: TrainingSampleEntry[] }> {
  return requestJson<{ samples: TrainingSampleEntry[] }>('/training/samples');
}

export async function listSessions(limit = 50): Promise<SessionSummary[]> {
  const data = await requestJson<{ sessions: SessionSummary[] }>(`/sessions?limit=${limit}`);
  return data.sessions ?? [];
}

export async function createSession(params: {
  persona_id: PersonaId;
  scene?: string;
  mood?: MoodId;
  sampling?: Partial<SamplingParams>;
}): Promise<SessionState> {
  return requestJson<SessionState>('/sessions', {
    method: 'POST',
    body: JSON.stringify(params),
  });
}

export async function getSession(sessionId: string): Promise<SessionState> {
  return requestJson<SessionState>(`/sessions/${encodeURIComponent(sessionId)}`);
}

export async function updateSession(
  sessionId: string,
  params: {
    persona_id?: PersonaId;
    scene?: string;
    mood?: MoodId;
    sampling?: Partial<SamplingParams>;
  },
): Promise<SessionState> {
  return requestJson<SessionState>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'PATCH',
    body: JSON.stringify(params),
  });
}

export async function deleteSession(sessionId: string): Promise<void> {
  await requestJson<{ deleted: boolean }>(`/sessions/${encodeURIComponent(sessionId)}`, {
    method: 'DELETE',
  });
}

export async function undoSession(sessionId: string): Promise<{
  session_id: string;
  removed_turns: number;
  remaining_turns: number;
  session: SessionState;
}> {
  return requestJson(`/sessions/${encodeURIComponent(sessionId)}/undo`, {
    method: 'POST',
  });
}

export interface StreamCallbacks {
  onToken: (delta: string) => void;
  onDone: (payload: { session_id: string; text: string; stats: GenerationStats | null }) => void;
  onError: (err: Error) => void;
}

export async function streamChat(
  sessionId: string,
  message: string,
  sampling: Partial<SamplingParams>,
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/sessions/${encodeURIComponent(sessionId)}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({
      message,
      stream: true,
      sampling,
    }),
    signal,
  });

  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const errBody = await res.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error('Streaming response body unavailable');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';
  let currentEvent = 'message';
  let dataLines: string[] = [];
  let doneReceived = false;

  const dispatchEvent = () => {
    if (dataLines.length === 0) return;
    const rawData = dataLines.join('\n');
    dataLines = [];
    const ev = currentEvent;
    currentEvent = 'message';

    try {
      const parsed = JSON.parse(rawData);
      if (ev === 'token') {
        if (typeof parsed.delta === 'string') {
          callbacks.onToken(parsed.delta);
        }
      } else if (ev === 'done') {
        doneReceived = true;
        callbacks.onDone({
          session_id: parsed.session_id ?? sessionId,
          text: parsed.text ?? '',
          stats: parsed.stats ?? null,
        });
      }
    } catch {
      // ignore malformed chunk
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        if (line === '') {
          dispatchEvent();
        } else if (line.startsWith('event:')) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }
    // flush any trailing event
    if (buffer.trim().length > 0) {
      if (buffer.startsWith('data:')) {
        dataLines.push(buffer.slice(5).trimStart());
      }
    }
    dispatchEvent();
    if (!doneReceived) {
      callbacks.onDone({ session_id: sessionId, text: '', stats: null });
    }
  } catch (err) {
    if ((err as Error).name === 'AbortError') {
      return;
    }
    callbacks.onError(err instanceof Error ? err : new Error(String(err)));
  } finally {
    reader.releaseLock();
  }
}
