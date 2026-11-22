/** 与后端 api/schemas.py、service/catalog.py 对齐的类型定义（契约唯一真源在 Python 侧）。 */

export interface ImageInputSpec {
  name: string;
  required: boolean;
  description: string;
}

/** 与后端 api/schemas.py ImageRef 对齐：b64 / path / url 三选一。 */
export interface ImageRef {
  b64?: string;
  path?: string;
  url?: string;
}

export interface SolverInfo {
  id: string;
  type: string;
  key: string;
  variant: string;
  label: string;
  description: string;
  requires: string[];
  trainable: boolean;
  prior: number;
  output: string;
  available: boolean;
  reason: string;
  model: ModelMeta;
}

export interface ModelMeta {
  variant?: string;
  metrics?: {
    string_accuracy?: number | null;
    char_accuracy?: number | null;
    eval_samples?: number;
    skipped_alignment?: number;
    prototypes?: number;
  };
  trained_at?: string;
  dataset?: string;
  [key: string]: unknown;
}

export interface CaptchaType {
  id: string;
  name: string;
  description: string;
  how: string;
  output: string;
  inputs: ImageInputSpec[];
  solvers: SolverInfo[];
}

export interface Catalog {
  ok: boolean;
  types: CaptchaType[];
  models: Array<{ type: string; solver: string; variant: string; version: string; meta: ModelMeta }>;
  sources: string[];
}

export interface SolveMethod {
  payload: Record<string, unknown>;
  score: number;
  solver: string;
  variant: string;
  prior: number;
  elapsed_ms: number;
  detail: Record<string, unknown>;
}

export interface SolveResult {
  payload: Record<string, unknown>;
  score: number;
  votes: number;
  methods: SolveMethod[];
}

export interface SolveDiagnostics {
  elapsed_ms: number;
  solvers_total: number;
  solvers_ran: number;
  candidates: number;
  skipped: Array<{ solver: string; reason: string }>;
  failed: Array<{ solver: string; error: string }>;
  images: Record<string, [number, number]>;
  hints: Record<string, unknown>;
}

export interface SolveResponse {
  ok: boolean;
  type: string;
  type_name: string;
  results: SolveResult[];
  diagnostics: SolveDiagnostics;
}

export interface TaskRecord {
  id: string;
  kind: string;
  status: "queued" | "running" | "succeeded" | "failed";
  progress: number;
  message: string;
  result: Record<string, unknown> | null;
  error: string | null;
  elapsed_ms: number | null;
}

export interface DatasetInfo {
  name: string;
  count: number;
  types: Record<string, number>;
  updated_at: string;
}
