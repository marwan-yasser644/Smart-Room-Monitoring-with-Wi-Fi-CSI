// Types mirroring the JSON returned by csi_pipeline/api.py.

export type Label = "empty_room" | "person_still" | "person_moving";
export type State = Label | "uncertain" | "unknown";
export type Probabilities = Record<Label, number>;

export interface DecisionRecord {
  t: number;
  raw_label: Label;
  raw_confidence: number;
  probabilities: Probabilities;
  smoothed_probabilities: Probabilities;
  state: State;
  state_confidence: number;
  status: "warming_up" | "stable" | "pending_change" | "uncertain" | "no_data";
  occupancy: "occupied" | "unoccupied" | "uncertain" | "unknown";
  occupancy_probability: number;
  message: string;
  reasons: string[];
  candidate: string;
  state_since: number | null;
}

export interface Alert {
  level: "info" | "notice" | "warning";
  code: string;
  title: string;
  message: string;
  timestamp: number;
}

export interface StatusSnapshot {
  server_time: number;
  source: {
    mode: "idle" | "replay" | "serial";
    running: boolean;
    error: string | null;
    file?: string;
    speed?: number;
    loop?: boolean;
    model?: string;
    total_packets?: number;
    position?: number;
    port?: string;
    baud?: number;
    lines_read?: number;
  };
  packets: { valid: number; malformed: number; rate_hz: number; buffered: number; window_size: number };
  latest: DecisionRecord | null;
  n_decisions: number;
  dss_config: Record<string, number>;
}

export interface RecordingInfo {
  file: string;
  label: Label | null;
  size_bytes: number;
  used_in_training: boolean;
  heldout_model_available: boolean;
}

export interface WindowResult {
  label: Label;
  confidence: number;
  probabilities: Probabilities;
  t_start_s: number;
  t_end_s: number;
  dss: { state: State; status: string; occupancy: string; occupancy_probability: number;
         smoothed_probabilities: Probabilities };
}

export interface AnalysisResult {
  file: string;
  packets: { lines: number; valid: number; malformed: number };
  n_windows: number;
  window_label_counts: Record<Label, number>;
  mean_probabilities: Probabilities;
  overall_label: Label | null;
  final_decision: DecisionRecord | null;
  alerts: Alert[];
  windows: WindowResult[];
  warning: string | null;
  note: string;
}

export interface ClassMetrics { precision: number; recall: number; f1: number; support: number }

export interface ModelInfo {
  config: {
    model_name: string; feature_set: string; feature_names: string[]; labels: Label[];
    window_size_packets: number; window_step_packets: number; n_training_windows: number;
    trained_on_recordings: string[]; created_at: string;
    cv_summary: {
      window_accuracy_mean: number; window_accuracy_std: number; window_macro_f1_mean: number;
      window_macro_f1_std: number; recording_accuracy: number; occupancy_window_accuracy: number;
      occupancy_recording_accuracy: number; per_class_window: Record<Label, ClassMetrics>;
      confusion_matrix_window: number[][]; confusion_matrix_recording: number[][];
    };
  };
  comparison: { model: string; feature_set: string; accuracy_mean: number; accuracy_std: number;
                macro_f1_mean: number; macro_f1_std: number; recording_accuracy: number;
                occupancy_accuracy: number }[];
  folds: string[][];
  selected: { model: string; feature_set: string;
              per_fold: { test_recordings: string[]; accuracy: number; macro_f1: number }[];
              recordings: { recording_id: string; true: Label; predicted: Label; window_accuracy: number;
                            mean_proba: Probabilities }[] };
  confidence_vs_accuracy: { threshold: number; class_coverage: number; class_accuracy: number | null;
                            occupancy_coverage: number; occupancy_accuracy: number | null }[];
  window_size_sensitivity: { window_size_packets: number; n_windows: number; fold_macro_f1_mean: number;
                             fold_macro_f1_std: number; recording_accuracy: number }[];
  dss_evaluation: { confidence_threshold: number; smoothing_windows: number; min_consecutive: number;
                    coverage: number; decided_accuracy: number | null; wrong_rate: number;
                    state_changes_per_min: number; occupancy_coverage: number;
                    occupancy_decided_accuracy: number | null }[];
}

export interface DatasetInfo {
  preprocessing: {
    generated_at: string;
    totals: Record<string, number>;
    class_distribution: Record<Label, { recordings: number; valid_packets: number }>;
    excluded_files: { file: string; reasons: string[] }[];
    warnings: string[];
    errors: string[];
  };
  subcarrier_layout_check: Record<string, unknown>;
  files: { file: string; status: string; label: Label | null; rows_read: number; valid_packets: number;
           excluded_packets: number; seq_gaps: number; duration_s: number | null;
           packet_rate_hz: number | null }[];
  eda: { figures: string[]; per_recording: { recording_id: string; label: Label; start: string; packets: number;
         mean_amplitude: number; window_temporal_std_median: number; rssi_mean: number }[] } | null;
}
