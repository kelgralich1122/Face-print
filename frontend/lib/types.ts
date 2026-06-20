// FacePrint — TypeScript Types

export interface BoundingBox {
  x1: number; y1: number; x2: number; y2: number;
  confidence: number;
}

export interface FaceDetection {
  detected: boolean;
  bounding_box?: BoundingBox;
  quality_score: number;
  age_estimate?: number;
  gender_estimate?: string;
}

export interface BodyDetection {
  detected: boolean;
  bounding_box?: BoundingBox;
  pose_confidence: number;
  body_type?: string;
  height_estimate_cm?: number;
}

export interface BodyMeasurements {
  shoulder_width_ratio?: number;
  waist_hip_ratio?: number;
  leg_torso_ratio?: number;
  posture?: string;
}

export interface FeatureVectors {
  face_embedding_dim: number;
  body_embedding_dim: number;
  clip_embedding_dim: number;
  face_quality: number;
  body_detected: boolean;
}

export interface PipelineTiming {
  person_detection_ms: number;
  face_detection_ms: number;
  face_embedding_ms: number;
  body_landmark_ms: number;
  clip_embedding_ms: number;
  feature_assembly_ms: number;
  vector_search_ms: number;
  scoring_ms: number;
  total_ms: number;
}

export interface CelebrityMatch {
  rank: number;
  celeb_id: string;
  name: string;
  category: string;
  nationality: string;
  known_for: string;
  image_url?: string;
  thumbnail_url?: string;
  similarity_score: number;
  face_score: number;
  body_score: number;
  appearance_score: number;
  hair_score: number;
  style_score: number;
  face_features: Record<string, number>;
  body_features: Record<string, number>;
  reasons: string[];
}

export interface AnalysisResponse {
  request_id: string;
  analysis_time_ms: number;
  vectors_searched: number;
  face: FaceDetection;
  body: BodyDetection;
  body_measurements?: BodyMeasurements;
  features: FeatureVectors;
  timing: PipelineTiming;
  matches: CelebrityMatch[];
  total_matches_found: number;
  filters_applied: Record<string, string>;
}

export interface FilterState {
  gender: string;
  category: string;
  region: string;
  top_k: number;
  min_similarity: number;
}
