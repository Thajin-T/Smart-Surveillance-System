-- Smart Surveillance System
-- PostgreSQL Database Schema

-- 1. Incidents Table
CREATE TABLE IF NOT EXISTS public.incidents (
    incident_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    camera_name VARCHAR(100) NOT NULL,
    event_type VARCHAR(100) NOT NULL,
    event_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    end_time TIMESTAMPTZ,
    status VARCHAR(30) NOT NULL DEFAULT 'pending',
    confidence REAL,
    clip_path TEXT,
    snapshot_path TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT incidents_check
        CHECK (end_time IS NULL OR end_time >= event_time),

    CONSTRAINT incidents_confidence_check
        CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),

    CONSTRAINT incidents_status_check
        CHECK (status IN ('pending', 'reviewed', 'dismissed'))
);

-- 2. Detections Table
CREATE TABLE IF NOT EXISTS public.detections (
    detection_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    incident_id BIGINT NOT NULL,
    frame_time TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    object_class VARCHAR(100) NOT NULL,
    track_id INTEGER,
    confidence REAL NOT NULL,
    x1 REAL,
    y1 REAL,
    x2 REAL,
    y2 REAL,

    CONSTRAINT detections_confidence_check
        CHECK (confidence >= 0 AND confidence <= 1),

    CONSTRAINT detections_incident_id_fkey
        FOREIGN KEY (incident_id)
        REFERENCES public.incidents(incident_id)
        ON DELETE CASCADE
);

-- 3. Incident Reports Table
CREATE TABLE IF NOT EXISTS public.incident_reports (
    report_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    incident_id BIGINT,
    report_text TEXT NOT NULL,
    predicted_category VARCHAR(100),
    text_confidence REAL,
    summary TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT incident_reports_incident_id_fkey
        FOREIGN KEY (incident_id)
        REFERENCES public.incidents(incident_id)
        ON DELETE SET NULL
);

-- 4. Model Predictions Table
CREATE TABLE IF NOT EXISTS public.model_predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    incident_id BIGINT NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    model_version VARCHAR(50),
    predicted_label VARCHAR(100) NOT NULL,
    confidence REAL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT model_predictions_confidence_check
        CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),

    CONSTRAINT model_predictions_incident_id_fkey
        FOREIGN KEY (incident_id)
        REFERENCES public.incidents(incident_id)
        ON DELETE CASCADE
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_incidents_status
    ON public.incidents(status);

CREATE INDEX IF NOT EXISTS idx_incidents_time
    ON public.incidents(event_time DESC);

CREATE INDEX IF NOT EXISTS idx_detections_incident
    ON public.detections(incident_id);

CREATE INDEX IF NOT EXISTS idx_reports_category
    ON public.incident_reports(predicted_category);
