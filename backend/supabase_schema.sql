-- Run this in your Supabase SQL Editor to create the document storage table for Swing OS:
CREATE TABLE IF NOT EXISTS public.swing_os_documents (
    collection TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    data JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (collection, doc_id)
);

CREATE INDEX IF NOT EXISTS idx_swing_os_documents_collection
    ON public.swing_os_documents (collection);
