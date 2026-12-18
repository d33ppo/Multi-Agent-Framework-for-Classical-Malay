-- Supabase database for the Classical Malay pipeline: 4 tables and 1 private Storage bucket.
-- Paste this whole file into Supabase > SQL Editor > New query, then click Run. Running it again is safe,
-- and it is how an existing project gets the columns and the bucket added on 18 Dec 2026.
--
-- With STORAGE_BACKEND=supabase these are the system's only store: pipeline_runs.record holds the whole
-- run record and pipeline_runs.events its progress events (what the API serves), and the bucket "qalam"
-- holds the files (original upload, page copies shown on screen, OCR output per page, reviews).
-- With STORAGE_BACKEND=local they only receive a copy, and record and events stay null.
--
--   documents       one row per uploaded file
--   pipeline_runs   one row per pipeline run of a document (status, error, outputs)
--   stage_results   one row per stage of a run (status, duration, error, details)
--   reviews         one row per librarian decision on a run
--
-- The backend writes with the secret key, which bypasses Row Level Security. RLS is switched on with
-- no policies, so the public (anon / publishable) key can read or write nothing.

create table if not exists public.documents (
    id           uuid primary key,
    file_name    text not null default '',
    file_type    text check (file_type in ('pdf', 'png', 'jpeg')),
    page_count   integer check (page_count >= 0),
    storage_key  text not null,              -- key of the original file in the bucket (or the local folder)
    created_at   timestamptz not null default now()
);

create table if not exists public.pipeline_runs (
    id                   uuid primary key,
    document_id          uuid not null references public.documents (id) on delete cascade,
    status               text not null check (status in ('pending', 'running', 'completed', 'needs_review', 'failed')),
    needs_human_review   boolean not null default false,
    incomplete_stages    text[] not null default '{}',
    error                text,
    model                text,
    mode                 text,               -- live or mock
    ocr_provider         text,
    ocr_mean_confidence  numeric,
    -- Manuscript text: only filled when ALLOW_EXTERNAL_MANUSCRIPT_API=true on the backend.
    ocr_text             text,               -- original OCR output, never changed
    romanisation         text,
    translation          text,
    summary              text,
    knowledge            jsonb,
    output_checks        jsonb not null default '{}',
    provenance           jsonb not null default '{}',
    created_at           timestamptz not null default now(),
    started_at           timestamptz,
    finished_at          timestamptz
);

create table if not exists public.stage_results (
    run_id            uuid not null references public.pipeline_runs (id) on delete cascade,
    stage             text not null check (stage in ('render', 'ocr', 'romanisation', 'agreement_gate', 'translation', 'summary', 'knowledge')),
    stage_order       integer not null,
    status            text not null,         -- pending, running, completed, incomplete, flagged, skipped
    duration_seconds  numeric,
    error             text,                  -- error message, or the reason a stage was skipped
    attempts          integer,
    details           jsonb not null default '{}',  -- e.g. gate agreement and threshold, OCR pages
    primary key (run_id, stage)
);

create table if not exists public.reviews (
    run_id                uuid not null references public.pipeline_runs (id) on delete cascade,
    review_number         integer not null check (review_number >= 1),
    decision              text not null check (decision in ('approved', 'corrected', 'rejected')),
    reviewer              text not null,
    note                  text not null default '',
    corrections           jsonb not null default '{}',   -- corrected text; the AI text in pipeline_runs is kept
    corrected_outputs     text[] not null default '{}',
    run_status_at_review  text,
    created_at            timestamptz not null default now(),
    primary key (run_id, review_number)
);

-- Added 18 Dec 2026 for STORAGE_BACKEND=supabase (null for rows copied from local storage).
alter table public.pipeline_runs add column if not exists record jsonb;   -- the whole run record
alter table public.pipeline_runs add column if not exists events jsonb;   -- its progress events, in order

create index if not exists pipeline_runs_document_idx on public.pipeline_runs (document_id);
create index if not exists pipeline_runs_created_idx on public.pipeline_runs (created_at desc);
create index if not exists pipeline_runs_status_idx on public.pipeline_runs (status);

alter table public.documents     enable row level security;
alter table public.pipeline_runs enable row level security;
alter table public.stage_results enable row level security;
alter table public.reviews       enable row level security;

revoke all on public.documents, public.pipeline_runs, public.stage_results, public.reviews from anon, authenticated;
grant select, insert, update on public.documents, public.pipeline_runs, public.stage_results, public.reviews to service_role;

-- The private bucket for the files (STORAGE_BACKEND=supabase). Private: only the backend's secret key
-- can read or write it; there are no storage policies for the public key. Change the name here and in
-- SUPABASE_BUCKET together. The 50 MB limit is the free plan's largest file; uploads stop at MAX_UPLOAD_MB.
insert into storage.buckets (id, name, public, file_size_limit)
values ('qalam', 'qalam', false, 52428800)
on conflict (id) do update set public = false;
