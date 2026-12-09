-- ==============================================================================
-- 美团无人机履约智能客服（坐席副驾）· PostgreSQL + pgvector 建表脚本
-- 1:1 对齐飞书文档《9.3 知识库建设》设计，后续切换 PG 环境直接执行本脚本即可
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. 结构化规则表（A 级正式判案依据，供 R1 精确条件匹配）
CREATE TABLE IF NOT EXISTS kb_rule (
    rule_id         VARCHAR(64) NOT NULL,
    kb_version      VARCHAR(32) NOT NULL,
    doc_version     VARCHAR(32) NOT NULL,
    intent          VARCHAR(32) NOT NULL,
    city            VARCHAR(32) NOT NULL DEFAULT 'ALL',
    priority        INTEGER NOT NULL DEFAULT 100,
    condition_json  JSONB NOT NULL,
    action_json     JSONB NOT NULL,
    except_rule_ids TEXT[] DEFAULT '{}',
    needs_human     BOOLEAN NOT NULL DEFAULT FALSE,
    authority       CHAR(1) NOT NULL DEFAULT 'A',
    effective_from  TIMESTAMPTZ NOT NULL,
    effective_to    TIMESTAMPTZ NOT NULL,
    status          VARCHAR(16) NOT NULL,           -- draft / published / archived
    PRIMARY KEY (rule_id, kb_version)
);

-- 2. 知识文本块表（R2 BM25 关键词 + R3/R4 语义向量同表同事务）
CREATE TABLE IF NOT EXISTS kb_chunk (
    chunk_id        VARCHAR(64) NOT NULL,
    kb_version      VARCHAR(32) NOT NULL,
    doc_id          VARCHAR(64) NOT NULL,
    rule_id         VARCHAR(64),
    parent_chunk_id VARCHAR(64),
    must_include    TEXT[] DEFAULT '{}',
    heading_path    TEXT NOT NULL,
    content_type    VARCHAR(16) NOT NULL,           -- rule / sop / faq / script / case / entity
    intent          VARCHAR(32) NOT NULL,
    city            VARCHAR(32) NOT NULL DEFAULT 'ALL',
    authority       CHAR(1) NOT NULL,               -- A / B / C
    citable         BOOLEAN NOT NULL DEFAULT FALSE, -- 仅 A 级 rule 为 TRUE
    doc_version     VARCHAR(32) NOT NULL,
    source_hash     VARCHAR(64) NOT NULL,
    effective_from  TIMESTAMPTZ NOT NULL,
    effective_to    TIMESTAMPTZ NOT NULL,
    status          VARCHAR(16) NOT NULL,           -- draft / published / archived
    content         TEXT NOT NULL,
    tsv_tokens      TEXT NOT NULL,                  -- jieba 分词空格串
    tsv             tsvector,
    embedding       vector(1024),                   -- BGE-M3 1024 维
    metadata        JSONB DEFAULT '{}',
    PRIMARY KEY (chunk_id, kb_version)
);

-- 3. 生效版本指针表（用于灰度切流与 5 分钟内无损回滚）
CREATE TABLE IF NOT EXISTS kb_release_pointer (
    env_channel     VARCHAR(32) PRIMARY KEY,        -- prod / canary_sz_10pct
    kb_version      VARCHAR(32) NOT NULL,
    updated_by      VARCHAR(64) NOT NULL,
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 4. 5 张业务配置表（一行一实体，精确查询）
CREATE TABLE IF NOT EXISTS cfg_routes (
    route_id          VARCHAR(32) PRIMARY KEY,
    city              VARCHAR(16) NOT NULL,
    origin_hub        VARCHAR(128) NOT NULL,
    target_cabinet_id VARCHAR(32) NOT NULL,
    promise_minutes   INTEGER NOT NULL,
    service_hours     VARCHAR(32) NOT NULL,
    status            VARCHAR(16) NOT NULL
);

CREATE TABLE IF NOT EXISTS cfg_cabinets (
    cabinet_id          VARCHAR(32) PRIMARY KEY,
    city                VARCHAR(16) NOT NULL,
    location_name       VARCHAR(128) NOT NULL,
    slot_count          INTEGER NOT NULL,
    pickup_hold_minutes INTEGER NOT NULL,
    status              VARCHAR(16) NOT NULL
);

CREATE TABLE IF NOT EXISTS cfg_categories (
    category_id    VARCHAR(32) PRIMARY KEY,
    category_name  VARCHAR(64) NOT NULL,
    spill_risk     VARCHAR(16) NOT NULL,
    temp_sensitive VARCHAR(16) NOT NULL,
    sample_items   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cfg_weather_airspace (
    weather_code   VARCHAR(32) PRIMARY KEY,
    city           VARCHAR(16) NOT NULL,
    event_type     VARCHAR(64) NOT NULL,
    severity       VARCHAR(16) NOT NULL,
    valid_from     DATE NOT NULL,
    valid_to       DATE NOT NULL,
    force_majeure  BOOLEAN NOT NULL,
    linked_rule_id VARCHAR(64) NOT NULL
);

CREATE TABLE IF NOT EXISTS cfg_action_whitelist (
    action_code          VARCHAR(64) PRIMARY KEY,
    action_name          VARCHAR(64) NOT NULL,
    requires_seat_confirm BOOLEAN NOT NULL,
    involves_fund        BOOLEAN NOT NULL,
    max_amount_fen       INTEGER NOT NULL,
    description          TEXT NOT NULL
);

-- 4.6 领域同义词扩展配置表（外置热维护，替代代码硬编码）
CREATE TABLE IF NOT EXISTS cfg_synonyms (
    intent          VARCHAR(32) NOT NULL,
    term            VARCHAR(64) NOT NULL,
    tier            SMALLINT NOT NULL DEFAULT 1,    -- 1=第1轮核心词, 2=第2/3轮扩展口语词
    weight          REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (intent, term)
);

-- 5. 核心检索索引
CREATE INDEX IF NOT EXISTS idx_chunk_vec_hnsw
    ON kb_chunk USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 200);
CREATE INDEX IF NOT EXISTS idx_chunk_tsv_gin ON kb_chunk USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_chunk_meta_gin ON kb_chunk USING gin (metadata);
CREATE INDEX IF NOT EXISTS idx_chunk_filter
    ON kb_chunk (kb_version, status, authority, intent, city);
CREATE INDEX IF NOT EXISTS idx_rule_filter
    ON kb_rule (kb_version, status, authority, intent, city);
