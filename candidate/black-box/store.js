/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Persistent JSON-backed knowledge store (`candidate/black-box/handover.json`)
 * supporting save, list, keyword/status/category query, and handover summary export.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STORE_PATH = path.join(__dirname, 'handover.json');

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: STORE_PATH,
  message: 'Level 2 Black Box persistent handover store is active.',
};

function readStore() {
  if (!fs.existsSync(STORE_PATH)) {
    return { schemaVersion: 1, updatedAt: new Date().toISOString(), systemSummary: {}, entries: [] };
  }
  const raw = fs.readFileSync(STORE_PATH, 'utf8');
  return JSON.parse(raw);
}

function writeStore(store) {
  store.updatedAt = new Date().toISOString();
  fs.writeFileSync(STORE_PATH, JSON.stringify(store, null, 2) + '\n', 'utf8');
}

/**
 * Save or update a contextual engineering record.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || !entry.id || !entry.claim || !entry.status) {
    return {
      ok: false,
      implemented: true,
      message: 'Entry must include id, claim, and status (VERIFIED, OUTDATED, INCORRECT / FALSE, UNVERIFIED).',
    };
  }
  const store = readStore();
  const idx = store.entries.findIndex((e) => e.id === entry.id);
  if (idx >= 0) {
    store.entries[idx] = { ...store.entries[idx], ...entry };
  } else {
    store.entries.push(entry);
  }
  writeStore(store);
  return { ok: true, implemented: true, entry, total: store.entries.length };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const store = readStore();
  return {
    ok: true,
    implemented: true,
    updatedAt: store.updatedAt,
    count: store.entries.length,
    entries: store.entries,
  };
}

/**
 * Query relevant context entries by keyword, status, category, or source.
 * @param {object} query
 */
export async function queryEntries(query = {}) {
  const store = readStore();
  const keyword = (query.keyword || '').toLowerCase().trim();
  const status = (query.status || '').toLowerCase().trim();
  const category = (query.category || '').toLowerCase().trim();

  const matches = store.entries.filter((entry) => {
    if (status && !(entry.status || '').toLowerCase().includes(status)) return false;
    if (category && (entry.category || '').toLowerCase() !== category) return false;
    if (keyword) {
      const haystack = [
        entry.id,
        entry.title,
        entry.claim,
        entry.evidence,
        ...(entry.sources || []),
        ...(entry.tags || []),
      ]
        .join(' ')
        .toLowerCase();
      if (!haystack.includes(keyword)) return false;
    }
    return true;
  });

  return { ok: true, implemented: true, count: matches.length, entries: matches };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const store = readStore();
  const byStatus = {
    verified: store.entries.filter((e) => e.status === 'VERIFIED'),
    outdated: store.entries.filter((e) => e.status === 'OUTDATED'),
    incorrect: store.entries.filter((e) => e.status === 'INCORRECT / FALSE'),
    unverified: store.entries.filter((e) => e.status === 'UNVERIFIED'),
  };

  return {
    ok: true,
    implemented: true,
    updatedAt: store.updatedAt,
    systemSummary: store.systemSummary,
    counts: {
      total: store.entries.length,
      verified: byStatus.verified.length,
      outdated: byStatus.outdated.length,
      incorrect: byStatus.incorrect.length,
      unverified: byStatus.unverified.length,
    },
    summary: byStatus,
  };
}
