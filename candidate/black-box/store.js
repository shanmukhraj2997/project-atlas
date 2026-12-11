/**
 * PROJECT ATLAS — Engineering Black Box Store (Level 2)
 *
 * Persistent JSON-backed knowledge store (`candidate/black-box/handover.json`)
 * supporting save, list, keyword/status/category query, and handover summary export.
 * Browser-safe: uses dynamic Node fs/path imports in Node.js and fetch() in Vite/browser.
 */

const IS_NODE = typeof process !== 'undefined' && Boolean(process.versions?.node);

export const BLACK_BOX_STATUS = {
  implemented: true,
  storePath: 'candidate/black-box/handover.json',
  message: 'Level 2 Black Box persistent handover store is active.',
};

async function getNodeContext() {
  const [{ default: fs }, { default: path }, { fileURLToPath }] = await Promise.all([
    import(/* @vite-ignore */ 'node:fs'),
    import(/* @vite-ignore */ 'node:path'),
    import(/* @vite-ignore */ 'node:url'),
  ]);
  const dir = path.dirname(fileURLToPath(import.meta.url));
  return { fs, storePath: path.join(dir, 'handover.json') };
}

async function readStore() {
  if (IS_NODE) {
    const { fs, storePath } = await getNodeContext();
    if (!fs.existsSync(storePath)) {
      return { schemaVersion: 1, updatedAt: new Date().toISOString(), systemSummary: {}, entries: [] };
    }
    return JSON.parse(fs.readFileSync(storePath, 'utf8'));
  }

  // Browser fallback: fetch handover.json served by Vite from /candidate/black-box/handover.json
  const res = await fetch('/candidate/black-box/handover.json');
  if (!res.ok) {
    return { schemaVersion: 1, updatedAt: new Date().toISOString(), systemSummary: {}, entries: [] };
  }
  return res.json();
}

async function writeStore(store) {
  store.updatedAt = new Date().toISOString();
  if (IS_NODE) {
    const { fs, storePath } = await getNodeContext();
    fs.writeFileSync(storePath, JSON.stringify(store, null, 2) + '\n', 'utf8');
  }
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
  const store = await readStore();
  const idx = store.entries.findIndex((e) => e.id === entry.id);
  if (idx >= 0) {
    store.entries[idx] = { ...store.entries[idx], ...entry };
  } else {
    store.entries.push(entry);
  }
  await writeStore(store);
  return { ok: true, implemented: true, entry, total: store.entries.length };
}

/**
 * List all stored engineering context entries.
 */
export async function listEntries() {
  const store = await readStore();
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
  const store = await readStore();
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
  const store = await readStore();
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
