import { ActionInterval, QAReviewReport } from "../types/schema";

const DB_NAME = "roboera_qa_studio_db";
const STORE_NAME = "sessions";
const DB_VERSION = 1;

export interface SavedSessionState {
  key: string;
  updatedAt: string;
  report: QAReviewReport;
  actions: ActionInterval[];
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB is unavailable"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "key" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open IndexedDB"));
  });
}

export async function saveSessionToIndexedDB(
  key: string,
  report: QAReviewReport,
  actions: ActionInterval[],
): Promise<void> {
  try {
    const db = await openDb();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readwrite");
      const store = tx.objectStore(STORE_NAME);
      const payload: SavedSessionState = {
        key,
        updatedAt: new Date().toISOString(),
        report,
        actions,
      };
      store.put(payload);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error ?? new Error("Failed to save session"));
    });
    db.close();
  } catch {
    // Gracefully ignore in restricted/private browser contexts
  }
}

export async function loadSessionFromIndexedDB(
  key: string,
): Promise<SavedSessionState | null> {
  try {
    const db = await openDb();
    const result = await new Promise<SavedSessionState | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const store = tx.objectStore(STORE_NAME);
      const req = store.get(key);
      req.onsuccess = () => resolve((req.result as SavedSessionState) ?? null);
      req.onerror = () => reject(req.error ?? new Error("Failed to load session"));
    });
    db.close();
    return result;
  } catch {
    return null;
  }
}
