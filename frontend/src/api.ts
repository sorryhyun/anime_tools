import type {
  Analysis,
  CaptionKind,
  DatasetGroups,
  DatasetItem,
  DatasetList,
  DatasetRoots,
  ExcludeResult,
  Guidebook,
  Info,
  ItemDetail,
  Job,
  JobStatus,
  Listing,
  ModelCatalog,
  Parsed,
  PickResult,
  Proposal,
  ProposalIndex,
  SavedCaption,
  Settings,
  Space,
  Stage,
  TempSummary,
  DropGroups,
  TagInfo,
  UndoResult,
  UpdateInfo,
  Values,
} from "./types";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    const detail = await r
      .json()
      .then((j) => j.detail)
      .catch(() => r.statusText);
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json() as Promise<T>;
}

const json = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

/** The space every dataset call is answered against. Read at request time
    rather than passed by each caller: the sidebar's mode decides it, and the
    caption editor, the runner and the item panel all ask the server about
    "this image" without knowing which tree it is in. `dataset.ts` binds it. */
let space: () => Space = () => "dataset";
/** `space=temp` for the drop area; nothing at all for the dataset, so its URLs
    are the ones they always were. */
const sp = () => (space() === "temp" ? "temp" : "");
const spaceQ = (sep: "?" | "&") => (sp() ? `${sep}space=${sp()}` : "");

export const api = {
  info: () => req<Info>("/api/info"),
  stages: () => req<Stage[]>("/api/stages"),
  settings: () => req<Settings>("/api/settings"),
  putSettings: (body: Record<string, unknown>) => req<Settings>("/api/settings", json("PUT", body)),
  models: () => req<ModelCatalog>("/api/models"),
  /** Fetch weights as a job; `[]` means every missing model. */
  downloadModels: (ids: string[]) => req<Job>("/api/models/download", json("POST", { ids })),
  /** Installed vs latest. Cached six hours server-side; `force` is "Check
      now" and is the only thing that always goes out to GitHub. */
  update: (force = false) => req<UpdateInfo>(`/api/update${force ? "?force=true" : ""}`),
  /** Install a release as a job; a blank tag lets the child resolve the latest. */
  runUpdate: (version?: string) =>
    req<Job>("/api/update/run", json("POST", { version: version ?? "" })),
  /** The manual, in one language; the browser renders the markdown. */
  guidebook: (lang: string) => req<Guidebook>(`/api/guidebook?lang=${lang}`),
  jobs: () => req<Job[]>("/api/jobs"),
  job: (id: string) => req<Job>(`/api/jobs/${id}`),
  /** `rel` narrows the run to that one dataset image (the stage's own
      `--path_pattern`); omit it to run the batch the Settings pattern names. */
  start: (stage: string, values: Values, apply: boolean, rel?: string | null) =>
    req<Job>("/api/jobs", json("POST", { stage, values, apply, rel: rel ?? "", space: sp() })),
  cancel: (id: string) => req<{ cancelled: boolean }>(`/api/jobs/${id}/cancel`, { method: "POST" }),
  /** Which images a finished Run changed -- the index only. */
  proposals: (id: string) => req<ProposalIndex>(`/api/jobs/${id}/proposals`),
  /** One image's before/after, both already parsed server-side. */
  proposal: (id: string, rel: string) =>
    req<Proposal>(`/api/jobs/${id}/proposal?rel=${encodeURIComponent(rel)}`),
  undo: (id: string) => req<UndoResult>(`/api/jobs/${id}/undo`, { method: "POST" }),
  ls: (path: string) => req<Listing>(`/api/ls?path=${encodeURIComponent(path)}`),
  /** Ask the host to open its own chooser, starting from `path`. Localhost
      only, by the server's rule. */
  pick: (kind: "dir" | "file", path: string, title: string) =>
    req<PickResult>("/api/pick", json("POST", { kind, path, title })),
  /** Show a path in the host's file manager — a folder opened, a file selected
      inside its own. Localhost only, and only when `Info.can_reveal` said so. */
  reveal: (path: string) => req<{ revealed: boolean }>("/api/reveal", json("POST", { path })),
  fileUrl: (path: string) => `/api/files?path=${encodeURIComponent(path)}`,
  thumbUrl: (path: string, size = 96) => `/api/thumb?path=${encodeURIComponent(path)}&size=${size}`,

  // ---- dataset ----
  bindSpace: (read: () => Space) => {
    space = read;
  },
  datasetRoots: () => req<DatasetRoots>("/api/dataset/roots"),
  putDatasetRoots: (body: Record<string, string>) =>
    req<DatasetRoots>("/api/dataset/roots", json("PUT", body)),
  /** The sidebar's listing, filtered by the search box's `q`. */
  dataset: (q = "") => {
    const p = new URLSearchParams();
    if (q) p.set("q", q);
    if (sp()) p.set("space", sp());
    return req<DatasetList>(`/api/dataset?${p}`);
  },
  /** The near-twin components the Groups stage wrote -- rels only, joined
      against the listing above by the sidebar's group view. */
  groups: () => req<DatasetGroups>(`/api/dataset/groups${spaceQ("?")}`),
  item: (rel: string) =>
    req<ItemDetail>(`/api/dataset/item?rel=${encodeURIComponent(rel)}${spaceQ("&")}`),
  analysis: (rel: string) =>
    req<Analysis>(`/api/dataset/analysis?rel=${encodeURIComponent(rel)}${spaceQ("&")}`),
  items: (rels: string[]) =>
    req<{ items: DatasetItem[] }>("/api/dataset/items", json("POST", { rels, space: sp() })),
  /** Take one image out of the pipeline, or put it back. Instant, not a job:
      it moves the image's files between `workspace/` and `workspace/_excluded/`
      and answers with the row as it now is. */
  setExcluded: (rel: string, excluded: boolean, note = "") =>
    req<ExcludeResult>("/api/dataset/exclude", json("POST", { rel, excluded, note, space: sp() })),
  /** Parse an unsaved caption server-side; the grammar has one implementation. */
  parse: (text: string) => req<Parsed>("/api/dataset/parse", json("POST", { text })),
  describeTag: (tag: string) => req<TagInfo>(`/api/tags/describe?tag=${encodeURIComponent(tag)}`),
  /** The drop group of each tag, for the caption editor's group view. */
  dropGroups: (tags: string[]) => req<DropGroups>("/api/tags/groups", json("POST", { tags })),
  saveCaption: (rel: string, kind: CaptionKind, text: string) =>
    req<SavedCaption>("/api/dataset/item", json("PUT", { rel, kind, text, space: sp() })),

  // ---- the drop area ----
  temp: () => req<TempSummary>("/api/temp"),
  /** One dropped file, as the raw body, at `rel` under the drop area — or with
      `unique`, at the first `{stem}_N` the folder does not hold yet; the answer's
      `rel` is where it landed. */
  putTempFile: (rel: string, file: Blob, unique = false) =>
    req<{ rel: string; image: boolean }>(
      `/api/temp/file?rel=${encodeURIComponent(rel)}${unique ? "&unique=true" : ""}`,
      { method: "PUT", body: file },
    ),
  /** Delete one dropped image and every file the drop area made of it. */
  deleteTempFile: (rel: string) =>
    req<{ rel: string; removed: number; count: number }>(
      `/api/temp/file?rel=${encodeURIComponent(rel)}`,
      { method: "DELETE" },
    ),
  clearTemp: () => req<{ removed: number }>("/api/temp", { method: "DELETE" }),
  /** Move the drop area's images, with everything made of them, into the
      dataset; `left` counts the excluded ones that stayed. */
  promoteTemp: () =>
    req<{ moved: string[]; left: number }>("/api/temp/promote", { method: "POST" }),
};

/** Any thrown error as a failed status line. */
export const toStatus = (e: unknown): JobStatus => ({
  text: e instanceof Error ? e.message : String(e),
  state: "failed",
});

/** Follow a job's stdout over SSE; `onDone` gets the final job dict. */
export function followLog(
  id: string,
  onLine: (line: string) => void,
  onDone: (job: Job) => void,
  onError: () => void,
): EventSource {
  const es = new EventSource(`/api/jobs/${id}/log`);
  es.onmessage = (e) => onLine(JSON.parse(e.data));
  es.addEventListener("done", (e) => {
    es.close();
    onDone(JSON.parse((e as MessageEvent).data));
  });
  es.onerror = () => {
    es.close();
    onError();
  };
  return es;
}

/** Hold `/api/alive` open for as long as this page is: the server it was
    launched with (`make gui`, i.e. `--open`) exits a few seconds after the last
    window goes -- closing the app window stops the server rather than leaving it
    in the terminal. Nothing is read off the stream; EventSource reconnects on
    its own, so a reload gets back inside the grace. */
export function holdAlive(): EventSource {
  return new EventSource("/api/alive");
}
