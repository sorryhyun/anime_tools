// Mirrors anime_tools/gui/stages.py (schema()) and jobs.py (Job.to_dict()).

export type FieldKind = "bool" | "int" | "float" | "str" | "enum" | "list" | "multi" | "masks";

/** The two axes of a `masks` field's entries (`anime_tools/masking/requests.py`'s
    `MASK_ROLES` / `MASK_KINDS`). Spelled here, like `StageId`, because each one
    is also a key the form's labels are translated under; a value the server
    grows is a type error in `i18n/` before it is a blank option. */
export const MASK_ROLES = ["keep", "ignore"] as const;
export const MASK_KINDS = ["text", "soft"] as const;
export type MaskRole = (typeof MASK_ROLES)[number];
export type MaskKind = (typeof MASK_KINDS)[number];

export interface Field {
  dest: string;
  kind: FieldKind;
  flags: string[];
  default: unknown;
  choices: unknown[] | null;
  help: string;
  required: boolean;
  path: boolean;
  /** Which chooser the `…` opens — derived server-side from the flag's name. */
  path_kind: "dir" | "file";
  group: string;
  negate: string | null;
  label: string;
  /** The dest of the boolean this field hangs off, making its group a *drawer*
      (`use_sam` on the text-mask stage). The gate carries its own dest here, so
      the form knows which field is the checkbox; the server drops a shut
      drawer's values from the argv. */
  gate: string | null;
  /** Bound to a dataset root — filled server-side from Settings, hidden here. */
  root: RootName | null;
  /** Bound to a Settings *stage default* (`path_pattern` / `tagger_dir` /
      `checkpoint` / `prompt_embed`) — filled server-side, hidden here. */
  setting: string | null;
  /** This stage's own path under the Settings `report_root` (`captions/autotag`,
      `groups/groups.json`): bound server-side, so hidden here too. Export's
      caption index *reads* a file under that root through the same binding. */
  report: string | null;
  /** This generator's own tail(s) under the Settings `mask_root` (`masks_sam`):
      bound and hidden the same way. A list on the merge, which names its input
      trees in one flag. */
  mask: string | string[] | null;
  /** Auto-detected by the stage (`--device`): never shown, never sent. */
  auto: boolean;
  /** Bound like the four above, but shown anyway (`stages.PANEL_FIELDS`):
      Export's destinations are a per-run choice, so the field opens on the
      Settings value the server resolved into `default`, and what is typed over
      it wins for that run. Blank falls back to Settings. */
  overridable: boolean;
  /** Not in the stage's `stages.BASIC_FIELDS` row: an ordinary field, folded
      away until the form's Advanced toggle is on. Never set on a drawer's own
      gate or on a required field. */
  advanced: boolean;
  /** Whether the form draws this field at all (`Field.shown`): not a bound one
      unless `overridable`, not an `auto` one, not the run bar's own `--apply` /
      `--from_report`. The server decides; the form only filters on it. */
  shown: boolean;
}

/** The argparse dest a replay-capable stage exposes. Like `--apply` it is
    GUI-managed, never typed into the form. */
export const REPLAY_FIELD = "from_report";

/** Mirrors `stages.REPORT_SETTING` / `stages.MASK_SETTING`: the two stage
    defaults with no argparse field behind them, so the Settings dialog renders
    their rows by hand. Only the *root* is the setting and each stage keeps its
    own tail — several stages spell `--report_dir` / `--mask-dir` identically and
    one shared value would have them write over each other. */
export const REPORT_SETTING = "report_root";
export const MASK_SETTING = "mask_root";

export interface Stage {
  id: string;
  title: string;
  /** Which dock button this stage lives under; several stages share one. */
  panel: string;
  /** Label for the in-panel picker — the title minus what the panel says. */
  short: string;
  module: string;
  /** `module:Class` of the request dataclass the form describes — the server's
      to resolve; here it only says which surface the fields came from. */
  request: string;
  extra: string;
  notes: string;
  report: boolean;
  available: boolean;
  error?: string;
  doc: string;
  /** Has `--apply`: the Run passes it. A stage without one writes either way. */
  apply?: boolean;
  /** Has `--from_report`, which is also what says its report is a caption diff:
      the run bar reads it back for the panel, and Undo replays it backwards. */
  replay?: boolean;
  /** Has `--path_pattern`: a run can be narrowed to the selected image. */
  scoped?: boolean;
  /** Kept out of the dock: `resize` runs as a preflight, and its knobs live in
      the Settings dialog. */
  hidden?: boolean;
  /** The stage id that runs automatically before this one, or null. */
  preprocess?: string | null;
  fields: Field[];
}

export type JobState = "running" | "done" | "failed" | "cancelled";

/** What a job is (`jobs.py::JOB_KINDS`): a stage run the dock follows, a weights
    download the Models dialog follows, or the self-update the Update dialog
    follows. An adopted job is routed by this, never by its name. */
export type JobKind = "stage" | "download" | "update";

/** One `python -m <module>` invocation inside a job. A job is a sequence:
    the stage itself, preceded by its preflight when it has one. */
export interface JobStep {
  module: string;
  label: string;
  argv: string[];
}

export interface Job {
  id: string;
  stage: string;
  /** The *stage's* command (the last step) -- what the UI labels the job by. */
  argv: string[];
  steps?: JobStep[];
  state: JobState;
  started: number;
  finished: number | null;
  exit_code: number | null;
  lines: number;
  report_path: string | null;
  apply: boolean;
  /** The trees the run was over; its report is read back against them. */
  space: Space;
  values: Record<string, unknown>;
  kind: JobKind;
  /** What the job asked for: a download's model rows (`[]` = every missing
      one), an update's tag (`[]` = the latest); nothing for a stage. */
  ids: string[];
  /** Once finished: the images its report says it wrote, which is what the
      page re-stats instead of re-walking the tree. Null while running, or when
      the report names no such list. */
  written: string[] | null;
}

export interface Info {
  home: string;
  models_dir: string;
  /** The installed package version (`anime_tools.__version__`); the Update pane
      compares it with the latest release. */
  version: string;
  hf_token: boolean;
  running: string | null;
  /** False while the server's background stage-schema build is still running,
      during which `/api/stages` answers 503 — poll info and refetch stages then. */
  schemas_ready: boolean;
  /** `/api/reveal` would work for this client: the host has a file manager and
      this browser is on the host. False on a headless box and from any other
      machine, where the window would open where nobody is sitting — the reveal
      buttons are simply not drawn. */
  can_reveal: boolean;
}

export interface Settings {
  values?: Record<string, Record<string, unknown>>;
  /** `path_pattern` / `tagger_dir` / `checkpoint` / `prompt_embed` /
      `report_root` / `mask_root`: set once here, not on every stage form. */
  stage_defaults?: Record<string, string>;
  /** The resize preflight's form values. It has no dock panel to carry a form,
      so its knobs are set here and apply to every stage it runs in front of. */
  preprocess?: Record<string, unknown>;
  [k: string]: unknown;
}

// ---- model weights (mirrors anime_tools/downloads.py Asset.to_dict()) ----

export interface ModelAsset {
  id: string;
  title: string;
  repo: string;
  files: string[];
  /** Which stages stop working without it. */
  used_by: string;
  /** The same, as stage ids — what the stage bar's missing-models hint keys on. */
  stages: string[];
  /** The directory it lands in, or "Hugging Face cache". */
  location: string;
  installed: boolean;
  missing: string[];
  /** Accept-the-terms URL when the repo is gated; "" when it is public. */
  gated: string;
  /** Hub commit the files are pinned to; "" = main, existence-only probe. */
  revision: string;
  notes: string;
  /** Which `ModelCatalog.packs` entry the row installs under (a `Pack.id`). */
  pack: string;
}

/** One group of rows that install together — the header a Download-pack button
    sits on. Server text (`downloads.PACKS`), rendered as it arrives. */
export interface ModelPack {
  id: string;
  title: string;
  description: string;
}

export interface ModelCatalog {
  /** `PACKS` order, only packs that have rows. */
  packs: ModelPack[];
  models: ModelAsset[];
  models_dir: string;
}

// ---- self-update (mirrors anime_tools/gui/updates.py check()) ----

/** How the installed version compares with the latest release. `unknown` is
    what an unorderable pair answers -- a checkout's `0+unknown`, a pre-release
    tag, or a check that has never got through. */
export type UpdateState = "current" | "available" | "ahead" | "unknown";

/** Which of the four install shapes this server is running out of; only
    `uv-tool` (what install.sh makes) may be rewritten from the panel, and a
    `bundled` one (the trainer's pinned copy) updates with its host. */
export type InstallKind = "uv-tool" | "checkout" | "bundled" | "other";

export interface UpdateInfo {
  current: string;
  /** The latest release tag, or `""` if no check has ever landed. */
  latest: string;
  status: UpdateState;
  /** The release body, as written; rendered verbatim, never as markdown. */
  notes: string;
  /** The release page (or the releases index before a first check). */
  url: string;
  install: InstallKind;
  can_update: boolean;
  /** Why not, when `can_update` is false -- server text, shown as it arrives. */
  hint: string;
  auto_check: boolean;
  /** Unix seconds of the answer being shown, or null if none ever was. */
  checked_at: number | null;
  /** Did *this* response go to GitHub, or is it the cache? */
  checked: boolean;
  /** A failed check, beside whatever stale answer is still being shown. */
  error: string;
}

/** One language's guidebook, straight off `anime_tools/gui/guidebooks/`
    (`GET /api/guidebook`). The markdown is rendered in the browser. */
export interface Guidebook {
  /** The language actually read -- `en` when the asked-for one has no book. */
  lang: string;
  markdown: string;
  /** What the book's own relative links resolve against: its directory on
      GitHub, so a link out of it opens the file instead of dying in a dialog. */
  base: string;
}

export interface Listing {
  /** Home-relative inside the curation home, absolute outside it, `""` at the
      home itself. */
  path: string;
  /** Where `..` goes, or null at the top of what this browser may see. The
      server hands it over rather than the client splitting a path. */
  parent: string | null;
  entries: { name: string; dir: boolean }[];
}

/** What the host's own chooser said. `available: false` means there was none to
    open (a headless host, or this browser is not on the machine the server runs
    on) and the caller falls back to the in-page `Listing` browser; `available`
    with a null `path` is an ordinary cancel. */
export interface PickResult {
  available: boolean;
  path: string | null;
}

export type Values = Record<string, unknown>;

// ---- dataset browser (mirrors anime_tools/gui/dataset.py) ----

/** One row of the sidebar tree: a source image plus which sidecars it has. */
export interface DatasetItem {
  rel: string;
  dir: string;
  name: string;
  stem: string;
  /** One flag per `DatasetList.ladder` rung — the row's caption dot strip.
      Keyed by rung, so a rung the server adds needs no type change. */
  captions: Record<string, boolean>;
  /** The resized image exists under the dst root — matched on stem, since
      resize may have re-encoded. Everything downstream of resize walks that
      tree, so a row without it is invisible to every stage. */
  resized: boolean;
  mask: boolean;
  /** The OCR stage found text in it: a pass that finds none leaves no sidecar,
      so false is also an image the stage never ran on. */
  ocr: boolean;
  /** Curation took this image out of the pipeline: its files have moved to
      `workspace/_excluded/` and `resize` skips it, so no stage will touch it
      again and Export publishes it under `<out>/_excluded/`. Which is also why
      `resized`, `mask` and `ocr` are false on such a row — they moved with it. */
  excluded: boolean;
}

/** One rung of the server's caption ladder (`dataset.CAPTION_LADDER`). The
    sidebar draws its dot strip from these, which keeps the strip and
    `DatasetItem.captions` in step. */
export interface Rung {
  kind: VersionKind;
  editable: boolean;
}

export interface DatasetList {
  root: string;
  missing: boolean;
  total: number;
  truncated?: boolean;
  items: DatasetItem[];
  ladder: Rung[];
}

/** One near-twin component out of the grouping stage's `groups.json`. Rels
    only: the group view draws the `DatasetItem` rows the listing already has,
    so both sidebar modes agree on the filter and the truncation. */
export interface DatasetGroup {
  id: number;
  /** The top-level folder grouping is scoped to — components never cross it. */
  artist: string;
  mean_cosine: number | null;
  members: string[];
}

export interface DatasetGroups {
  path: string;
  /** The Groups stage has not run yet — the panel says so and points at it. */
  missing: boolean;
  /** Built by an older manifest version; the components still list. */
  stale: boolean;
  /** The tree it was built from. Not the `src` root ⇒ the rels join onto
      nothing. */
  source_dir: string;
  groups: DatasetGroup[];
}

export interface RootInfo {
  path: string;
  exists: boolean;
}

/** The dataset trees, in the order the Settings dialog lists them: input, then
    the three the workspace owns, then the tree Export publishes to. */
export const ROOT_NAMES = ["src", "master", "dst", "masks", "out"] as const;
export type RootName = (typeof ROOT_NAMES)[number];

export interface DatasetRoots {
  roots: Record<RootName, RootInfo>;
  defaults: Record<RootName, string>;
  /** What a blank `report_root` resolves to (the parent of `dst`, i.e. the
      workspace) — the Settings placeholder, derived server-side. */
  report_root: string;
  /** The same for a blank `mask_root`: the parent of the `masks` root, so each
      generator's own tree sits beside the merged one it feeds. */
  mask_root: string;
}

export interface Clause {
  header: string;
  prefix: string;
  position: string;
  tags: string[];
}

/** One tag's half-open `[start, end)` slice of the caption text the parse was
    run on — `position_clauses.TagSpan`. The editor boxes each one, so the
    browser never decides where a tag ends. `clause` is -1 in the flat bag, else
    the clause it is in. */
export interface Span {
  start: number;
  end: number;
  kind: "tag" | "header" | "artist";
  clause: number;
}

/** The caption grammar, already parsed server-side — never split(",") here. */
export interface Parsed {
  flat_tags: string[];
  spans: Span[];
  clauses: Clause[];
}

/** A writable caption file — what `PUT /api/dataset/item` accepts and what a
    stage writes against (`proposals.CAPTION_KIND`). */
export type CaptionKind = "master" | "revised";

/** One rung of the caption ladder, by id. The file rungs are named (`master`,
    `revised`, the `history` and `variants` placeholders); a sidecar rung expands
    server-side into one id per caption it holds, so `v0`, `r1` and `revised@2`
    are rung ids too and the set is not closed here. */
export type VersionKind = CaptionKind | "history" | "variants" | (string & {});

/** What a tree row can select: the image itself, or one caption under it. */
export type NodeKind = "image" | VersionKind;

/** The selection: one dataset image, and which of its files is on screen.
    Mirrored into the URL hash (`#rel|kind`), so a GUI link points at it. */
export interface Sel {
  rel: string;
  kind: NodeKind;
}

/** The sidebar's modes: two orderings of the dataset — the folder tree it is
    stored in, and the near-twin components the Groups stage found in it — and
    `temp`, the folder tree of the drop area instead. */
export type TreeMode = "tree" | "groups" | "temp";

/** Which trees a request is answered against (`gui/dataset.py::SPACES`): the
    dataset the roots name, or the drop area under `workspace/_temp/`, which is
    a curation home of its own and is never exported. */
export type Space = "dataset" | "temp";

/** `GET /api/temp` — whether the drop area holds anything. */
export interface TempSummary {
  root: string;
  count: number;
  /** The suffixes a drop may bring (lower case, dot included) — the server's
      list, which has `.avif` / `.jxl` only where their plugin is installed. */
  accept: string[];
  /** The `{stem}.*.txt` sidecar suffixes it refuses, though they end in `.txt`. */
  sidecars: string[];
}

/** One caption of one image: a rung of the ladder, already parsed. `editable`
    is the rung's, not the file's — a variant is read-only whether or not it is
    on disk. */
export interface CaptionEntry {
  kind: VersionKind;
  /** The `CAPTION_LADDER` rung this came out of, which is not always its
      `kind`: an expanded sidecar entry is called `v1` or `revised@2`, and wears
      the rung's colour and label. */
  rung: VersionKind;
  /** The one extra line a badge carries — a history entry's who and when.
      Empty for a file rung. */
  note: string;
  path: string;
  exists: boolean;
  editable: boolean;
  text: string;
  /** `null` when the file does not exist yet. */
  mtime: number | null;
  parsed: Parsed | null;
  /** Set by the PUT: the .variants.txt sidecar no longer matches v0. */
  variants_stale?: boolean;
}

/** What `PUT /api/dataset/item` answers: the entry it wrote, plus the ladder as
    it now stands. The whole ladder, because a write *adds* a rung -- the text it
    replaced becomes a `revised@N` badge -- and patching the one entry by `kind`
    could never surface that. */
export interface SavedCaption extends CaptionEntry {
  versions: CaptionEntry[];
}

// ---- analysis (mirrors anime_tools/gui/dataset.py::load_analysis) ----

/** The selection kind the caption panel's analysis badge puts in the hash. Not a
    ladder rung: it is what a stage *saw* in the image, not a caption. */
export const ANALYSIS_KIND = "analysis";

/** One instance of a position proposal (`position_captions.InstanceProposal`). */
export interface AnalysisInstance {
  position: string;
  box: number[];
  score: number;
  tags: string[];
  source: string;
  novel: number;
}

/** One detection as the sweep recorded it before any gate — all a skip has. */
export interface AnalysisDetection {
  box: number[];
  score: number;
  source: string;
}

/** The position sweep's row for one image (`ImageProposal`), plus which list
    the label map's indices refer to. */
export interface PositionAnalysis {
  status: string;
  detected: number;
  expected: number | null;
  instances: AnalysisInstance[];
  detections: AnalysisDetection[];
  moved: { tag: string; position: string; margin: number }[];
  proposed: string | null;
  labels: "instances" | "detections";
}

/** One crop the multiview audit asked the tagger about (`CropIdentity`). */
export interface AuditCrop {
  position: string;
  score: number;
  source: string;
  name: string | null;
  groups: Record<string, string>;
}

/** The audit phase's finding for one image (`MultiviewFinding`). */
export interface AuditAnalysis {
  verdict: string;
  confidence: string;
  witnesses: string[];
  instances: number;
  tagger_multiple_views: number | null;
  people_count: string | null;
  identity_agreement: number | null;
  suggested_tag: string | null;
  crops: AuditCrop[];
  labels: "crops";
}

/** Per kind, the stage's record and its instance label map (a PNG `data:` URL:
    8-bit, 0 background, i+1 where instance i is), or null for nothing on file. */
export interface Analysis {
  position: { record: PositionAnalysis; mask: string | null } | null;
  audit: { record: AuditAnalysis; mask: string | null } | null;
}

// ---- proposals (mirrors anime_tools/gui/proposals.py) ----

/** What a finished Run changed about one image, as its report wrote it down.
    A Run writes for real, so `before` is what the caption used to say. Both
    texts arrive already parsed: the browser never splits a caption itself. */
export interface Proposal {
  rel: string;
  image: string;
  kind: CaptionKind;
  path: string;
  before: string;
  after: string;
  status: string;
  before_parsed: Parsed | null;
  after_parsed: Parsed | null;
}

/** The index of a Run's changes: which images it touched. The full text of one
    comes from `api.proposal` as the selection lands on it. */
export interface ProposalIndex {
  stage: string;
  apply: boolean;
  kind: CaptionKind;
  total: number;
  rels: string[];
}

export interface UndoResult {
  stage: string;
  report: string;
  restored: number;
  removed: number;
  skipped: Record<string, number>;
  /** Dataset rels to re-stat — the same contract as a job's `written`. */
  written: string[];
}

export interface ImageInfo {
  path: string;
  bytes: number;
  width?: number;
  height?: number;
  /** `width * height`, or null when the header would not read. */
  pixels: number | null;
}

/** One line the OCR stage read out of the image, from `{stem}.ocr.txt`. Not a
    caption: `box` is the detector's text-block box, in the pixels of the
    *resized* copy the stage read, and `det` / `score` are the detector's
    confidence in the box and the reader's in the text (either `0` when nothing
    stood behind it). The model returns a string and never a language, so there
    is no language field. Generated, so the panel renders it read-only. */
export interface OcrLine {
  seq: number;
  box: [number, number, number, number];
  det: number;
  score: number;
  text: string;
  /** Whether this line clears the two floors a caption holds a line to
      (`ocr_sidecar.usable_lines`, answered by the server — the rule belongs to
      the grammar, not to the browser). A line that does not is kept in the
      sidecar and left out of a combined caption. */
  usable: boolean;
}

export interface ItemDetail {
  rel: string;
  dir: string;
  name: string;
  stem: string;
  image: ImageInfo | null;
  resized: ImageInfo | null;
  mask: ImageInfo | null;
  /** The resized copy the mask was made on — the workspace's, or the trainer's
      for a published mask — and so what it is drawn over. */
  mask_base: ImageInfo | null;
  /** Every caption this image has, oldest first: the ladder's file rungs, then
      the sidecar expanded into one entry per label. The panel's badge row. */
  versions: CaptionEntry[];
  /** The text found *in* the picture, in reading order. Empty both for an image
      the OCR stage never ran on and for one it found no text in. */
  ocr: OcrLine[];
  /** The resized copy the boxes were read from; their coordinates are its pixels. */
  ocr_base: ImageInfo | null;
  /** The exclusion ledger's row, or `null` for an image still in the pipeline.
      The whole row rather than a flag, because the panel says when it was
      excluded and why. */
  excluded: ExcludedEntry | null;
}

/** One row of `workspace/_excluded/excluded.json` (`anime_tools.exclude.Entry`). */
export interface ExcludedEntry {
  rel: string;
  /** Unix seconds; when the image first left the dataset. */
  at: number;
  note: string;
  /** `<tree>/<path under it>` for every file that moved — what going back would
      put where. */
  moved: string[];
}

/** What one exclude or restore did (`/api/dataset/exclude`). `row` is the
    sidebar row as it now is, so the listing folds the answer in rather than
    re-walking the tree. */
export interface ExcludeResult {
  rel: string;
  action: "excluded" | "restored" | "already-excluded" | "not-excluded";
  moved: string[];
  /** Files left under `_excluded` because the live path is occupied again. */
  skipped: string[];
  entry: ExcludedEntry | null;
  row: DatasetItem;
}

/** One Danbooru tag as the KB knows it — `/api/tags/describe`, behind a click
    on any tag chip. `installed` false means the KB CSV was never downloaded
    (Settings › Models › Danbooru tag KB); `known` false means it is downloaded
    and this is not a Danbooru tag (an Anima quality tag, a typo). */
export interface TagInfo {
  tag: string;
  installed: boolean;
  known: boolean;
  /** Which CSV the description came from, for the panel's footer. */
  source: string | null;
  /** The catalog row that installs it, for the download button. */
  download_id: string;
  name?: string;
  kind?: string;
  category_path?: string;
  description?: string;
  post_count?: number;
  /** False when the KB answered under another spelling than the one clicked. */
  exact?: boolean;
}

/** `/api/tags/groups` (`gui/tags.py::groups`): the drop group each tag falls
    under, keyed by the tag exactly as it was sent. `null` is a tag no group
    takes — the KB does not know it, so no Tag groups run would drop it.
    `installed` false means there is no KB to ask, and `groups` is empty. */
export interface DropGroups {
  installed: boolean;
  groups: Record<string, string | null>;
}

/** How far the job being followed has got, read off its own log. Two line
    formats, one writer each: `stages/cli/_args.py`'s `make_progress` prints
    `  [done/total] detail` from every stage, and `gui/jobs.py` heads each step
    of a multi-step job (the resize preflight in front of a stage) with
    `── step i/n: label ──`. Nothing else in the log is parsed, and a stage that
    prints neither simply has no bar. */
export interface JobProgress {
  done: number;
  total: number;
  /** What the counter line named -- the image it was on. */
  detail: string;
  /** The step the count belongs to, or null in a job that has only one. Each
      step counts from zero again, so the bar restarts with it. */
  step: { index: number; total: number; label: string } | null;
}

/** What the run bar (and the Settings download row) is saying right now.
    `state` is a job state — `running` / `done` / `failed` — and doubles as the
    badge's class; absent means "just this text, no badge". */
export interface JobStatus {
  text: string;
  state?: string;
}
